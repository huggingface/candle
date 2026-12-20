use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use ash::vk::Handle;

use crate::err::VulkanKernelError;

use super::allocator::GpuAllocator;
use super::buffer::GpuBuffer;
use super::context::VulkanContext;
use super::descriptor_buffer::{DescriptorBufferDevice, DescriptorBufferRing};
use super::fx::{FxBuildHasher, FxHasher};
use super::vk_ok;

/// Maximum buffer bindings tracked per descriptor set (covers the 11-binding
/// fused Q/K norm+RoPE+KV kernel in the fixed-array descriptor fast path).
pub(crate) const MAX_DESCRIPTOR_BUFFERS: usize = 12;

/// A borrowed storage-buffer binding: `(binding, buffer, offset, range)`.
pub type DescriptorBinding<'a> = (u32, &'a Arc<GpuBuffer>, u64, u64);

#[derive(Clone, Copy, Debug)]
pub(crate) struct DescriptorKey {
    hash: u64,
    layout: u64,
    len: u8,
    buffers: [(u32, u64, u64, u64); MAX_DESCRIPTOR_BUFFERS],
}

impl PartialEq for DescriptorKey {
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout
            && self.len == other.len
            && self.buffers[..self.len as usize] == other.buffers[..other.len as usize]
    }
}

impl Eq for DescriptorKey {}

impl Hash for DescriptorKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

impl DescriptorKey {
    pub(crate) fn new(
        layout: vk::DescriptorSetLayout,
        buffers: &[DescriptorBinding<'_>],
    ) -> Option<Self> {
        if buffers.len() > MAX_DESCRIPTOR_BUFFERS {
            return None;
        }
        let mut key = Self {
            hash: 0,
            layout: layout.as_raw(),
            len: buffers.len() as u8,
            buffers: [(0, 0, 0, 0); MAX_DESCRIPTOR_BUFFERS],
        };
        let mut hasher = FxHasher::default();
        key.layout.hash(&mut hasher);
        key.len.hash(&mut hasher);
        for (slot, (binding, buffer, offset, range)) in buffers.iter().enumerate() {
            let entry = (*binding, buffer.buffer().as_raw(), *offset, *range);
            key.buffers[slot] = entry;
            entry.hash(&mut hasher);
        }
        key.hash = hasher.finish();
        Some(key)
    }
}

/// One cached descriptor set. Weak buffer handles invalidate the entry once a
/// bound buffer is dropped, since a later allocation could reuse the raw
/// handles while the cached set still references the freed memory.
struct CacheEntry {
    set: vk::DescriptorSet,
    weaks: [Weak<GpuBuffer>; MAX_DESCRIPTOR_BUFFERS],
    len: u8,
}

impl CacheEntry {
    fn is_live(&self) -> bool {
        self.weaks[..self.len as usize]
            .iter()
            .all(|weak| weak.strong_count() > 0)
    }
}

/// Cumulative descriptor-cache counters for one ring slot (or summed over
/// slots). Device profiling snapshots before/after a batch for deltas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub sets_allocated: u64,
    pub pool_resets: u64,
}

/// A descriptor set reference used by the command recorder: either a classic
/// `VkDescriptorSet` or an offset into a bound descriptor buffer.
#[derive(Clone, Copy, Debug)]
pub enum DescriptorSetRef {
    Classic(vk::DescriptorSet),
    Buffer {
        address: vk::DeviceAddress,
        offset: vk::DeviceSize,
    },
}

/// Precomputed descriptor-buffer layout metadata: total set size and each
/// binding's byte offset from the start of a descriptor set.
#[derive(Clone, Debug)]
pub(crate) struct DescriptorBufferLayout {
    size: vk::DeviceSize,
    offsets: Vec<vk::DeviceSize>,
}

impl DescriptorBufferLayout {
    #[inline]
    pub(crate) fn size(&self) -> vk::DeviceSize {
        self.size
    }

    #[inline]
    pub(crate) fn binding_offset(&self, binding: u32) -> Option<vk::DeviceSize> {
        self.offsets.get(binding as usize).copied()
    }
}

/// A compute descriptor set layout with one storage-buffer binding per entry.
pub struct DescriptorSetLayout {
    device: ash::Device,
    layout: vk::DescriptorSetLayout,
    db: Option<DescriptorBufferLayout>,
}

impl DescriptorSetLayout {
    pub fn new(
        device: &ash::Device,
        bindings: &[u32],
        descriptor_buffer: Option<&DescriptorBufferDevice>,
    ) -> Result<Self, VulkanKernelError> {
        let layout_bindings: Vec<_> = bindings
            .iter()
            .map(|&binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let mut info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        if descriptor_buffer.is_some() {
            info = info.flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT);
        }
        let layout = unsafe { device.create_descriptor_set_layout(&info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("descriptor set layout: {e:?}")))?;
        let db = match descriptor_buffer {
            Some(db) => {
                let size = db.layout_size(layout);
                let max_binding = bindings
                    .iter()
                    .copied()
                    .max()
                    .map(|binding| binding as usize + 1)
                    .unwrap_or(0);
                let mut offsets = vec![0; max_binding];
                for &binding in bindings {
                    offsets[binding as usize] = db.binding_offset(layout, binding);
                }
                Some(DescriptorBufferLayout { size, offsets })
            }
            None => None,
        };
        Ok(Self {
            device: device.clone(),
            layout,
            db,
        })
    }

    pub fn handle(&self) -> vk::DescriptorSetLayout {
        self.layout
    }

    #[inline]
    pub(crate) fn descriptor_buffer_layout(&self) -> Option<&DescriptorBufferLayout> {
        self.db.as_ref()
    }
}

impl Drop for DescriptorSetLayout {
    fn drop(&mut self) {
        unsafe { self.device.destroy_descriptor_set_layout(self.layout, None) };
    }
}

struct DescriptorSlot {
    pool: vk::DescriptorPool,
    used_sets: u32,
    used_buffers: u32,
    cache: HashMap<DescriptorKey, CacheEntry, FxBuildHasher>,
    stats: DescriptorCacheStats,
}

/// A ring of descriptor pools. A pool is reset only after the fence for the
/// batch that used it has signaled, and only when the next batch's
/// worst-case descriptor demand would not fit in the remaining capacity.
pub struct DescriptorPoolRing {
    device: ash::Device,
    slots: Vec<Mutex<DescriptorSlot>>,
    max_sets: u32,
    max_storage_buffers: u32,
}

impl DescriptorPoolRing {
    pub fn new(
        device: &ash::Device,
        slot_count: usize,
        max_sets: u32,
        max_storage_buffers: u32,
    ) -> Result<Self, VulkanKernelError> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(max_storage_buffers)];
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(max_sets)
                .pool_sizes(&sizes);
            let pool = unsafe { device.create_descriptor_pool(&info, None) }
                .map_err(|e| VulkanKernelError::Runtime(format!("descriptor pool: {e:?}")))?;
            slots.push(Mutex::new(DescriptorSlot {
                pool,
                used_sets: 0,
                used_buffers: 0,
                cache: HashMap::with_hasher(FxBuildHasher),
                stats: DescriptorCacheStats::default(),
            }));
        }
        Ok(Self {
            device: device.clone(),
            slots,
            max_sets,
            max_storage_buffers,
        })
    }

    fn reset_locked(
        device: &ash::Device,
        slot: &mut DescriptorSlot,
    ) -> Result<(), VulkanKernelError> {
        vk_ok(unsafe {
            device.reset_descriptor_pool(slot.pool, vk::DescriptorPoolResetFlags::empty())
        })?;
        slot.used_sets = 0;
        slot.used_buffers = 0;
        slot.cache.clear();
        slot.stats.pool_resets = slot.stats.pool_resets.saturating_add(1);
        Ok(())
    }

    /// Ensures the slot's pool can satisfy one worst-case batch, resetting it
    /// (after the caller has waited the slot's fence) when it cannot.
    pub fn prepare(
        &self,
        slot: usize,
        sets_needed: u32,
        storage_buffers_needed: u32,
    ) -> Result<(), VulkanKernelError> {
        let mut state = self
            .slots
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        let needs_reset = state.used_sets.saturating_add(sets_needed) > self.max_sets
            || state.used_buffers.saturating_add(storage_buffers_needed) > self.max_storage_buffers;
        if needs_reset {
            Self::reset_locked(&self.device, &mut state)?;
        }
        Ok(())
    }

    #[inline]
    pub fn allocate(
        &self,
        slot: usize,
        layout: vk::DescriptorSetLayout,
        buffers: &[DescriptorBinding<'_>],
    ) -> Result<vk::DescriptorSet, VulkanKernelError> {
        let mut state = self
            .slots
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        let key = DescriptorKey::new(layout, buffers);
        if let Some(key) = key {
            let hit = state
                .cache
                .get(&key)
                .and_then(|entry| entry.is_live().then_some(entry.set));
            if let Some(set) = hit {
                state.stats.hits = state.stats.hits.saturating_add(1);
                return Ok(set);
            }
            state.cache.remove(&key);
        }
        state.stats.misses = state.stats.misses.saturating_add(1);
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(state.pool)
            .set_layouts(&layouts);
        let sets = unsafe { self.device.allocate_descriptor_sets(&info) }
            .map_err(|e| VulkanKernelError::Runtime(format!("allocate descriptor set: {e:?}")))?;
        let set = sets[0];
        write_buffer_descriptors(&self.device, set, buffers)?;
        if let Some(key) = key {
            let weaks = std::array::from_fn(|index| {
                buffers
                    .get(index)
                    .map(|(_, buffer, _, _)| Arc::downgrade(buffer))
                    .unwrap_or_else(Weak::new)
            });
            state.cache.insert(
                key,
                CacheEntry {
                    set,
                    weaks,
                    len: buffers.len() as u8,
                },
            );
        }
        state.used_sets = state.used_sets.saturating_add(1);
        state.used_buffers = state.used_buffers.saturating_add(buffers.len() as u32);
        state.stats.sets_allocated = state.stats.sets_allocated.saturating_add(1);
        Ok(set)
    }

    pub fn stats(&self) -> Result<DescriptorCacheStats, VulkanKernelError> {
        let mut total = DescriptorCacheStats::default();
        for slot in &self.slots {
            let state = slot
                .lock()
                .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
            total.hits = total.hits.saturating_add(state.stats.hits);
            total.misses = total.misses.saturating_add(state.stats.misses);
            total.sets_allocated = total
                .sets_allocated
                .saturating_add(state.stats.sets_allocated);
            total.pool_resets = total.pool_resets.saturating_add(state.stats.pool_resets);
        }
        Ok(total)
    }

    pub fn slot_stats(&self, slot: usize) -> Result<DescriptorCacheStats, VulkanKernelError> {
        let state = self
            .slots
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        Ok(state.stats)
    }

    pub fn reset(&self, slot: usize) -> Result<(), VulkanKernelError> {
        let mut state = self
            .slots
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        Self::reset_locked(&self.device, &mut state)
    }
}

impl Drop for DescriptorPoolRing {
    fn drop(&mut self) {
        for slot in &self.slots {
            if let Ok(state) = slot.lock() {
                unsafe { self.device.destroy_descriptor_pool(state.pool, None) };
            }
        }
    }
}

/// Writes storage-buffer descriptors into `set`.
pub fn write_buffer_descriptors(
    device: &ash::Device,
    set: vk::DescriptorSet,
    buffers: &[DescriptorBinding<'_>],
) -> Result<(), VulkanKernelError> {
    if buffers.is_empty() {
        return Ok(());
    }
    if buffers.len() <= MAX_DESCRIPTOR_BUFFERS {
        let mut infos = std::array::from_fn::<_, MAX_DESCRIPTOR_BUFFERS, _>(|_| {
            vk::DescriptorBufferInfo::default()
        });
        for (index, (_, buffer, offset, range)) in buffers.iter().enumerate() {
            infos[index] = vk::DescriptorBufferInfo::default()
                .buffer(buffer.buffer())
                .offset(*offset)
                .range(*range);
        }
        let mut writes = std::array::from_fn::<_, MAX_DESCRIPTOR_BUFFERS, _>(|_| {
            vk::WriteDescriptorSet::default()
        });
        for (index, (binding, _, _, _)) in buffers.iter().enumerate() {
            writes[index] = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[index]));
        }
        unsafe { device.update_descriptor_sets(&writes[..buffers.len()], &[]) };
        return Ok(());
    }
    // Rare >12-binding fallback keeps the previous allocation-based path.
    let infos: Vec<_> = buffers
        .iter()
        .map(|(_, buffer, offset, range)| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer.buffer())
                .offset(*offset)
                .range(*range)
        })
        .collect();
    let writes: Vec<_> = buffers
        .iter()
        .zip(infos.iter())
        .map(|(&(binding, _, _, _), info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info))
        })
        .collect();
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(())
}

/// Owns either the classic descriptor-pool ring or the descriptor-buffer slab
/// ring, selected from the device capabilities.
pub enum DescriptorResources {
    Classic(Arc<DescriptorPoolRing>),
    Buffer(Arc<DescriptorBufferRing>),
}

impl DescriptorResources {
    pub fn new(
        context: &VulkanContext,
        allocator: Arc<GpuAllocator>,
        slot_count: usize,
        max_sets: u32,
        max_storage_buffers: u32,
    ) -> Result<Self, VulkanKernelError> {
        if let Some(device) = context.descriptor_buffer_device() {
            Ok(Self::Buffer(Arc::new(DescriptorBufferRing::new(
                device.clone(),
                allocator,
                slot_count,
            ))))
        } else {
            Ok(Self::Classic(Arc::new(DescriptorPoolRing::new(
                &context.device,
                slot_count,
                max_sets,
                max_storage_buffers,
            )?)))
        }
    }

    pub fn descriptor_buffer_device(&self) -> Option<&DescriptorBufferDevice> {
        match self {
            Self::Classic(_) => None,
            Self::Buffer(ring) => Some(ring.device()),
        }
    }

    pub fn is_descriptor_buffer(&self) -> bool {
        matches!(self, Self::Buffer(_))
    }

    pub fn prepare(
        &self,
        slot: usize,
        sets_needed: u32,
        storage_buffers_needed: u32,
    ) -> Result<(), VulkanKernelError> {
        match self {
            Self::Classic(pool) => pool.prepare(slot, sets_needed, storage_buffers_needed),
            Self::Buffer(ring) => ring.prepare(slot),
        }
    }

    pub fn allocate(
        &self,
        slot: usize,
        layout: &DescriptorSetLayout,
        buffers: &[DescriptorBinding<'_>],
    ) -> Result<DescriptorSetRef, VulkanKernelError> {
        match self {
            Self::Classic(pool) => Ok(DescriptorSetRef::Classic(pool.allocate(
                slot,
                layout.handle(),
                buffers,
            )?)),
            Self::Buffer(ring) => ring.allocate(slot, layout, buffers),
        }
    }

    pub fn stats(&self) -> Result<DescriptorCacheStats, VulkanKernelError> {
        match self {
            Self::Classic(pool) => pool.stats(),
            Self::Buffer(ring) => ring.stats(),
        }
    }

    pub fn slot_stats(&self, slot: usize) -> Result<DescriptorCacheStats, VulkanKernelError> {
        match self {
            Self::Classic(pool) => pool.slot_stats(slot),
            Self::Buffer(ring) => ring.slot_stats(slot),
        }
    }

    pub fn reset(&self, slot: usize) -> Result<(), VulkanKernelError> {
        match self {
            Self::Classic(pool) => pool.reset(slot),
            Self::Buffer(ring) => ring.reset(slot),
        }
    }
}
