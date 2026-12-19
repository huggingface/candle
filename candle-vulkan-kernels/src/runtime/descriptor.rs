use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use ash::vk::Handle;

use crate::err::VulkanKernelError;

use super::buffer::GpuBuffer;
use super::fx::{FxBuildHasher, FxHasher};
use super::vk_ok;

/// Maximum buffer bindings tracked per descriptor set (covers the 11-binding
/// fused Q/K norm+RoPE+KV kernel in the fixed-array descriptor fast path).
pub(crate) const MAX_DESCRIPTOR_BUFFERS: usize = 12;

/// A borrowed storage-buffer binding: `(binding, buffer, offset, range)`.
pub type DescriptorBinding<'a> = (u32, &'a Arc<GpuBuffer>, u64, u64);

#[derive(Clone, Copy, Debug)]
struct DescriptorKey {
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
    fn new(layout: vk::DescriptorSetLayout, buffers: &[DescriptorBinding<'_>]) -> Option<Self> {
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

/// A compute descriptor set layout with one storage-buffer binding per entry.
pub struct DescriptorSetLayout {
    device: ash::Device,
    layout: vk::DescriptorSetLayout,
}

impl DescriptorSetLayout {
    pub fn new(device: &ash::Device, bindings: &[u32]) -> Result<Self, VulkanKernelError> {
        let bindings: Vec<_> = bindings
            .iter()
            .map(|&binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let layout = unsafe { device.create_descriptor_set_layout(&info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("descriptor set layout: {e:?}")))?;
        Ok(Self {
            device: device.clone(),
            layout,
        })
    }

    pub fn handle(&self) -> vk::DescriptorSetLayout {
        self.layout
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
