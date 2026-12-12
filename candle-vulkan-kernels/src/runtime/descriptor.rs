use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use ash::vk::Handle;

use crate::err::VulkanKernelError;

use super::buffer::GpuBuffer;
use super::fx::{FxBuildHasher, FxHasher};
use super::vk_ok;

const MAX_CACHED_BUFFERS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DescriptorKey {
    hash: u64,
    layout: u64,
    len: u8,
    buffers: [(u32, u64, u64, u64); MAX_CACHED_BUFFERS],
}

impl Hash for DescriptorKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

impl DescriptorKey {
    fn new(
        layout: vk::DescriptorSetLayout,
        buffers: &[(u32, Arc<GpuBuffer>, u64, u64)],
    ) -> Option<Self> {
        if buffers.len() > MAX_CACHED_BUFFERS {
            return None;
        }
        let mut key = Self {
            hash: 0,
            layout: layout.as_raw(),
            len: buffers.len() as u8,
            buffers: [(0, 0, 0, 0); MAX_CACHED_BUFFERS],
        };
        for (index, (binding, buffer, offset, range)) in buffers.iter().enumerate() {
            key.buffers[index] = (*binding, buffer.buffer().as_raw(), *offset, *range);
        }
        let mut hasher = FxHasher::default();
        key.layout.hash(&mut hasher);
        key.len.hash(&mut hasher);
        key.buffers.hash(&mut hasher);
        key.hash = hasher.finish();
        Some(key)
    }
}

type CacheMap = HashMap<DescriptorKey, (vk::DescriptorSet, Vec<Weak<GpuBuffer>>), FxBuildHasher>;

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

/// A ring of descriptor pools. A pool is reset only after the fence for the
/// batch that used it has signaled, and only when the next batch's
/// worst-case descriptor demand would not fit in the remaining capacity.
pub struct DescriptorPoolRing {
    device: ash::Device,
    pools: Vec<Mutex<vk::DescriptorPool>>,
    max_sets: u32,
    max_storage_buffers: u32,
    used: Vec<Mutex<(u32, u32)>>,
    cache: Vec<Mutex<CacheMap>>,
}

impl DescriptorPoolRing {
    pub fn new(
        device: &ash::Device,
        slots: usize,
        max_sets: u32,
        max_storage_buffers: u32,
    ) -> Result<Self, VulkanKernelError> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(max_storage_buffers)];
        let mut pools = Vec::with_capacity(slots);
        for _ in 0..slots {
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(max_sets)
                .pool_sizes(&sizes);
            let pool = unsafe { device.create_descriptor_pool(&info, None) }
                .map_err(|e| VulkanKernelError::Runtime(format!("descriptor pool: {e:?}")))?;
            pools.push(Mutex::new(pool));
        }
        let used = (0..slots).map(|_| Mutex::new((0, 0))).collect();
        let cache = (0..slots)
            .map(|_| Mutex::new(HashMap::with_hasher(FxBuildHasher)))
            .collect();
        Ok(Self {
            device: device.clone(),
            pools,
            max_sets,
            max_storage_buffers,
            used,
            cache,
        })
    }

    /// Ensures the slot's pool can satisfy one worst-case batch, resetting it
    /// (after the caller has waited the slot's fence) when it cannot.
    pub fn prepare(
        &self,
        slot: usize,
        sets_needed: u32,
        storage_buffers_needed: u32,
    ) -> Result<(), VulkanKernelError> {
        let used = self
            .used
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        let needs_reset = used.0.saturating_add(sets_needed) > self.max_sets
            || used.1.saturating_add(storage_buffers_needed) > self.max_storage_buffers;
        drop(used);
        if needs_reset {
            self.reset(slot)?;
        }
        Ok(())
    }

    pub fn allocate(
        &self,
        slot: usize,
        layout: vk::DescriptorSetLayout,
        buffers: &[(u32, Arc<GpuBuffer>, u64, u64)],
    ) -> Result<vk::DescriptorSet, VulkanKernelError> {
        let key = DescriptorKey::new(layout, buffers);
        if let Some(key) = key {
            let mut cache = self
                .cache
                .get(slot)
                .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
                .lock()
                .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
            let mut hit = None;
            if let Some((set, weaks)) = cache.get(&key) {
                if weaks.iter().all(|weak| weak.strong_count() > 0) {
                    hit = Some(*set);
                }
            }
            if hit.is_none() {
                cache.remove(&key);
            }
            drop(cache);
            if let Some(set) = hit {
                return Ok(set);
            }
        }
        let pool = *self
            .pools
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        let sets = unsafe { self.device.allocate_descriptor_sets(&info) }
            .map_err(|e| VulkanKernelError::Runtime(format!("allocate descriptor set: {e:?}")))?;
        let set = sets[0];
        write_buffer_descriptors(&self.device, set, buffers)?;
        if let Some(key) = key {
            let weaks = buffers
                .iter()
                .map(|(_, buffer, _, _)| Arc::downgrade(buffer))
                .collect();
            if let Ok(mut cache) = self
                .cache
                .get(slot)
                .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
                .lock()
            {
                cache.insert(key, (set, weaks));
            }
        }
        if let Ok(mut used) = self
            .used
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
        {
            used.0 = used.0.saturating_add(1);
            used.1 = used.1.saturating_add(buffers.len() as u32);
        }
        Ok(set)
    }

    pub fn reset(&self, slot: usize) -> Result<(), VulkanKernelError> {
        let pool = *self
            .pools
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        vk_ok(unsafe {
            self.device
                .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
        })?;
        if let Some(used) = self.used.get(slot) {
            if let Ok(mut used) = used.lock() {
                *used = (0, 0);
            }
        }
        if let Some(cache) = self.cache.get(slot) {
            if let Ok(mut cache) = cache.lock() {
                cache.clear();
            }
        }
        Ok(())
    }
}

impl Drop for DescriptorPoolRing {
    fn drop(&mut self) {
        for pool in &self.pools {
            if let Ok(pool) = pool.lock() {
                unsafe { self.device.destroy_descriptor_pool(*pool, None) };
            }
        }
    }
}

/// Writes storage-buffer descriptors into `set`.
pub fn write_buffer_descriptors(
    device: &ash::Device,
    set: vk::DescriptorSet,
    buffers: &[(u32, Arc<GpuBuffer>, u64, u64)],
) -> Result<(), VulkanKernelError> {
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
