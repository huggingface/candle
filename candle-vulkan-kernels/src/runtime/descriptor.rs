use std::sync::Mutex;

use ash::vk;

use crate::err::VulkanKernelError;

use super::vk_ok;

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
/// batch that used it has signaled.
pub struct DescriptorPoolRing {
    device: ash::Device,
    pools: Vec<Mutex<vk::DescriptorPool>>,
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
        Ok(Self {
            device: device.clone(),
            pools,
        })
    }

    pub fn allocate(
        &self,
        slot: usize,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, VulkanKernelError> {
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
        Ok(sets[0])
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
        })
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
    buffers: &[(u32, vk::Buffer, u64, u64)],
) -> Result<(), VulkanKernelError> {
    let infos: Vec<_> = buffers
        .iter()
        .map(|&(_, buffer, offset, range)| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(range)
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
