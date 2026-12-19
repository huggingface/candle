use std::sync::Mutex;

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, Allocator, AllocatorCreateDesc};
use gpu_allocator::{AllocationSizes, AllocatorDebugSettings};

use crate::err::VulkanKernelError;

use super::context::VulkanContext;

/// Thread-safe owner of the `gpu-allocator` Vulkan allocator.
pub struct GpuAllocator {
    device: ash::Device,
    allocator: Mutex<Allocator>,
    buffer_device_address: bool,
}

impl GpuAllocator {
    pub fn new(context: &VulkanContext) -> Result<Self, VulkanKernelError> {
        let mut debug_settings = AllocatorDebugSettings::default();
        debug_settings.log_leaks_on_shutdown = true;
        let buffer_device_address = context.capabilities.descriptor_buffer;
        let desc = AllocatorCreateDesc {
            instance: context.instance.clone(),
            device: context.device.clone(),
            physical_device: context.physical_device,
            debug_settings,
            buffer_device_address,
            allocation_sizes: AllocationSizes::default(),
        };
        let allocator = Allocator::new(&desc)
            .map_err(|e| VulkanKernelError::Runtime(format!("gpu-allocator: {e}")))?;
        Ok(Self {
            device: context.device.clone(),
            allocator: Mutex::new(allocator),
            buffer_device_address,
        })
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    pub fn buffer_device_address(&self) -> bool {
        self.buffer_device_address
    }

    pub fn allocate(
        &self,
        desc: &AllocationCreateDesc<'_>,
    ) -> Result<Allocation, VulkanKernelError> {
        let mut allocator = self
            .allocator
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        allocator
            .allocate(desc)
            .map_err(|e| VulkanKernelError::Runtime(format!("allocate: {e}")))
    }

    pub fn free(&self, allocation: Allocation) -> Result<(), VulkanKernelError> {
        let mut allocator = self
            .allocator
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        allocator
            .free(allocation)
            .map_err(|e| VulkanKernelError::Runtime(format!("free: {e}")))
    }

    pub fn report(&self) -> String {
        match self.allocator.lock() {
            Ok(allocator) => format!("{:?}", allocator.generate_report()),
            Err(e) => format!("allocator lock poisoned: {e}"),
        }
    }
}

/// Convenience wrapper for the `vk::Buffer` allocation requirements.
pub fn buffer_requirements(device: &ash::Device, buffer: vk::Buffer) -> vk::MemoryRequirements {
    unsafe { device.get_buffer_memory_requirements(buffer) }
}
