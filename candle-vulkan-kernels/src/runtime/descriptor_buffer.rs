use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::err::VulkanKernelError;

use super::allocator::GpuAllocator;
use super::buffer::GpuBuffer;
use super::descriptor::{
    DescriptorBinding, DescriptorBufferLayout, DescriptorCacheStats, DescriptorKey,
    DescriptorSetLayout, DescriptorSetRef, MAX_DESCRIPTOR_BUFFERS,
};
use super::fx::FxBuildHasher;

/// Initial slab chunk size per fence slot. Decode batches usually fit in one
/// chunk; unusually large prefill batches grow additional chunks on demand.
const DEFAULT_CHUNK_SIZE: vk::DeviceSize = 64 * 1024;
/// Extra chunks beyond this are released when a slot is reset after its
/// fence has signaled, keeping descriptor-buffer memory bounded.
const RETAINED_CHUNKS: usize = 4;

#[inline]
fn align_up(value: vk::DeviceSize, alignment: vk::DeviceSize) -> vk::DeviceSize {
    if alignment <= 1 {
        value
    } else {
        value.div_ceil(alignment) * alignment
    }
}

/// Device-level `VK_EXT_descriptor_buffer` entry points and layout metadata.
#[derive(Clone)]
pub struct DescriptorBufferDevice {
    ext: ash::ext::descriptor_buffer::Device,
    alignment: vk::DeviceSize,
    storage_buffer_size: vk::DeviceSize,
}

impl DescriptorBufferDevice {
    pub fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        alignment: vk::DeviceSize,
        storage_buffer_size: vk::DeviceSize,
    ) -> Self {
        Self {
            ext: ash::ext::descriptor_buffer::Device::load(instance, device),
            alignment: alignment.max(1),
            storage_buffer_size,
        }
    }

    #[inline]
    pub fn alignment(&self) -> vk::DeviceSize {
        self.alignment
    }

    #[inline]
    pub fn storage_buffer_size(&self) -> vk::DeviceSize {
        self.storage_buffer_size
    }

    #[inline]
    pub fn layout_size(&self, layout: vk::DescriptorSetLayout) -> vk::DeviceSize {
        unsafe { self.ext.get_descriptor_set_layout_size(layout) }
    }

    #[inline]
    pub fn binding_offset(&self, layout: vk::DescriptorSetLayout, binding: u32) -> vk::DeviceSize {
        unsafe {
            self.ext
                .get_descriptor_set_layout_binding_offset(layout, binding)
        }
    }

    #[inline]
    pub fn write_storage_buffer_descriptor(
        &self,
        dst: &mut [u8],
        address: vk::DeviceAddress,
        range: vk::DeviceSize,
    ) {
        let address_info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range)
            .format(vk::Format::UNDEFINED);
        let info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .data(vk::DescriptorDataEXT {
                p_storage_buffer: &address_info,
            });
        unsafe { self.ext.get_descriptor(&info, dst) };
    }

    #[inline]
    pub(crate) fn cmd_bind_resource_buffer(
        &self,
        command_buffer: vk::CommandBuffer,
        address: vk::DeviceAddress,
    ) {
        let binding = vk::DescriptorBufferBindingInfoEXT::default()
            .address(address)
            .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT);
        unsafe {
            self.ext
                .cmd_bind_descriptor_buffers(command_buffer, &[binding])
        };
    }

    #[inline]
    pub(crate) fn cmd_set_offsets(
        &self,
        command_buffer: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        offset: vk::DeviceSize,
    ) {
        let buffer_indices = [0u32];
        let offsets = [offset];
        unsafe {
            self.ext.cmd_set_descriptor_buffer_offsets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &buffer_indices,
                &offsets,
            )
        };
    }
}

struct DescriptorBufferChunk {
    buffer: GpuBuffer,
    address: vk::DeviceAddress,
    size: vk::DeviceSize,
}

struct CachedBufferDescriptor {
    address: vk::DeviceAddress,
    offset: vk::DeviceSize,
    weaks: [Weak<GpuBuffer>; MAX_DESCRIPTOR_BUFFERS],
    len: u8,
}

impl CachedBufferDescriptor {
    fn is_live(&self) -> bool {
        self.weaks[..self.len as usize]
            .iter()
            .all(|weak| weak.strong_count() > 0)
    }
}

struct DescriptorBufferSlot {
    chunks: Vec<DescriptorBufferChunk>,
    current_chunk: usize,
    offset: vk::DeviceSize,
    used_chunks: usize,
    cache: HashMap<DescriptorKey, CachedBufferDescriptor, FxBuildHasher>,
    stats: DescriptorCacheStats,
}

impl DescriptorBufferSlot {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            current_chunk: 0,
            offset: 0,
            used_chunks: 0,
            cache: HashMap::with_hasher(FxBuildHasher),
            stats: DescriptorCacheStats::default(),
        }
    }

    fn reset(&mut self) {
        let keep = self.used_chunks.clamp(1, RETAINED_CHUNKS);
        if self.chunks.len() > keep {
            self.chunks.truncate(keep);
        }
        self.current_chunk = 0;
        self.offset = 0;
        self.used_chunks = 0;
        self.cache.clear();
        self.stats.pool_resets = self.stats.pool_resets.saturating_add(1);
    }
}

/// Persistent mapped descriptor-buffer slabs, one arena per fence slot.
pub struct DescriptorBufferRing {
    device: DescriptorBufferDevice,
    allocator: Arc<GpuAllocator>,
    slots: Vec<Mutex<DescriptorBufferSlot>>,
}

impl DescriptorBufferRing {
    pub fn new(
        device: DescriptorBufferDevice,
        allocator: Arc<GpuAllocator>,
        slot_count: usize,
    ) -> Self {
        let slots = (0..slot_count)
            .map(|_| Mutex::new(DescriptorBufferSlot::new()))
            .collect();
        Self {
            device,
            allocator,
            slots,
        }
    }

    pub fn device(&self) -> &DescriptorBufferDevice {
        &self.device
    }

    fn slot(
        &self,
        slot: usize,
    ) -> Result<std::sync::MutexGuard<'_, DescriptorBufferSlot>, VulkanKernelError> {
        self.slots
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("descriptor buffer slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))
    }

    fn create_chunk(
        allocator: &Arc<GpuAllocator>,
        size: vk::DeviceSize,
    ) -> Result<DescriptorBufferChunk, VulkanKernelError> {
        let buffer = GpuBuffer::new(
            allocator.clone(),
            size,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
            MemoryLocation::CpuToGpu,
            "descriptor-buffer",
        )?;
        let address = buffer.device_address().ok_or_else(|| {
            VulkanKernelError::Runtime("descriptor buffer has no device address".to_string())
        })?;
        let size = buffer.size();
        Ok(DescriptorBufferChunk {
            buffer,
            address,
            size,
        })
    }

    fn write_set(
        chunk: &DescriptorBufferChunk,
        device: &DescriptorBufferDevice,
        layout: &DescriptorBufferLayout,
        set_offset: vk::DeviceSize,
        buffers: &[DescriptorBinding<'_>],
    ) -> Result<(), VulkanKernelError> {
        let descriptor_size = device.storage_buffer_size();
        if descriptor_size == 0 {
            return Err(VulkanKernelError::Runtime(
                "descriptor buffer storage descriptor size is zero".into(),
            ));
        }
        for (binding, buffer, offset, range) in buffers {
            let binding_offset = layout.binding_offset(*binding).ok_or_else(|| {
                VulkanKernelError::Runtime(format!(
                    "missing descriptor buffer binding offset for binding {binding}"
                ))
            })?;
            let address = buffer.device_address().ok_or_else(|| {
                VulkanKernelError::Runtime(
                    "bound buffer was not created with a device address".into(),
                )
            })?;
            let dst_offset = set_offset + binding_offset;
            let dst = chunk.buffer.mapped_mut_ptr(dst_offset, descriptor_size)?;
            let dst = unsafe { std::slice::from_raw_parts_mut(dst, descriptor_size as usize) };
            device.write_storage_buffer_descriptor(dst, address + *offset, *range);
        }
        Ok(())
    }

    /// Resets the slot's slab and cache. The caller must have waited for the
    /// slot's fence so no in-flight command buffer still references it.
    pub fn prepare(&self, slot: usize) -> Result<(), VulkanKernelError> {
        let mut state = self.slot(slot)?;
        state.reset();
        Ok(())
    }

    pub fn allocate(
        &self,
        slot: usize,
        layout: &DescriptorSetLayout,
        buffers: &[DescriptorBinding<'_>],
    ) -> Result<DescriptorSetRef, VulkanKernelError> {
        let db_layout = layout.descriptor_buffer_layout().ok_or_else(|| {
            VulkanKernelError::Runtime(
                "descriptor set layout lacks descriptor buffer metadata".into(),
            )
        })?;
        let mut state = self.slot(slot)?;
        let key = DescriptorKey::new(layout.handle(), buffers);
        if let Some(key) = key {
            let hit = state
                .cache
                .get(&key)
                .and_then(|entry| entry.is_live().then_some((entry.address, entry.offset)));
            if let Some((address, offset)) = hit {
                state.stats.hits = state.stats.hits.saturating_add(1);
                return Ok(DescriptorSetRef::Buffer { address, offset });
            }
            state.cache.remove(&key);
        }
        state.stats.misses = state.stats.misses.saturating_add(1);

        let alignment = self.device.alignment();
        let set_size = db_layout.size();
        let chunk_size = align_up(set_size.max(1), alignment).max(DEFAULT_CHUNK_SIZE);
        let mut start = align_up(state.offset, alignment);
        loop {
            if state.chunks.is_empty() {
                let chunk = Self::create_chunk(&self.allocator, chunk_size)?;
                state.chunks.push(chunk);
                state.current_chunk = 0;
                state.offset = 0;
                start = 0;
            }
            let current = state.current_chunk;
            let (address, current_size) = {
                let chunk = &state.chunks[current];
                (chunk.address, chunk.size)
            };
            if start.saturating_add(set_size) > current_size {
                state.current_chunk += 1;
                if state.current_chunk >= state.chunks.len() {
                    let chunk = Self::create_chunk(&self.allocator, chunk_size)?;
                    state.chunks.push(chunk);
                }
                state.offset = 0;
                start = 0;
                continue;
            }
            Self::write_set(
                &state.chunks[current],
                &self.device,
                db_layout,
                start,
                buffers,
            )?;
            state.offset = start + set_size;
            state.used_chunks = state.used_chunks.max(current + 1);
            if let Some(key) = key {
                let weaks = std::array::from_fn(|index| {
                    buffers
                        .get(index)
                        .map(|(_, buffer, _, _)| Arc::downgrade(buffer))
                        .unwrap_or_else(Weak::new)
                });
                state.cache.insert(
                    key,
                    CachedBufferDescriptor {
                        address,
                        offset: start,
                        weaks,
                        len: buffers.len() as u8,
                    },
                );
            }
            state.stats.sets_allocated = state.stats.sets_allocated.saturating_add(1);
            return Ok(DescriptorSetRef::Buffer {
                address,
                offset: start,
            });
        }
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
        let state = self.slot(slot)?;
        Ok(state.stats)
    }

    pub fn reset(&self, slot: usize) -> Result<(), VulkanKernelError> {
        let mut state = self.slot(slot)?;
        state.reset();
        Ok(())
    }
}
