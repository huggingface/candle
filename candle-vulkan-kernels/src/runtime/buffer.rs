use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationScheme};
use gpu_allocator::MemoryLocation;

use crate::err::VulkanKernelError;

use super::allocator::GpuAllocator;
use super::vk_ok;

/// A raw pointer into host-visible memory. The allocation owner guarantees
/// the mapping stays valid for the lifetime of the `GpuBuffer`.
struct MappedPtr(NonNull<u8>);
unsafe impl Send for MappedPtr {}
unsafe impl Sync for MappedPtr {}

/// A `VkBuffer` plus its `gpu-allocator` allocation.
pub struct GpuBuffer {
    allocator: Arc<GpuAllocator>,
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    size: u64,
    usage: vk::BufferUsageFlags,
    mapped: Option<MappedPtr>,
    device_address: OnceLock<vk::DeviceAddress>,
}

impl GpuBuffer {
    pub fn new(
        allocator: Arc<GpuAllocator>,
        size: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
        name: &str,
    ) -> Result<Self, VulkanKernelError> {
        let size = size.max(1);
        let usage = if allocator.buffer_device_address() {
            usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            usage
        };
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = allocator.device();
        let buffer = unsafe { device.create_buffer(&info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("create buffer: {e:?}")))?;
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocation = allocator.allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
            name,
            requirements,
            location,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        let memory = unsafe { allocation.memory() };
        unsafe { device.bind_buffer_memory(buffer, memory, allocation.offset()) }
            .map_err(|e| VulkanKernelError::Runtime(format!("bind buffer memory: {e:?}")))?;
        let mapped = allocation.mapped_ptr().map(|p| MappedPtr(p.cast()));
        Ok(Self {
            allocator,
            buffer,
            allocation: Some(allocation),
            size,
            usage,
            mapped,
            device_address: OnceLock::new(),
        })
    }

    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn usage(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    pub fn allocator(&self) -> &Arc<GpuAllocator> {
        &self.allocator
    }

    /// Device address of the buffer, for descriptor buffers and buffer device
    /// address access. Returns `None` unless the buffer was created with
    /// `SHADER_DEVICE_ADDRESS`.
    pub fn device_address(&self) -> Option<vk::DeviceAddress> {
        if !self
            .usage
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        {
            return None;
        }
        Some(*self.device_address.get_or_init(|| unsafe {
            self.allocator.device().get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(self.buffer),
            )
        }))
    }

    /// Returns a host pointer to `len` mapped bytes at `offset`. The caller
    /// must ensure no device access overlaps the range being written.
    pub fn mapped_mut_ptr(&self, offset: u64, len: u64) -> Result<*mut u8, VulkanKernelError> {
        let ptr = self
            .mapped
            .as_ref()
            .ok_or_else(|| VulkanKernelError::Runtime("buffer is not host visible".into()))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| VulkanKernelError::Runtime("mapped range overflow".into()))?;
        if end > self.size {
            return Err(VulkanKernelError::Runtime(
                "mapped range out of bounds".into(),
            ));
        }
        Ok(unsafe { ptr.0.as_ptr().add(offset as usize) })
    }

    /// Copies bytes into a host-visible allocation. The caller must ensure
    /// the GPU is not using the range.
    pub fn write_mapped(&self, offset: u64, data: &[u8]) -> Result<(), VulkanKernelError> {
        let ptr = self
            .mapped
            .as_ref()
            .ok_or_else(|| VulkanKernelError::Runtime("buffer is not host visible".into()))?;
        if offset + data.len() as u64 > self.size {
            return Err(VulkanKernelError::Runtime(
                "mapped write out of bounds".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                ptr.0.as_ptr().add(offset as usize),
                data.len(),
            )
        };
        Ok(())
    }

    /// Whether the backing allocation is host-coherent (`HOST_COHERENT`), so
    /// mapped writes need no explicit flush.
    pub fn is_host_coherent(&self) -> bool {
        self.allocation
            .as_ref()
            .map(|allocation| {
                allocation
                    .memory_properties()
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .unwrap_or(false)
    }

    /// Flushes `offset..offset+len` mapped host writes to the device when the
    /// backing memory is not host-coherent. On coherent memory this is a
    /// no-op. The range is validated against the buffer size, and the whole
    /// underlying allocation is flushed because `gpu-allocator` suballocates
    /// chunks shared by multiple buffers.
    pub fn flush_mapped_range(&self, offset: u64, len: u64) -> Result<(), VulkanKernelError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| VulkanKernelError::Runtime("mapped flush range overflow".into()))?;
        if end > self.size {
            return Err(VulkanKernelError::Runtime(
                "mapped flush range out of bounds".into(),
            ));
        }
        if self.mapped.is_none() {
            return Err(VulkanKernelError::Runtime(
                "buffer is not host visible".into(),
            ));
        }
        let Some(allocation) = self.allocation.as_ref() else {
            return Ok(());
        };
        if allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            return Ok(());
        }
        let memory = unsafe { allocation.memory() };
        let range = vk::MappedMemoryRange::default()
            .memory(memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        vk_ok(unsafe { self.allocator.device().flush_mapped_memory_ranges(&[range]) })
    }

    /// Invalidates an `offset..offset+len` host-visible mapping range after
    /// device writes when the memory is not host-coherent.
    pub fn invalidate_mapped_range(&self, offset: u64, len: u64) -> Result<(), VulkanKernelError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| VulkanKernelError::Runtime("mapped invalidate range overflow".into()))?;
        if end > self.size {
            return Err(VulkanKernelError::Runtime(
                "mapped invalidate range out of bounds".into(),
            ));
        }
        if self.mapped.is_none() {
            return Err(VulkanKernelError::Runtime(
                "buffer is not host visible".into(),
            ));
        }
        let Some(allocation) = self.allocation.as_ref() else {
            return Ok(());
        };
        if allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            return Ok(());
        }
        let memory = unsafe { allocation.memory() };
        let range = vk::MappedMemoryRange::default()
            .memory(memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        vk_ok(unsafe {
            self.allocator
                .device()
                .invalidate_mapped_memory_ranges(&[range])
        })
    }

    /// Copies bytes out of a host-visible allocation. The caller must ensure
    /// the GPU has finished writing the range.
    pub fn read_mapped(&self, offset: u64, len: usize) -> Result<Vec<u8>, VulkanKernelError> {
        let ptr = self
            .mapped
            .as_ref()
            .ok_or_else(|| VulkanKernelError::Runtime("buffer is not host visible".into()))?;
        if offset + len as u64 > self.size {
            return Err(VulkanKernelError::Runtime(
                "mapped read out of bounds".into(),
            ));
        }
        let mut out = vec![0u8; len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.0.as_ptr().add(offset as usize),
                out.as_mut_ptr(),
                len,
            )
        };
        Ok(out)
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        let device = self.allocator.device();
        unsafe { device.destroy_buffer(self.buffer, None) };
        if let Some(allocation) = self.allocation.take() {
            if let Err(e) = self.allocator.free(allocation) {
                eprintln!("failed to free Vulkan allocation: {e}");
            }
        }
    }
}

/// A typed view into a `GpuBuffer`.
pub struct BufferView<T> {
    buffer: Arc<GpuBuffer>,
    offset: u64,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> std::fmt::Debug for BufferView<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferView")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}
impl<T> Clone for BufferView<T> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            offset: self.offset,
            len: self.len,
            _marker: PhantomData,
        }
    }
}

impl<T> BufferView<T> {
    pub fn new(buffer: Arc<GpuBuffer>, offset: u64, len: usize) -> Self {
        Self {
            buffer,
            offset,
            len,
            _marker: PhantomData,
        }
    }

    pub fn buffer(&self) -> &Arc<GpuBuffer> {
        &self.buffer
    }

    /// Byte offset from the start of the underlying allocation.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Size in bytes.
    pub fn size(&self) -> u64 {
        (self.len * std::mem::size_of::<T>()) as u64
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn slice(&self, range: Range<u64>) -> Self {
        let start = range.start as usize;
        let end = range.end as usize;
        assert!(start <= end && end <= self.len);
        let elem = std::mem::size_of::<T>() as u64;
        Self {
            buffer: self.buffer.clone(),
            offset: self.offset + range.start * elem,
            len: end - start,
            _marker: PhantomData,
        }
    }

    pub fn as_u8(&self) -> BufferView<u8> {
        BufferView {
            buffer: self.buffer.clone(),
            offset: self.offset,
            len: self.size() as usize,
            _marker: PhantomData,
        }
    }

    pub fn cast_aligned<U>(&self) -> Result<BufferView<U>, VulkanKernelError> {
        let align = std::mem::align_of::<U>() as u64;
        let size = std::mem::size_of::<U>();
        if !self.offset.is_multiple_of(align) || !self.size().is_multiple_of(size as u64) {
            return Err(VulkanKernelError::Runtime(format!(
                "cannot cast view of {} bytes at offset {} to {}",
                self.size(),
                self.offset,
                std::any::type_name::<U>()
            )));
        }
        Ok(BufferView {
            buffer: self.buffer.clone(),
            offset: self.offset,
            len: self.size() as usize / size,
            _marker: PhantomData,
        })
    }
}

pub fn create_buffer(
    allocator: Arc<GpuAllocator>,
    size: u64,
    usage: vk::BufferUsageFlags,
    location: MemoryLocation,
    name: &str,
) -> Result<Arc<GpuBuffer>, VulkanKernelError> {
    Ok(Arc::new(GpuBuffer::new(
        allocator, size, usage, location, name,
    )?))
}

pub fn buffer_usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
}
