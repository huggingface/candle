use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::Handle;

use super::buffer::{BufferView, GpuBuffer};
use super::fx::FxBuildHasher;
use super::vk_ok;
use crate::err::VulkanKernelError;

const MAX_DESCRIPTOR_BUFFERS: usize = 8;

/// A ring of command pools. Each in-flight batch owns one slot and one
/// preallocated command buffer; `vkBeginCommandBuffer` implicitly resets a
/// command buffer whose pool was created with `RESET_COMMAND_BUFFER`, so a
/// slot can be reused as soon as its fence signals.
pub struct CommandPoolRing {
    device: ash::Device,
    pools: Vec<Mutex<vk::CommandPool>>,
    command_buffers: Vec<Mutex<vk::CommandBuffer>>,
}

impl CommandPoolRing {
    pub fn new(
        device: &ash::Device,
        queue_family_index: u32,
        slots: usize,
    ) -> Result<Self, VulkanKernelError> {
        let mut pools = Vec::with_capacity(slots);
        let mut command_buffers = Vec::with_capacity(slots);
        for _ in 0..slots {
            let info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = unsafe { device.create_command_pool(&info, None) }
                .map_err(|e| VulkanKernelError::Runtime(format!("command pool: {e:?}")))?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = unsafe { device.allocate_command_buffers(&info) }
                .map_err(|e| VulkanKernelError::Runtime(format!("command buffer: {e:?}")))?[0];
            pools.push(Mutex::new(pool));
            command_buffers.push(Mutex::new(command_buffer));
        }
        Ok(Self {
            device: device.clone(),
            pools,
            command_buffers,
        })
    }

    pub fn begin(&self, slot: usize) -> Result<CommandRecorder<'_>, VulkanKernelError> {
        let command_buffer = *self
            .command_buffers
            .get(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("command pool slot".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(e.to_string()))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        vk_ok(unsafe { self.device.begin_command_buffer(command_buffer, &begin) })?;
        let mut recorder = CommandRecorder::new(&self.device, command_buffer);
        recorder.descriptor_slot = slot;
        Ok(recorder)
    }
}

impl Drop for CommandPoolRing {
    fn drop(&mut self) {
        for pool in &self.pools {
            if let Ok(pool) = pool.lock() {
                unsafe { self.device.destroy_command_pool(*pool, None) };
            }
        }
    }
}

/// A ring of fences, one per in-flight batch. Fences are created on first use
/// so a process with many devices does not exhaust the driver's fence budget
/// before any work is submitted.
pub struct FenceRing {
    device: ash::Device,
    fences: Mutex<Vec<Option<vk::Fence>>>,
}

impl FenceRing {
    pub fn new(device: &ash::Device, count: usize) -> Result<Self, VulkanKernelError> {
        Ok(Self {
            device: device.clone(),
            fences: Mutex::new(vec![None; count]),
        })
    }

    fn ensure(&self, slot: usize) -> Result<vk::Fence, VulkanKernelError> {
        let mut fences = self
            .fences
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(format!("fence lock: {e}")))?;
        let entry = fences
            .get_mut(slot)
            .ok_or_else(|| VulkanKernelError::Runtime("fence slot".into()))?;
        if let Some(fence) = *entry {
            return Ok(fence);
        }
        let info = vk::FenceCreateInfo::default();
        let fence = unsafe { self.device.create_fence(&info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("fence: {e:?}")))?;
        *entry = Some(fence);
        Ok(fence)
    }

    pub fn fence(&self, slot: usize) -> Result<vk::Fence, VulkanKernelError> {
        self.ensure(slot)
    }

    pub fn wait(&self, slot: usize, timeout_ns: u64) -> Result<bool, VulkanKernelError> {
        let fence = self.ensure(slot)?;
        match unsafe { self.device.wait_for_fences(&[fence], true, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(VulkanKernelError::Runtime(format!("wait fence: {e:?}"))),
        }
    }

    pub fn reset(&self, slot: usize) -> Result<(), VulkanKernelError> {
        let fence = self.ensure(slot)?;
        vk_ok(unsafe { self.device.reset_fences(&[fence]) })
    }
}

impl Drop for FenceRing {
    fn drop(&mut self) {
        if let Ok(fences) = self.fences.lock() {
            for fence in fences.iter().flatten() {
                unsafe { self.device.destroy_fence(*fence, None) };
            }
        }
    }
}

/// Records compute dispatches and transfers into a command buffer.
pub struct CommandRecorder<'a> {
    device: &'a ash::Device,
    command_buffer: vk::CommandBuffer,
    descriptor_slot: usize,
    retained: Vec<Arc<GpuBuffer>>,
    descriptor_buffers: [(u32, vk::Buffer); MAX_DESCRIPTOR_BUFFERS],
    descriptor_buffers_len: usize,
    read_bindings: Arc<[u32]>,
    write_bindings: Arc<[u32]>,
    pending_reads: HashSet<u64, FxBuildHasher>,
    pending_writes: HashSet<u64, FxBuildHasher>,
}

impl<'a> CommandRecorder<'a> {
    pub fn new(device: &'a ash::Device, command_buffer: vk::CommandBuffer) -> Self {
        Self {
            device,
            command_buffer,
            descriptor_slot: 0,
            retained: Vec::new(),
            descriptor_buffers: [(0, vk::Buffer::null()); MAX_DESCRIPTOR_BUFFERS],
            descriptor_buffers_len: 0,
            read_bindings: Arc::from([]),
            write_bindings: Arc::from([]),
            pending_reads: HashSet::with_hasher(FxBuildHasher),
            pending_writes: HashSet::with_hasher(FxBuildHasher),
        }
    }

    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.command_buffer
    }

    pub fn descriptor_slot(&self) -> usize {
        self.descriptor_slot
    }
    pub fn retain_buffer(&mut self, buffer: Arc<GpuBuffer>) {
        self.retained.push(buffer);
    }

    pub fn take_retained(&mut self) -> Vec<Arc<GpuBuffer>> {
        std::mem::take(&mut self.retained)
    }

    pub fn bind_pipeline_compute(&mut self, pipeline: vk::Pipeline) {
        let (read_bindings, write_bindings) = super::pipeline::pipeline_access(pipeline);
        self.read_bindings = read_bindings;
        self.write_bindings = write_bindings;
        unsafe {
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                pipeline,
            )
        };
    }

    pub fn set_descriptor_buffers(&mut self, buffers: &[(u32, Arc<GpuBuffer>, u64, u64)]) {
        self.descriptor_buffers_len = buffers.len().min(MAX_DESCRIPTOR_BUFFERS);
        for (index, (binding, buffer, _, _)) in
            buffers.iter().take(MAX_DESCRIPTOR_BUFFERS).enumerate()
        {
            self.descriptor_buffers[index] = (*binding, buffer.buffer());
        }
    }

    fn access_barrier(&mut self, reads: &[vk::Buffer], writes: &[vk::Buffer]) {
        let hazard = reads
            .iter()
            .any(|buffer| self.pending_writes.contains(&buffer.as_raw()))
            || writes.iter().any(|buffer| {
                let raw = buffer.as_raw();
                self.pending_writes.contains(&raw) || self.pending_reads.contains(&raw)
            });
        if hazard {
            self.barrier_all();
            self.pending_reads.clear();
            self.pending_writes.clear();
        }
        self.pending_reads
            .extend(reads.iter().map(|buffer| buffer.as_raw()));
        self.pending_writes
            .extend(writes.iter().map(|buffer| buffer.as_raw()));
    }
    /// Ends recording and submits the command buffer to `queue`, signaling
    /// `fence` on completion.
    pub fn submit(self, queue: vk::Queue, fence: vk::Fence) -> Result<(), VulkanKernelError> {
        vk_ok(unsafe { self.device.end_command_buffer(self.command_buffer) })?;
        let command_buffers = [self.command_buffer];
        let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
        vk_ok(unsafe { self.device.queue_submit(queue, &[submit], fence) })?;
        Ok(())
    }

    pub fn bind_descriptor_sets(&mut self, layout: vk::PipelineLayout, set: vk::DescriptorSet) {
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set],
                &[],
            )
        };
    }

    pub fn push_constants<T: Copy>(&mut self, layout: vk::PipelineLayout, data: &T) {
        let bytes = unsafe {
            std::slice::from_raw_parts(data as *const T as *const u8, std::mem::size_of::<T>())
        };
        unsafe {
            self.device.cmd_push_constants(
                self.command_buffer,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            )
        };
    }

    pub fn dispatch(&mut self, groups: [u32; 3]) {
        let mut reads = [vk::Buffer::null(); MAX_DESCRIPTOR_BUFFERS];
        let mut writes = [vk::Buffer::null(); MAX_DESCRIPTOR_BUFFERS];
        let mut read_count = 0;
        let mut write_count = 0;
        let descriptor_buffers = &self.descriptor_buffers[..self.descriptor_buffers_len];
        for binding in self.read_bindings.iter() {
            if let Some((_, buffer)) = descriptor_buffers
                .iter()
                .find(|(candidate, _)| candidate == binding)
            {
                reads[read_count] = *buffer;
                read_count += 1;
            }
        }
        for binding in self.write_bindings.iter() {
            if let Some((_, buffer)) = descriptor_buffers
                .iter()
                .find(|(candidate, _)| candidate == binding)
            {
                writes[write_count] = *buffer;
                write_count += 1;
            }
        }
        self.access_barrier(&reads[..read_count], &writes[..write_count]);
        unsafe {
            self.device
                .cmd_dispatch(self.command_buffer, groups[0], groups[1], groups[2])
        };
    }

    pub fn copy_buffer<T, U>(
        &mut self,
        src: &BufferView<T>,
        dst: &BufferView<U>,
    ) -> Result<(), VulkanKernelError> {
        if src.size() != dst.size() {
            return Err(VulkanKernelError::Runtime(format!(
                "copy size mismatch: {} vs {}",
                src.size(),
                dst.size()
            )));
        }
        let src_buffer = src.buffer().buffer();
        let dst_buffer = dst.buffer().buffer();
        self.access_barrier(&[src_buffer], &[dst_buffer]);
        self.retained.push(src.buffer().clone());
        self.retained.push(dst.buffer().clone());
        let region = vk::BufferCopy::default()
            .src_offset(src.offset())
            .dst_offset(dst.offset())
            .size(src.size());
        unsafe {
            self.device
                .cmd_copy_buffer(self.command_buffer, src_buffer, dst_buffer, &[region])
        };
        Ok(())
    }

    pub fn copy_buffer_raw(
        &mut self,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        self.access_barrier(&[src], &[dst]);
        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size);
        unsafe {
            self.device
                .cmd_copy_buffer(self.command_buffer, src, dst, &[region])
        };
    }

    pub fn fill_buffer<T>(
        &mut self,
        dst: &BufferView<T>,
        data: u32,
    ) -> Result<(), VulkanKernelError> {
        if !dst.offset().is_multiple_of(4) || !dst.size().is_multiple_of(4) {
            return Err(VulkanKernelError::Runtime(
                "fill_buffer offset/size must be 4-byte aligned".into(),
            ));
        }
        self.access_barrier(&[], &[dst.buffer().buffer()]);
        self.retained.push(dst.buffer().clone());
        unsafe {
            self.device.cmd_fill_buffer(
                self.command_buffer,
                dst.buffer().buffer(),
                dst.offset(),
                dst.size(),
                data,
            )
        };
        Ok(())
    }

    pub fn update_buffer<T, U>(
        &mut self,
        dst: &BufferView<T>,
        data: &[U],
    ) -> Result<(), VulkanKernelError> {
        let len = std::mem::size_of_val(data);
        if !dst.offset().is_multiple_of(4) || !len.is_multiple_of(4) || len > 65536 {
            return Err(VulkanKernelError::Runtime(
                "update_buffer offset/size must be 4-byte aligned and <= 65536 bytes".into(),
            ));
        }
        if len as u64 != dst.size() {
            return Err(VulkanKernelError::Runtime(
                "update_buffer data length does not match view".into(),
            ));
        }
        self.access_barrier(&[], &[dst.buffer().buffer()]);
        self.retained.push(dst.buffer().clone());
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, len) };
        unsafe {
            self.device.cmd_update_buffer(
                self.command_buffer,
                dst.buffer().buffer(),
                dst.offset(),
                bytes,
            )
        };
        Ok(())
    }

    /// Full compute/transfer memory barrier, used for explicit barriers and
    /// by `access_barrier` when a hazard is detected.
    pub fn barrier_all(&mut self) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
    }

    /// Makes transfer writes visible to the host. The caller must still wait
    /// on the batch fence before reading the mapped memory.
    pub fn host_barrier(&mut self) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
    }

    pub fn finish(self) -> Result<vk::CommandBuffer, VulkanKernelError> {
        vk_ok(unsafe { self.device.end_command_buffer(self.command_buffer) })?;
        Ok(self.command_buffer)
    }
}
