//! `ash`/`gpu-allocator` compute-pipeline cache for the Vulkan backend.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use ash::vk;
use parking_lot::RwLock;

use crate::err::VulkanKernelError;
use crate::kernel::{descriptor_bindings, trace_count, KernelName};
use crate::runtime::fx::FxBuildHasher;
use crate::runtime::{
    buffer_usage, BufferView, CommandRecorder, ComputePipeline, DescriptorBinding,
    DescriptorPoolRing, DescriptorSetLayout, GpuAllocator, GpuBuffer, PipelineCache, VulkanContext,
};
use crate::source::Source;

pub type Pipelines = HashMap<(Source, KernelName), Arc<ComputePipeline>, FxBuildHasher>;

/// Lazy compute-pipeline cache backed by `ash` and `gpu-allocator`.
pub struct AshKernels {
    context: Arc<VulkanContext>,
    allocator: Arc<GpuAllocator>,
    descriptor_pool: Arc<DescriptorPoolRing>,
    pipeline_cache: Arc<PipelineCache>,
    pipelines: RwLock<Pipelines>,
    trace: bool,
    native_bf16: bool,
    native_fp8: bool,
    coopmat_zeros: OnceLock<BufferView<u8>>,
}

impl AshKernels {
    pub fn new(
        context: Arc<VulkanContext>,
        allocator: Arc<GpuAllocator>,
        descriptor_pool: Arc<DescriptorPoolRing>,
    ) -> Result<Self, VulkanKernelError> {
        let props = context.properties;
        let pipeline_cache = Arc::new(PipelineCache::new(
            &context.device,
            props.vendor_id,
            props.device_id,
            props.driver_version,
        )?);
        Ok(Self {
            native_bf16: context.capabilities.bf16,
            native_fp8: context.capabilities.f8e4m3,
            context,
            allocator,
            descriptor_pool,
            pipeline_cache,
            pipelines: RwLock::new(HashMap::with_hasher(FxBuildHasher)),
            trace: std::env::var("CANDLE_VULKAN_TRACE").is_ok(),
            coopmat_zeros: OnceLock::new(),
        })
    }

    pub fn context(&self) -> &Arc<VulkanContext> {
        &self.context
    }

    pub fn allocator(&self) -> &Arc<GpuAllocator> {
        &self.allocator
    }

    pub fn descriptor_pool(&self) -> &Arc<DescriptorPoolRing> {
        &self.descriptor_pool
    }

    pub fn pipeline_cache(&self) -> &Arc<PipelineCache> {
        &self.pipeline_cache
    }

    pub fn native_bf16(&self) -> bool {
        self.native_bf16
    }

    pub fn native_fp8(&self) -> bool {
        self.native_fp8
    }

    fn coopmat_zeros(&self) -> &BufferView<u8> {
        self.coopmat_zeros.get_or_init(|| {
            let buffer = GpuBuffer::new(
                self.allocator.clone(),
                8,
                buffer_usage(),
                gpu_allocator::MemoryLocation::CpuToGpu,
                "coopmat-zeros",
            )
            .expect("coopmat zero buffer");
            let view = BufferView::new(Arc::new(buffer), 0, 8);
            view.buffer()
                .write_mapped(0, &[0u8; 8])
                .expect("coopmat zero buffer write");
            view
        })
    }

    pub fn descriptor_set(
        &self,
        slot: usize,
        layout: &DescriptorSetLayout,
        buffers: &[DescriptorBinding<'_>],
    ) -> Result<vk::DescriptorSet, VulkanKernelError> {
        self.descriptor_pool
            .allocate(slot, layout.handle(), buffers)
    }

    pub fn load_entry(
        &self,
        source: Source,
        name: KernelName,
    ) -> Result<Arc<ComputePipeline>, VulkanKernelError> {
        if self.trace {
            trace_count(source, name);
        }
        if let Some(entry) = self.pipelines.read().get(&(source, name)) {
            return Ok(entry.clone());
        }
        let mut guard = self.pipelines.write();
        if let Some(entry) = guard.get(&(source, name)) {
            return Ok(entry.clone());
        }
        let words = source
            .native_spv_words(self.native_bf16, self.native_fp8)
            .unwrap_or_else(|| source.spv_words());
        let bindings: Vec<u32> = (0..descriptor_bindings(name)).collect();
        let entry = Arc::new(super::runtime::pipeline::create_compute_pipeline(
            &self.context.device,
            self.pipeline_cache.handle(),
            &words,
            name.as_ref(),
            &bindings,
            source.push_constant_size(name),
        )?);
        guard.insert((source, name), entry.clone());
        Ok(entry)
    }

    /// Workaround for the RADV cooperative-matrix readback ordering bug.
    pub fn prime_coopmat_output<T>(
        &self,
        cbb: &mut CommandRecorder<'_>,
        output: &BufferView<T>,
    ) -> Result<(), VulkanKernelError> {
        if output.size() >= 8
            && output
                .buffer()
                .usage()
                .contains(vk::BufferUsageFlags::TRANSFER_DST)
        {
            let zeros = self.coopmat_zeros();
            let out_bytes = output.as_u8().slice(0..8);
            cbb.copy_buffer(zeros, &out_bytes)?;
        }
        Ok(())
    }
}
