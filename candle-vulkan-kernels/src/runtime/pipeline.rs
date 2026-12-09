use std::ffi::CString;
use std::path::PathBuf;
use std::sync::Arc;

use ash::vk;

use crate::err::VulkanKernelError;

use super::descriptor::DescriptorSetLayout;

/// A compute pipeline and its associated layouts.
pub struct ComputePipeline {
    device: ash::Device,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: Arc<DescriptorSetLayout>,
}

impl ComputePipeline {
    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Persistent `VkPipelineCache` stored under the same cache key as the
/// previous backend.
pub struct PipelineCache {
    device: ash::Device,
    cache: vk::PipelineCache,
    path: PathBuf,
}

impl PipelineCache {
    pub fn new(
        device: &ash::Device,
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
    ) -> Result<Self, VulkanKernelError> {
        let path = pipeline_cache_path(vendor_id, device_id, driver_version);
        let data = std::fs::read(&path).ok();
        let mut info = vk::PipelineCacheCreateInfo::default();
        if let Some(data) = data.as_deref() {
            info = info.initial_data(data);
        }
        let cache = unsafe { device.create_pipeline_cache(&info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("pipeline cache: {e:?}")))?;
        Ok(Self {
            device: device.clone(),
            cache,
            path,
        })
    }

    pub fn handle(&self) -> vk::PipelineCache {
        self.cache
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        if let Ok(data) = unsafe { self.device.get_pipeline_cache_data(self.cache) } {
            if !data.is_empty() {
                if let Some(parent) = self.path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&self.path, data);
            }
        }
        unsafe { self.device.destroy_pipeline_cache(self.cache, None) };
    }
}

fn pipeline_cache_path(vendor_id: u32, device_id: u32, driver_version: u32) -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("candle-vulkan-pipelines").join(format!(
        "vend{vendor_id:08x}-dev{device_id:08x}-drv{driver_version:08x}.bin"
    ))
}

pub fn create_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    words: &[u32],
    entry_name: &str,
    descriptor_bindings: &[u32],
    push_constant_size: u32,
) -> Result<ComputePipeline, VulkanKernelError> {
    let shader_info = vk::ShaderModuleCreateInfo::default().code(words);
    let shader = unsafe { device.create_shader_module(&shader_info, None) }
        .map_err(|e| VulkanKernelError::Runtime(format!("shader module: {e:?}")))?;
    let entry_name = CString::new(entry_name)
        .map_err(|e| VulkanKernelError::Runtime(format!("entry point: {e}")))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(&entry_name);
    let set_layout = Arc::new(DescriptorSetLayout::new(device, descriptor_bindings)?);
    let set_layouts = [set_layout.handle()];
    let push_ranges = if push_constant_size > 0 {
        vec![vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_size)]
    } else {
        Vec::new()
    };
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .map_err(|e| VulkanKernelError::Runtime(format!("pipeline layout: {e:?}")))?;
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline = match unsafe { device.create_compute_pipelines(cache, &[info], None) } {
        Ok(mut pipelines) => pipelines.remove(0),
        Err((_, e)) => {
            unsafe { device.destroy_pipeline_layout(layout, None) };
            return Err(VulkanKernelError::Runtime(format!(
                "compute pipeline: {e:?}"
            )));
        }
    };
    unsafe { device.destroy_shader_module(shader, None) };
    Ok(ComputePipeline {
        device: device.clone(),
        pipeline,
        layout,
        set_layout,
    })
}
