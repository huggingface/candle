use std::collections::HashMap;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::Arc;

use ash::vk;

use crate::err::VulkanKernelError;

use super::descriptor::DescriptorSetLayout;
use super::descriptor_buffer::DescriptorBufferDevice;

/// Descriptor bindings the shader may read / write, as bitmasks indexed by
/// binding number. Inline in `ComputePipeline` so binding a pipeline never
/// consults a global registry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineAccess {
    /// Bindings the shader may read.
    pub read: u64,
    /// Bindings the shader may write.
    pub write: u64,
}

/// A compute pipeline and its associated layouts.
pub struct ComputePipeline {
    device: ash::Device,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: Arc<DescriptorSetLayout>,
    /// Descriptor bindings the shader may read / write (from SPIR-V
    /// `NonReadable` / `NonWritable` decorations).
    pub(crate) access: PipelineAccess,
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
    descriptor_buffer: Option<&DescriptorBufferDevice>,
) -> Result<ComputePipeline, VulkanKernelError> {
    let access = reflect_access(words, descriptor_bindings.len() as u32);
    let shader_info = vk::ShaderModuleCreateInfo::default().code(words);
    let shader = unsafe { device.create_shader_module(&shader_info, None) }
        .map_err(|e| VulkanKernelError::Runtime(format!("shader module: {e:?}")))?;
    let entry_name = CString::new(entry_name)
        .map_err(|e| VulkanKernelError::Runtime(format!("entry point: {e}")))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(&entry_name);
    let set_layout = Arc::new(DescriptorSetLayout::new(
        device,
        descriptor_bindings,
        descriptor_buffer,
    )?);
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
    let mut info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    if descriptor_buffer.is_some() {
        info = info.flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT);
    }
    let pipeline = match unsafe { device.create_compute_pipelines(cache, &[info], None) } {
        Ok(mut pipelines) => pipelines.remove(0),
        Err((_, e)) => {
            unsafe {
                device.destroy_shader_module(shader, None);
                device.destroy_pipeline_layout(layout, None);
            }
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
        access,
    })
}

/// Reads `NonReadable` / `NonWritable` decorations from SPIR-V so the command
/// recorder can insert barriers only for actual read-after-write, write-after-
/// read and write-after-write hazards. Bindings that cannot be classified are
/// conservatively treated as read-write.
fn reflect_access(words: &[u32], binding_count: u32) -> PipelineAccess {
    #[derive(Default, Clone, Copy)]
    struct Decoration {
        set: Option<u32>,
        binding: Option<u32>,
        non_readable: bool,
        non_writable: bool,
    }

    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const DECORATION_NON_WRITABLE: u32 = 24;
    const DECORATION_NON_READABLE: u32 = 25;
    const DECORATION_BINDING: u32 = 33;
    const DECORATION_DESCRIPTOR_SET: u32 = 34;

    let mut decorations: HashMap<u32, Decoration> = HashMap::new();
    let mut offset = 5usize;
    while offset < words.len() {
        let instruction = words[offset];
        let word_count = (instruction >> 16) as usize;
        let opcode = (instruction & 0xffff) as u16;
        if word_count == 0 || offset + word_count > words.len() {
            break;
        }
        let operands = &words[offset + 1..offset + word_count];
        match opcode {
            OP_DECORATE if operands.len() >= 2 => {
                let entry = decorations.entry(operands[0]).or_default();
                match operands[1] {
                    DECORATION_NON_WRITABLE => entry.non_writable = true,
                    DECORATION_NON_READABLE => entry.non_readable = true,
                    DECORATION_BINDING if operands.len() >= 3 => {
                        entry.binding = Some(operands[2]);
                    }
                    DECORATION_DESCRIPTOR_SET if operands.len() >= 3 => {
                        entry.set = Some(operands[2]);
                    }
                    _ => {}
                }
            }
            OP_VARIABLE if operands.len() >= 2 => {
                decorations.entry(operands[1]).or_default();
            }
            _ => {}
        }
        offset += word_count;
    }

    let mut read = 0u64;
    let mut write = 0u64;
    for binding in 0..binding_count {
        let Some(bit) = 1u64.checked_shl(binding) else {
            continue;
        };
        let mut found = false;
        let mut readable = false;
        let mut writable = false;
        for decoration in decorations.values() {
            if decoration.set == Some(0) && decoration.binding == Some(binding) {
                found = true;
                readable |= !decoration.non_readable;
                writable |= !decoration.non_writable;
            }
        }
        if !found {
            readable = true;
            writable = true;
        }
        if readable {
            read |= bit;
        }
        if writable {
            write |= bit;
        }
    }
    PipelineAccess { read, write }
}
