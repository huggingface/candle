use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, Mutex};

use ash::vk;
use ash::vk::TaggedStructure;

use crate::err::VulkanKernelError;

use super::descriptor_buffer::DescriptorBufferDevice;

/// Options for creating a [`VulkanContext`].
#[derive(Clone, Debug, Default)]
pub struct VulkanContextOptions {
    pub gpu_id: usize,
    /// Enable `VK_LAYER_KHRONOS_validation` and a debug messenger.
    pub validation: bool,
    /// Override descriptor-buffer usage. `None` follows
    /// `CANDLE_VULKAN_DESCRIPTOR_BUFFER` (default enabled when supported);
    /// `Some(false)` forces the classic descriptor-pool path.
    pub descriptor_buffer: Option<bool>,
    /// Override timeline-semaphore usage. `None` follows
    /// `CANDLE_VULKAN_TIMELINE_SEMAPHORE` (default enabled when supported);
    /// `Some(false)` leaves the feature disabled so graphs can fall back to
    /// per-slot fences.
    pub timeline_semaphore: Option<bool>,
}

/// Device capabilities used by kernel selection.
#[derive(Clone, Copy, Debug, Default)]
pub struct VulkanCapabilities {
    pub f8e4m3: bool,
    pub bf16: bool,
    pub shader_f64: bool,
    pub f8e4m3_ext: bool,
    pub f8e4m3_feature: bool,
    pub bf16_ext: bool,
    pub bf16_feature: bool,
    pub coopmat: bool,
    pub coopmat_bf16: bool,
    pub coopmat_fp8: bool,
    pub coopmat_conversions: bool,
    pub coopmat_tensor_addressing: bool,
    pub coopmat_block_loads: bool,
    pub coopmat_reductions: bool,
    pub coopmat_per_element: bool,
    pub coopmat_workgroup_scope: bool,
    pub dp4a: bool,
    pub atomic_f32: bool,
    pub atomic_f64: bool,
    pub atomic_f16: bool,
    pub subgroup_size: u32,
    pub vulkan_memory_model: bool,
    pub descriptor_buffer: bool,
    pub descriptor_buffer_offset_alignment: u64,
    pub descriptor_buffer_storage_size: u64,
    pub timeline_semaphore: bool,
}

/// The process-wide Vulkan instance. The NVIDIA proprietary driver fails
/// `vkEnumeratePhysicalDevices` with ERROR_INITIALIZATION_FAILED after
/// roughly a dozen VkInstance create/destroy cycles in one process, so the
/// instance is created once per validation mode and shared by all contexts.
struct SharedInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    debug_messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    // `vkCreateDevice` and the physical-device queries are externally
    // synchronized on the instance/physical device, so serialize them.
    creation_lock: Mutex<()>,
}

impl SharedInstance {
    fn new(validation: bool) -> Result<Self, VulkanKernelError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VulkanKernelError::Runtime(format!("load Vulkan: {e}")))?;

        let app_name = CString::new("candle").unwrap();
        let engine_name = CString::new("candle").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&engine_name)
            .api_version(vk::API_VERSION_1_3);

        let mut layer_names: Vec<CString> = Vec::new();
        if validation {
            let available = unsafe { entry.enumerate_instance_layer_properties() }
                .map_err(|e| VulkanKernelError::Runtime(format!("layers: {e:?}")))?;
            let validation_name = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
            let found = available.iter().any(|layer| {
                let name = unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) };
                name == validation_name.as_c_str()
            });
            if !found {
                return Err(VulkanKernelError::Runtime(
                    "VK_LAYER_KHRONOS_validation is not available".to_string(),
                ));
            }
            layer_names.push(validation_name);
        }
        let layer_ptrs: Vec<*const i8> = layer_names.iter().map(|n| n.as_ptr()).collect();

        let mut instance_extensions: Vec<*const i8> = Vec::new();
        if validation {
            instance_extensions.push(vk::EXT_DEBUG_UTILS_NAME.as_ptr());
        }
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&instance_extensions);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("create instance: {e:?}")))?;

        let debug_messenger = if validation {
            let debug_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            let debug_utils = ash::ext::debug_utils::Instance::load(&entry, &instance);
            let messenger = unsafe { debug_utils.create_debug_utils_messenger(&debug_info, None) }
                .map_err(|e| VulkanKernelError::Runtime(format!("debug messenger: {e:?}")))?;
            Some((debug_utils, messenger))
        } else {
            None
        };

        Ok(Self {
            entry,
            instance,
            debug_messenger,
            creation_lock: Mutex::new(()),
        })
    }
}

impl Drop for SharedInstance {
    fn drop(&mut self) {
        unsafe {
            if let Some((debug_utils, messenger)) = self.debug_messenger.take() {
                debug_utils.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

type InstanceCache = std::collections::HashMap<bool, Arc<SharedInstance>>;
static INSTANCE_CACHE: LazyLock<Mutex<InstanceCache>> =
    LazyLock::new(|| Mutex::new(InstanceCache::default()));

fn shared_instance(validation: bool) -> Result<Arc<SharedInstance>, VulkanKernelError> {
    let mut cache = INSTANCE_CACHE
        .lock()
        .map_err(|e| VulkanKernelError::Runtime(format!("instance cache: {e}")))?;
    if let Some(instance) = cache.get(&validation) {
        return Ok(instance.clone());
    }
    let instance = Arc::new(SharedInstance::new(validation)?);
    cache.insert(validation, instance.clone());
    Ok(instance)
}

/// The `ash` instance, physical device, logical device, and compute queue.
pub struct VulkanContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: Mutex<vk::Queue>,
    pub queue_family_index: u32,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    pub properties: vk::PhysicalDeviceProperties,
    pub capabilities: VulkanCapabilities,
    pub extension_names: Vec<String>,
    descriptor_buffer_device: Option<DescriptorBufferDevice>,
    _instance: Arc<SharedInstance>,
}

impl VulkanContext {
    pub fn new(options: VulkanContextOptions) -> Result<Arc<Self>, VulkanKernelError> {
        let validation = options.validation
            || std::env::var("CANDLE_VULKAN_VALIDATION").is_ok()
            || std::env::var("VK_LAYER_PRINTF_ENABLE").is_ok();
        let instance = shared_instance(validation)?;
        Self::create(options, instance, validation)
    }

    #[allow(clippy::field_reassign_with_default)]
    fn create(
        options: VulkanContextOptions,
        instance: Arc<SharedInstance>,
        validation: bool,
    ) -> Result<Arc<Self>, VulkanKernelError> {
        let _creation_guard = instance
            .creation_lock
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(format!("creation lock: {e}")))?;
        let physical_devices = unsafe { instance.instance.enumerate_physical_devices() }
            .map_err(|e| VulkanKernelError::Runtime(format!("physical devices: {e:?}")))?;
        let physical_device = *physical_devices.get(options.gpu_id).ok_or_else(|| {
            VulkanKernelError::Runtime(format!("no physical device {}", options.gpu_id))
        })?;

        let queue_family_index = unsafe {
            instance
                .instance
                .get_physical_device_queue_family_properties(physical_device)
        }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .ok_or_else(|| VulkanKernelError::Runtime("no compute queue family".to_string()))?
            as u32;

        let extension_props = unsafe {
            instance
                .instance
                .enumerate_device_extension_properties(physical_device)
        }
        .map_err(|e| VulkanKernelError::Runtime(format!("device extensions: {e:?}")))?;
        let extension_names: Vec<String> = extension_props
            .iter()
            .map(|ext| {
                unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let has_ext = |name: &CStr| {
            extension_props.iter().any(|ext| {
                let ext_name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                ext_name == name
            })
        };

        let mut supported = FeatureChain::default();
        let core = {
            let mut features2 = supported.as_features2();
            unsafe {
                instance
                    .instance
                    .get_physical_device_features2(physical_device, &mut features2)
            };
            features2.features
        };
        supported.features = core;
        let storage8 = supported.storage8;
        let storage16 = supported.storage16;
        let float16_int8 = supported.float16_int8;
        let float8 = supported.float8;
        let bfloat16 = supported.bfloat16;
        let coopmat = supported.coopmat;
        let int_dot = supported.int_dot;
        let atomic_float = supported.atomic_float;
        let atomic_float2 = supported.atomic_float2;
        let bda_supported = supported.buffer_device_address.buffer_device_address != 0;
        let descriptor_buffer_ext = has_ext(vk::EXT_DESCRIPTOR_BUFFER_NAME);
        let descriptor_buffer_feature = supported.descriptor_buffer.descriptor_buffer != 0;
        let timeline_ext = has_ext(vk::KHR_TIMELINE_SEMAPHORE_NAME);
        let timeline_supported = supported.timeline_semaphore.timeline_semaphore != 0;

        let fp8_ext = has_ext(vk::EXT_SHADER_FLOAT8_NAME);
        let fp8 = fp8_ext && float8.shader_float8 != 0;
        let bf16_ext = has_ext(vk::KHR_SHADER_BFLOAT16_NAME);
        let bf16 = bf16_ext && bfloat16.shader_b_float16_type != 0;
        let cm_ext = has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME);
        let cm = cm_ext && coopmat.cooperative_matrix != 0;
        let cm_robust = cm && coopmat.cooperative_matrix_robust_buffer_access != 0;
        let cm_bf16 = cm && bf16 && bfloat16.shader_b_float16_cooperative_matrix != 0;
        let cm_f8 = cm && fp8 && float8.shader_float8_cooperative_matrix != 0;
        let cm2_ext = has_ext(vk::NV_COOPERATIVE_MATRIX2_NAME);
        let cm2 = cm && cm2_ext;
        let cm2_workgroup = cm2 && supported.coopmat2.cooperative_matrix_workgroup_scope != 0;
        let cm2_reductions = cm2 && supported.coopmat2.cooperative_matrix_reductions != 0;
        let cm2_conversions = cm2 && supported.coopmat2.cooperative_matrix_conversions != 0;
        let cm2_per_element =
            cm2 && supported.coopmat2.cooperative_matrix_per_element_operations != 0;
        let cm2_tensor_addressing =
            cm2 && supported.coopmat2.cooperative_matrix_tensor_addressing != 0;
        let cm2_block_loads = cm2 && supported.coopmat2.cooperative_matrix_block_loads != 0;
        let dp4a_ext = has_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME);
        let dp4a = dp4a_ext && int_dot.shader_integer_dot_product != 0;
        let atomic_f32 = atomic_float.shader_buffer_float32_atomic_add != 0;
        let atomic_f64 = atomic_float.shader_buffer_float64_atomic_add != 0;
        let atomic_f16 = atomic_float2.shader_buffer_float16_atomic_add != 0;
        let atomic_ext = has_ext(vk::EXT_SHADER_ATOMIC_FLOAT_NAME);
        let atomic2_ext = has_ext(vk::EXT_SHADER_ATOMIC_FLOAT2_NAME);
        let vmm = supported.vulkan_memory_model.vulkan_memory_model != 0;
        let vmm_ds = vmm
            && supported
                .vulkan_memory_model
                .vulkan_memory_model_device_scope
                != 0;

        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut descriptor_buffer_props =
            vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push(&mut subgroup_props);
        if descriptor_buffer_ext {
            props2 = props2.push(&mut descriptor_buffer_props);
        }
        unsafe {
            instance
                .instance
                .get_physical_device_properties2(physical_device, &mut props2)
        };
        let subgroup_size = subgroup_props.subgroup_size;
        let db_alignment = descriptor_buffer_props
            .descriptor_buffer_offset_alignment
            .max(1);
        let db_storage_size = descriptor_buffer_props.storage_buffer_descriptor_size as u64;
        let db_available = descriptor_buffer_ext
            && descriptor_buffer_feature
            && bda_supported
            && db_storage_size > 0;
        let db_requested = match options.descriptor_buffer {
            Some(enabled) => enabled,
            None => match std::env::var("CANDLE_VULKAN_DESCRIPTOR_BUFFER") {
                Ok(value) => !matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                ),
                Err(_) => true,
            },
        };
        let descriptor_buffer = db_requested && db_available;
        let timeline_requested = match options.timeline_semaphore {
            Some(enabled) => enabled,
            None => match std::env::var("CANDLE_VULKAN_TIMELINE_SEMAPHORE") {
                Ok(value) => !matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                ),
                Err(_) => true,
            },
        };
        let timeline_semaphore = timeline_requested && timeline_supported;
        if timeline_requested && !timeline_supported {
            tracing::debug!(
                "timeline semaphore requested but unavailable (ext={timeline_ext} feature=0)"
            );
        }
        if db_requested && !db_available {
            tracing::debug!(
                "descriptor buffer requested but unavailable (ext={descriptor_buffer_ext} feature={descriptor_buffer_feature} buffer_device_address={bda_supported} storage_size={db_storage_size})"
            );
        }

        let mut enabled_extensions: Vec<CString> = Vec::new();
        let mut push_ext = |name: &CStr, enabled: bool| {
            if enabled {
                enabled_extensions.push(name.to_owned());
            }
        };
        push_ext(
            vk::KHR_16BIT_STORAGE_NAME,
            storage16.storage_buffer16_bit_access != 0,
        );
        push_ext(
            vk::KHR_SHADER_FLOAT16_INT8_NAME,
            float16_int8.shader_float16 != 0 || float16_int8.shader_int8 != 0,
        );
        push_ext(vk::KHR_SHADER_NON_SEMANTIC_INFO_NAME, validation);
        push_ext(
            vk::EXT_SHADER_ATOMIC_FLOAT_NAME,
            atomic_ext && (atomic_f32 || atomic_f64),
        );
        push_ext(vk::EXT_SHADER_ATOMIC_FLOAT2_NAME, atomic2_ext && atomic_f16);
        push_ext(vk::EXT_SHADER_FLOAT8_NAME, fp8_ext);
        push_ext(vk::KHR_SHADER_BFLOAT16_NAME, bf16_ext);
        push_ext(vk::KHR_COOPERATIVE_MATRIX_NAME, cm_ext);
        push_ext(vk::NV_COOPERATIVE_MATRIX2_NAME, cm2);
        push_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME, dp4a_ext);
        push_ext(vk::EXT_DESCRIPTOR_BUFFER_NAME, descriptor_buffer);
        push_ext(
            vk::KHR_TIMELINE_SEMAPHORE_NAME,
            timeline_semaphore && timeline_ext,
        );
        let extension_ptrs: Vec<*const i8> = enabled_extensions
            .iter()
            .map(|name| name.as_ptr())
            .collect();

        let mut enabled = FeatureChain::default();
        enabled.features = vk::PhysicalDeviceFeatures::default()
            .shader_int16(core.shader_int16 != 0)
            .shader_int64(core.shader_int64 != 0)
            .shader_float64(core.shader_float64 != 0);
        enabled.storage8.storage_buffer8_bit_access = storage8.storage_buffer8_bit_access;
        enabled.storage8.uniform_and_storage_buffer8_bit_access =
            storage8.uniform_and_storage_buffer8_bit_access;
        enabled.storage16.storage_buffer16_bit_access = storage16.storage_buffer16_bit_access;
        enabled.storage16.uniform_and_storage_buffer16_bit_access =
            storage16.uniform_and_storage_buffer16_bit_access;
        enabled.float16_int8.shader_float16 = float16_int8.shader_float16;
        enabled.float16_int8.shader_int8 = float16_int8.shader_int8;
        enabled.float8.shader_float8 = fp8 as u32;
        enabled.float8.shader_float8_cooperative_matrix = cm_f8 as u32;
        enabled.bfloat16.shader_b_float16_type = bf16 as u32;
        enabled.bfloat16.shader_b_float16_cooperative_matrix = cm_bf16 as u32;
        enabled.coopmat.cooperative_matrix = cm as u32;
        enabled.coopmat.cooperative_matrix_robust_buffer_access = cm_robust as u32;
        enabled.coopmat2.cooperative_matrix_workgroup_scope = cm2_workgroup as u32;
        enabled.coopmat2.cooperative_matrix_flexible_dimensions =
            (cm2 && supported.coopmat2.cooperative_matrix_flexible_dimensions != 0) as u32;
        enabled.coopmat2.cooperative_matrix_reductions = cm2_reductions as u32;
        enabled.coopmat2.cooperative_matrix_conversions = cm2_conversions as u32;
        enabled.coopmat2.cooperative_matrix_per_element_operations = cm2_per_element as u32;
        enabled.coopmat2.cooperative_matrix_tensor_addressing = cm2_tensor_addressing as u32;
        enabled.coopmat2.cooperative_matrix_block_loads = cm2_block_loads as u32;
        enabled.int_dot.shader_integer_dot_product = dp4a as u32;
        enabled.atomic_float.shader_buffer_float32_atomic_add = atomic_f32 as u32;
        enabled.atomic_float.shader_buffer_float64_atomic_add = atomic_f64 as u32;
        enabled.atomic_float2.shader_buffer_float16_atomic_add = atomic_f16 as u32;
        enabled.vulkan_memory_model.vulkan_memory_model = vmm as u32;
        enabled.vulkan_memory_model.vulkan_memory_model_device_scope = vmm_ds as u32;
        enabled.buffer_device_address.buffer_device_address = descriptor_buffer as u32;
        enabled.descriptor_buffer.descriptor_buffer = descriptor_buffer as u32;
        enabled.timeline_semaphore.timeline_semaphore = timeline_semaphore as u32;

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);
        let features2 = enabled.as_features2();
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&extension_ptrs);
        device_info.p_next = (&features2 as *const vk::PhysicalDeviceFeatures2<'_>).cast();
        let device = unsafe {
            instance
                .instance
                .create_device(physical_device, &device_info, None)
        }
        .map_err(|e| VulkanKernelError::Runtime(format!("create device: {e:?}")))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let memory_properties = unsafe {
            instance
                .instance
                .get_physical_device_memory_properties(physical_device)
        };
        let properties = unsafe {
            instance
                .instance
                .get_physical_device_properties(physical_device)
        };
        let limits = properties.limits;
        let descriptor_buffer_device = if descriptor_buffer {
            Some(DescriptorBufferDevice::new(
                &instance.instance,
                &device,
                db_alignment,
                db_storage_size,
            ))
        } else {
            None
        };

        let capabilities = VulkanCapabilities {
            f8e4m3: fp8,
            bf16,
            shader_f64: core.shader_float64 != 0,
            f8e4m3_ext: fp8_ext,
            f8e4m3_feature: float8.shader_float8 != 0,
            bf16_ext,
            bf16_feature: bfloat16.shader_b_float16_type != 0,
            coopmat: cm,
            coopmat_bf16: cm_bf16,
            coopmat_fp8: cm_f8,
            coopmat_conversions: cm2_conversions,
            coopmat_tensor_addressing: cm2_tensor_addressing,
            coopmat_block_loads: cm2_block_loads,
            coopmat_reductions: cm2_reductions,
            coopmat_per_element: cm2_per_element,
            coopmat_workgroup_scope: cm2_workgroup,
            dp4a,
            atomic_f32,
            atomic_f64,
            atomic_f16,
            subgroup_size,
            vulkan_memory_model: vmm,
            descriptor_buffer,
            descriptor_buffer_offset_alignment: if descriptor_buffer { db_alignment } else { 0 },
            descriptor_buffer_storage_size: if descriptor_buffer {
                db_storage_size
            } else {
                0
            },
            timeline_semaphore,
        };
        tracing::debug!(
            "Initializing vulkan device '{}' (f8e4m3_native={fp8} bf16_native={bf16} descriptor_buffer={descriptor_buffer} timeline_semaphore={timeline_semaphore})",
            options.gpu_id
        );
        drop(_creation_guard);

        Ok(Arc::new(Self {
            entry: instance.entry.clone(),
            instance: instance.instance.clone(),
            physical_device,
            device,
            queue: Mutex::new(queue),
            queue_family_index,
            memory_properties,
            limits,
            properties,
            capabilities,
            extension_names,
            descriptor_buffer_device,
            _instance: instance,
        }))
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    pub fn queue(&self) -> &Mutex<vk::Queue> {
        &self.queue
    }

    pub fn queue_family_index(&self) -> u32 {
        self.queue_family_index
    }

    pub fn descriptor_buffer_device(&self) -> Option<&DescriptorBufferDevice> {
        self.descriptor_buffer_device.as_ref()
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
        }
    }
}

#[derive(Default)]
struct FeatureChain {
    features: vk::PhysicalDeviceFeatures,
    storage8: vk::PhysicalDevice8BitStorageFeatures<'static>,
    storage16: vk::PhysicalDevice16BitStorageFeatures<'static>,
    float16_int8: vk::PhysicalDeviceShaderFloat16Int8Features<'static>,
    float8: vk::PhysicalDeviceShaderFloat8FeaturesEXT<'static>,
    bfloat16: vk::PhysicalDeviceShaderBfloat16FeaturesKHR<'static>,
    coopmat: vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>,
    coopmat2: vk::PhysicalDeviceCooperativeMatrix2FeaturesNV<'static>,
    int_dot: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    atomic_float: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static>,
    atomic_float2: vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT<'static>,
    buffer_device_address: vk::PhysicalDeviceBufferDeviceAddressFeatures<'static>,
    vulkan_memory_model: vk::PhysicalDeviceVulkanMemoryModelFeatures<'static>,
    descriptor_buffer: vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static>,
    timeline_semaphore: vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>,
}

impl FeatureChain {
    fn as_features2(&mut self) -> vk::PhysicalDeviceFeatures2<'_> {
        let features2 = vk::PhysicalDeviceFeatures2 {
            features: self.features,
            ..Default::default()
        };
        features2
            .push(&mut self.storage8)
            .push(&mut self.storage16)
            .push(&mut self.float16_int8)
            .push(&mut self.float8)
            .push(&mut self.bfloat16)
            .push(&mut self.coopmat)
            .push(&mut self.coopmat2)
            .push(&mut self.int_dot)
            .push(&mut self.atomic_float)
            .push(&mut self.atomic_float2)
            .push(&mut self.buffer_device_address)
            .push(&mut self.vulkan_memory_model)
            .push(&mut self.descriptor_buffer)
            .push(&mut self.timeline_semaphore)
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if data.is_null() {
        return vk::FALSE;
    }
    let message = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        eprintln!("vulkan validation error: {message}");
    } else {
        eprintln!("vulkan validation: {message}");
    }
    vk::FALSE
}
