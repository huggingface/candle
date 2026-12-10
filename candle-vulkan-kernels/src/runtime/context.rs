use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::TaggedStructure;

use crate::err::VulkanKernelError;

/// Options for creating a [`VulkanContext`].
#[derive(Clone, Debug, Default)]
pub struct VulkanContextOptions {
    pub gpu_id: usize,
    /// Enable `VK_LAYER_KHRONOS_validation` and a debug messenger.
    pub validation: bool,
}

/// Device capabilities used by kernel selection.
#[derive(Clone, Copy, Debug, Default)]
pub struct VulkanCapabilities {
    pub f8e4m3: bool,
    pub bf16: bool,
    pub f8e4m3_ext: bool,
    pub f8e4m3_feature: bool,
    pub bf16_ext: bool,
    pub bf16_feature: bool,
    pub coopmat: bool,
    pub coopmat_bf16: bool,
    pub dp4a: bool,
    pub atomic_f32: bool,
    pub atomic_f64: bool,
    pub atomic_f16: bool,
    pub subgroup_size: u32,
    pub vulkan_memory_model: bool,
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
    debug_messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

impl VulkanContext {
    #[allow(clippy::field_reassign_with_default)]
    pub fn new(options: VulkanContextOptions) -> Result<Arc<Self>, VulkanKernelError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VulkanKernelError::Runtime(format!("load Vulkan: {e}")))?;
        let validation = options.validation
            || std::env::var("CANDLE_VULKAN_VALIDATION").is_ok()
            || std::env::var("VK_LAYER_PRINTF_ENABLE").is_ok();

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

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| VulkanKernelError::Runtime(format!("physical devices: {e:?}")))?;
        let physical_device = *physical_devices.get(options.gpu_id).ok_or_else(|| {
            VulkanKernelError::Runtime(format!("no physical device {}", options.gpu_id))
        })?;

        let queue_family_index =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or_else(|| VulkanKernelError::Runtime("no compute queue family".to_string()))?
                as u32;

        let extension_props =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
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
        {
            let mut features2 = supported.as_features2();
            unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
        }
        let core = supported.features;
        let storage8 = supported.storage8;
        let storage16 = supported.storage16;
        let float16_int8 = supported.float16_int8;
        let float8 = supported.float8;
        let bfloat16 = supported.bfloat16;
        let coopmat = supported.coopmat;
        let int_dot = supported.int_dot;
        let atomic_float = supported.atomic_float;
        let atomic_float2 = supported.atomic_float2;
        let vulkan12 = supported.vulkan12;

        let fp8_ext = has_ext(vk::EXT_SHADER_FLOAT8_NAME);
        let fp8 = fp8_ext && float8.shader_float8 != 0;
        let bf16_ext = has_ext(vk::KHR_SHADER_BFLOAT16_NAME);
        let bf16 = bf16_ext && bfloat16.shader_b_float16_type != 0;
        let cm_ext = has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME);
        let cm = cm_ext && coopmat.cooperative_matrix != 0;
        let cm_robust = cm && coopmat.cooperative_matrix_robust_buffer_access != 0;
        let cm_bf16 = cm && bf16 && bfloat16.shader_b_float16_cooperative_matrix != 0;
        let cm_f8 = cm && fp8 && float8.shader_float8_cooperative_matrix != 0;
        let dp4a_ext = has_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME);
        let dp4a = dp4a_ext && int_dot.shader_integer_dot_product != 0;
        let atomic_f32 = atomic_float.shader_buffer_float32_atomic_add != 0;
        let atomic_f64 = atomic_float.shader_buffer_float64_atomic_add != 0;
        let atomic_f16 = atomic_float2.shader_buffer_float16_atomic_add != 0;
        let atomic_ext = has_ext(vk::EXT_SHADER_ATOMIC_FLOAT_NAME);
        let atomic2_ext = has_ext(vk::EXT_SHADER_ATOMIC_FLOAT2_NAME);
        let vmm = vulkan12.vulkan_memory_model != 0;
        let vmm_ds = vmm && vulkan12.vulkan_memory_model_device_scope != 0;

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
        push_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME, dp4a_ext);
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
        enabled.int_dot.shader_integer_dot_product = dp4a as u32;
        enabled.atomic_float.shader_buffer_float32_atomic_add = atomic_f32 as u32;
        enabled.atomic_float.shader_buffer_float64_atomic_add = atomic_f64 as u32;
        enabled.atomic_float2.shader_buffer_float16_atomic_add = atomic_f16 as u32;
        enabled.vulkan12.vulkan_memory_model = vmm as u32;
        enabled.vulkan12.vulkan_memory_model_device_scope = vmm_ds as u32;

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);
        let features2 = enabled.as_features2();
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&extension_ptrs);
        device_info.p_next = (&features2 as *const vk::PhysicalDeviceFeatures2<'_>).cast();
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| VulkanKernelError::Runtime(format!("create device: {e:?}")))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let limits = properties.limits;
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push(&mut subgroup_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let subgroup_size = subgroup_props.subgroup_size;

        let capabilities = VulkanCapabilities {
            f8e4m3: fp8,
            bf16,
            f8e4m3_ext: fp8_ext,
            f8e4m3_feature: float8.shader_float8 != 0,
            bf16_ext,
            bf16_feature: bfloat16.shader_b_float16_type != 0,
            coopmat: cm,
            coopmat_bf16: cm_bf16,
            dp4a,
            atomic_f32,
            atomic_f64,
            atomic_f16,
            subgroup_size,
            vulkan_memory_model: vmm,
        };
        tracing::debug!(
            "Initializing vulkan device '{}' (f8e4m3_native={fp8} bf16_native={bf16})",
            options.gpu_id
        );

        Ok(Arc::new(Self {
            entry,
            instance,
            physical_device,
            device,
            queue: Mutex::new(queue),
            queue_family_index,
            memory_properties,
            limits,
            properties,
            capabilities,
            extension_names,
            debug_messenger,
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
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            if let Some((debug_utils, messenger)) = self.debug_messenger.take() {
                debug_utils.destroy_debug_utils_messenger(messenger, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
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
    int_dot: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    atomic_float: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static>,
    atomic_float2: vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT<'static>,
    vulkan12: vk::PhysicalDeviceVulkan12Features<'static>,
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
            .push(&mut self.int_dot)
            .push(&mut self.atomic_float)
            .push(&mut self.atomic_float2)
            .push(&mut self.vulkan12)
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
