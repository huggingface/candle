//! The Vulkan device: `ash` instance/device, allocator, and command submission.

use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ash::vk;
use candle_vulkan_kernels::runtime::fx::FxBuildHasher;
use candle_vulkan_kernels::{
    buffer_usage, AshKernels, BufferView, CommandPoolRing, DescriptorResources, FenceRing,
    GpuAllocator, GpuBuffer, VulkanContext, VulkanContextOptions,
};
#[cfg(feature = "vulkan-debug")]
use candle_vulkan_kernels::{DescriptorCacheStats, RecordStats};
use gpu_allocator::MemoryLocation;
use half::f16;

use super::{VulkanStorage, VulkanStorageBuffer};
use crate::backend::{BackendDevice, BackendStorage};
use crate::{DType, Error, Result};

/// A device that can be used to run computations with the Vulkan backend.
#[derive(Clone)]
pub struct VulkanDevice {
    inner: Arc<DeviceInner>,
}

struct BufferInstance {
    count: AtomicUsize,
}

type PendingPool = (Vec<(DType, Arc<GpuBuffer>)>, usize);

struct FreePool {
    map: std::collections::HashMap<
        DType,
        std::collections::BTreeMap<usize, Vec<Arc<GpuBuffer>>>,
        FxBuildHasher,
    >,
    total_bytes: usize,
}

impl FreePool {
    fn new() -> Self {
        Self {
            map: std::collections::HashMap::with_hasher(FxBuildHasher),
            total_bytes: 0,
        }
    }
}

struct FenceState {
    in_use: bool,
    generation: u64,
    submit_time: Instant,
}
struct InFlightGuard<'a> {
    counter: &'a AtomicUsize,
    armed: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.counter
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

struct DeviceInner {
    allocator: Arc<GpuAllocator>,
    kernels: Arc<AshKernels>,
    command_pool: Arc<CommandPoolRing>,
    descriptor_resources: Arc<DescriptorResources>,
    fences: Arc<FenceRing>,
    fence_state: Mutex<Vec<FenceState>>,
    fence_next: AtomicUsize,
    in_flight: AtomicUsize,
    seed: AtomicU64,
    pending: Mutex<Vec<Encode>>,
    keepalive_f32: Mutex<Vec<BufferView<f32>>>,
    keepalive_u32: Mutex<Vec<BufferView<u32>>>,
    pool_free: Mutex<FreePool>,
    pool_pending: Mutex<PendingPool>,
    buffer_instances: Mutex<std::collections::HashMap<usize, Arc<BufferInstance>, FxBuildHasher>>,
    readback: Mutex<Option<Arc<GpuBuffer>>>,
    readback_lock: Mutex<()>,
    id_ring: Mutex<Option<Arc<GpuBuffer>>>,
    id_ring_next: AtomicUsize,
    batch_ns_per_encode: AtomicU64,
    max_batch_ops: usize,
    #[cfg(feature = "vulkan-debug")]
    profile_batches_total: AtomicU64,
    #[cfg(feature = "vulkan-debug")]
    profile_batches_since_token: AtomicU64,
    atomic_f32: bool,
    atomic_f64: bool,
    atomic_f16: bool,
    supports_f8e4m3: bool,
    supports_bf16: bool,
    f8e4m3_ext: bool,
    f8e4m3_feature: bool,
    bf16_ext: bool,
    bf16_feature: bool,
    shader_f64: bool,
    supports_coopmat: bool,
    supports_dp4a: bool,
    coopmat_fp8: bool,
    coopmat_per_element: bool,
    coopmat_workgroup_scope: bool,
    coopmat_bf16: bool,
    coopmat_conversions: bool,
    coopmat_tensor_addressing: bool,
    coopmat_block_loads: bool,
    subgroup_size: u32,
    vulkan_memory_model: bool,
    coopmat_gemm_f16: std::sync::OnceLock<bool>,
    coopmat_gemm_bf16: std::sync::OnceLock<bool>,
    coopmat_affine_f16: std::sync::OnceLock<bool>,
    coopmat_affine_bf16: std::sync::OnceLock<bool>,
    gpu_id: usize,
    supports_captured_decode_graphs: bool,
    /// Pending captured-graph token outputs keyed by output buffer address.
    graph_outputs: Mutex<std::collections::HashMap<usize, PendingGraphOutput, FxBuildHasher>>,
    /// Dropped last: destroys the `ash::Device` and `ash::Instance`.
    context: Arc<VulkanContext>,
}

struct PendingGraphOutput {
    completion: super::graph::GraphCompletion,
    buffer: Arc<GpuBuffer>,
}

/// A deferred kernel record: `execute` appends these, `synchronize` plays
/// them back onto one command buffer in order.
type Encode = Box<
    dyn FnOnce(&mut candle_vulkan_kernels::CommandRecorder) -> std::result::Result<(), String>
        + Send,
>;

#[cfg(feature = "vulkan-debug")]
struct BatchProfile {
    stats: RecordStats,
    descriptor: DescriptorCacheStats,
    encode: std::time::Duration,
    submit: std::time::Duration,
    batches_total: u64,
}

/// A submitted batch and the fence slot that signals its completion.
pub struct SubmittedBatch {
    pub slot: usize,
    pub n_encodes: usize,
    pub generation: u64,
    retained: Mutex<Vec<Arc<GpuBuffer>>>,
    keepalive_f32: Mutex<Vec<BufferView<f32>>>,
    keepalive_u32: Mutex<Vec<BufferView<u32>>>,
    #[cfg(feature = "vulkan-debug")]
    profile: Option<BatchProfile>,
}

#[cfg(feature = "vulkan-debug")]
fn descriptor_delta(
    after: DescriptorCacheStats,
    before: DescriptorCacheStats,
) -> DescriptorCacheStats {
    DescriptorCacheStats {
        hits: after.hits.saturating_sub(before.hits),
        misses: after.misses.saturating_sub(before.misses),
        sets_allocated: after.sets_allocated.saturating_sub(before.sets_allocated),
        pool_resets: after.pool_resets.saturating_sub(before.pool_resets),
    }
}

/// A sampled token id that the GPU is copying (or has copied) into the
/// pinned id-readback ring, or that a captured graph slot is writing into
/// its persistent output buffer.
pub struct PipedId {
    device: VulkanDevice,
    inner: PipedIdInner,
}

enum PipedIdInner {
    Batch {
        batch: SubmittedBatch,
        id_slot: usize,
    },
    Graph {
        completion: super::graph::GraphCompletion,
        buffer: Arc<GpuBuffer>,
    },
}

impl PipedId {
    pub fn wait(self) -> Result<u32> {
        match self.inner {
            PipedIdInner::Batch { batch, id_slot } => self.device.read_id_slot(batch, id_slot),
            PipedIdInner::Graph { completion, buffer } => {
                completion.wait()?;
                buffer
                    .invalidate_mapped_range(0, 4)
                    .map_err(|e| Error::Vulkan(e.to_string().into()))?;
                let bytes = buffer
                    .read_mapped(0, 4)
                    .map_err(|e| Error::Vulkan(e.to_string().into()))?;
                Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
        }
    }
}

const FENCE_RING_SIZE: usize = 128;
/// Conservative wall-clock budget per batch. The estimate below can lag a
/// sudden workload change (for example model-load copies followed by heavy
/// prompt-prefill GEMMs), and a too-large batch can hit the RADV/amdgpu
/// watchdog (~2 s on integrated GPUs); 250 ms keeps ample margin while
/// still fitting a full decode forward on faster GPUs.
const BATCH_TIME_LIMIT_NS: u64 = 250_000_000;
const BATCH_EMA_INIT_NS: u64 = 2_000_000_000;
/// Decode closures per batch. The previous hard cap of 256 split a single
/// decode forward (e.g. ~720 closures for a 4B model) across several
/// command buffers and stalled mid-token; 1024 keeps a full decode forward in
/// one command buffer while the time cap and the override below retain a
/// conservative fallback.
const DEFAULT_MAX_BATCH_OPS: usize = 1024;
const MIN_BATCH_OPS: usize = 64;
const MAX_BATCH_OPS_LIMIT: usize = 4096;
const MAX_DISPATCHES_PER_ENCODE: u32 = 5;
const MAX_STORAGE_BUFFERS_PER_DISPATCH: u32 = 5;
const ID_RING_SLOTS: usize = 4;
const ID_RING_SLOT_BYTES: u64 = 64;

pub(crate) const POOL_MIN_BYTES: usize = 4096;
/// Buffer-pool limits must accommodate a full default batch; otherwise
/// benchmark loops that allocate same-sized outputs force `pool_return` to
/// synchronize mid-batch and reclaim buffers every batch.
const POOL_MAX_PER_SIZE: usize = 1024;
const POOL_MAX_ENTRIES: usize = 4096;
const POOL_MAX_BYTES: usize = 8192 * 1024 * 1024;

fn max_batch_ops_from_env() -> usize {
    std::env::var("CANDLE_VULKAN_MAX_BATCH_OPS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .map(|value| value.clamp(MIN_BATCH_OPS, MAX_BATCH_OPS_LIMIT))
        .unwrap_or(DEFAULT_MAX_BATCH_OPS)
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VulkanDevice({})", self.inner.gpu_id)
    }
}

impl VulkanDevice {
    pub fn new(gpu_id: usize) -> Result<Self> {
        let validation =
            cfg!(feature = "vulkan-debug") || std::env::var_os("VK_LAYER_PRINTF_ENABLE").is_some();
        let max_batch_ops = max_batch_ops_from_env();
        let context = VulkanContext::new(VulkanContextOptions {
            gpu_id,
            validation,
            descriptor_buffer: None,
            timeline_semaphore: None,
        })
        .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        let allocator =
            Arc::new(GpuAllocator::new(&context).map_err(|e| Error::Vulkan(e.to_string().into()))?);
        let descriptor_resources = Arc::new(
            DescriptorResources::new(
                &context,
                allocator.clone(),
                FENCE_RING_SIZE,
                max_batch_ops as u32 * MAX_DISPATCHES_PER_ENCODE * 2,
                max_batch_ops as u32
                    * MAX_DISPATCHES_PER_ENCODE
                    * MAX_STORAGE_BUFFERS_PER_DISPATCH
                    * 2,
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let kernels = Arc::new(
            AshKernels::new(
                context.clone(),
                allocator.clone(),
                descriptor_resources.clone(),
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let command_pool = Arc::new(
            CommandPoolRing::new(
                &context.device,
                context.queue_family_index,
                FENCE_RING_SIZE,
                context.descriptor_buffer_device().cloned(),
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let fences = Arc::new(
            FenceRing::new(&context.device, FENCE_RING_SIZE)
                .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let caps = context.capabilities;
        let supports_captured_decode_graphs =
            context.properties.device_type != vk::PhysicalDeviceType::CPU;
        let mut fence_state = Vec::with_capacity(FENCE_RING_SIZE);
        for _ in 0..FENCE_RING_SIZE {
            fence_state.push(FenceState {
                in_use: false,
                generation: 0,
                submit_time: Instant::now(),
            });
        }
        Ok(Self {
            inner: Arc::new(DeviceInner {
                context,
                allocator,
                kernels,
                command_pool,
                descriptor_resources,
                fences,
                fence_state: Mutex::new(fence_state),
                fence_next: AtomicUsize::new(0),
                in_flight: AtomicUsize::new(0),
                seed: AtomicU64::new(0),
                pending: Mutex::new(Vec::new()),
                keepalive_f32: Mutex::new(Vec::new()),
                keepalive_u32: Mutex::new(Vec::new()),
                pool_free: Mutex::new(FreePool::new()),
                pool_pending: Mutex::new((Vec::new(), 0)),
                buffer_instances: Mutex::new(std::collections::HashMap::with_hasher(FxBuildHasher)),
                readback: Mutex::new(None),
                readback_lock: Mutex::new(()),
                id_ring: Mutex::new(None),
                id_ring_next: AtomicUsize::new(0),
                batch_ns_per_encode: AtomicU64::new(BATCH_EMA_INIT_NS),
                max_batch_ops,
                #[cfg(feature = "vulkan-debug")]
                profile_batches_total: AtomicU64::new(0),
                #[cfg(feature = "vulkan-debug")]
                profile_batches_since_token: AtomicU64::new(0),
                atomic_f32: caps.atomic_f32,
                atomic_f64: caps.atomic_f64,
                atomic_f16: caps.atomic_f16,
                supports_f8e4m3: caps.f8e4m3,
                supports_bf16: caps.bf16,
                f8e4m3_ext: caps.f8e4m3_ext,
                f8e4m3_feature: caps.f8e4m3_feature,
                bf16_ext: caps.bf16_ext,
                bf16_feature: caps.bf16_feature,
                shader_f64: caps.shader_f64,
                supports_coopmat: caps.coopmat,
                supports_dp4a: caps.dp4a,
                coopmat_fp8: caps.coopmat_fp8,
                coopmat_per_element: caps.coopmat_per_element,
                coopmat_workgroup_scope: caps.coopmat_workgroup_scope,
                coopmat_bf16: caps.coopmat_bf16,
                coopmat_conversions: caps.coopmat_conversions,
                coopmat_tensor_addressing: caps.coopmat_tensor_addressing,
                coopmat_block_loads: caps.coopmat_block_loads,
                subgroup_size: caps.subgroup_size,
                vulkan_memory_model: caps.vulkan_memory_model,
                coopmat_gemm_f16: std::sync::OnceLock::new(),
                coopmat_gemm_bf16: std::sync::OnceLock::new(),
                coopmat_affine_f16: std::sync::OnceLock::new(),
                coopmat_affine_bf16: std::sync::OnceLock::new(),
                gpu_id,
                supports_captured_decode_graphs,
                graph_outputs: Mutex::new(std::collections::HashMap::with_hasher(FxBuildHasher)),
            }),
        })
    }

    pub fn supports_atomic_fadd(&self, dtype: DType) -> bool {
        match dtype {
            DType::F32 => self.inner.atomic_f32,
            DType::F64 => self.inner.atomic_f64,
            DType::F16 => self.inner.atomic_f16,
            _ => false,
        }
    }

    pub fn supports_f8e4m3(&self) -> bool {
        self.inner.supports_f8e4m3
    }

    pub fn supports_bf16(&self) -> bool {
        self.inner.supports_bf16
    }

    /// Whether the device and queue enable the Vulkan `shaderFloat64`
    /// feature. f64 tensors and kernels are unavailable when this is false.
    pub fn supports_f64(&self) -> bool {
        self.inner.shader_f64
    }

    pub fn properties(&self) -> &vk::PhysicalDeviceProperties {
        &self.inner.context.properties
    }

    pub fn has_extension(&self, name: &str) -> bool {
        self.inner
            .context
            .extension_names
            .iter()
            .any(|ext| ext == name)
    }

    pub fn supports_f8e4m3_ext(&self) -> bool {
        self.inner.f8e4m3_ext
    }

    pub fn supports_f8e4m3_feature(&self) -> bool {
        self.inner.f8e4m3_feature
    }

    pub fn supports_bf16_ext(&self) -> bool {
        self.inner.bf16_ext
    }

    pub fn supports_bf16_feature(&self) -> bool {
        self.inner.bf16_feature
    }

    pub fn supports_coopmat_gemm(&self) -> bool {
        // The coopmat shaders use a 64-thread workgroup and guard the
        // cooperative-matrix section with `WaveGetLaneCount()`, so they run
        // one subgroup on both wave64 (AMD) and wave32 (NVIDIA) devices.
        self.inner.supports_coopmat
            && self.inner.vulkan_memory_model
            && self.inner.subgroup_size >= 32
    }

    pub fn coopmat_conversions(&self) -> bool {
        self.inner.coopmat_conversions
    }

    /// Workgroup-scope cooperative-matrix operations.
    pub fn coopmat_workgroup_scope(&self) -> bool {
        self.inner.coopmat_workgroup_scope
    }

    /// Per-element cooperative-matrix operations (MapElement).
    pub fn coopmat_per_element(&self) -> bool {
        self.inner.coopmat_per_element
    }

    /// FP8 (E4M3) cooperative-matrix support with per-element ops for
    /// epilogue scaling.
    pub fn coopmat_fp8(&self) -> bool {
        self.inner.coopmat_fp8 && self.inner.coopmat_per_element
    }

    /// Number of 16-column tiles a 64-thread coopmat workgroup computes:
    /// one per subgroup (2 on wave32, 1 on wave64).
    pub fn coopmat_tiles_per_workgroup(&self) -> usize {
        (64 / self.inner.subgroup_size as usize).max(1)
    }

    pub fn coopmat_tensor_addressing(&self) -> bool {
        self.inner.coopmat_tensor_addressing
    }

    pub fn coopmat_block_loads(&self) -> bool {
        self.inner.coopmat_block_loads
    }

    pub fn supports_dp4a(&self) -> bool {
        self.inner.supports_dp4a
    }

    pub fn coopmat_gemm_available(&self, dtype: DType) -> bool {
        if !self.supports_coopmat_gemm() {
            return false;
        }
        if dtype == DType::BF16 && !self.inner.coopmat_bf16 {
            return false;
        }
        let lock = match dtype {
            DType::F16 => &self.inner.coopmat_gemm_f16,
            DType::BF16 => &self.inner.coopmat_gemm_bf16,
            _ => return false,
        };
        *lock.get_or_init(|| {
            let (source, name) = match dtype {
                DType::F16 => {
                    if self.inner.coopmat_conversions {
                        (
                            candle_vulkan_kernels::Source::GemmCoopMatF16Conv,
                            candle_vulkan_kernels::KernelName::GemmCoopMatF16Conv,
                        )
                    } else {
                        (
                            candle_vulkan_kernels::Source::GemmCoopMatF16,
                            candle_vulkan_kernels::KernelName::GemmCoopMatF16,
                        )
                    }
                }
                _ => {
                    if self.inner.coopmat_conversions {
                        (
                            candle_vulkan_kernels::Source::GemmCoopMatBf16Conv,
                            candle_vulkan_kernels::KernelName::GemmCoopMatBf16Conv,
                        )
                    } else {
                        (
                            candle_vulkan_kernels::Source::GemmCoopMatBf16,
                            candle_vulkan_kernels::KernelName::GemmCoopMatBf16,
                        )
                    }
                }
            };
            if self.inner.kernels.load_entry(source, name).is_err() {
                return false;
            }
            match dtype {
                DType::F16 => self.probe_coopmat_f16(source, name),
                _ => self.probe_coopmat_bf16(source, name),
            }
        })
    }

    pub(crate) fn coopmat_affine_available(&self, dtype: DType) -> bool {
        if !self.coopmat_gemm_available(dtype) {
            return false;
        }
        let lock = match dtype {
            DType::F16 => &self.inner.coopmat_affine_f16,
            DType::BF16 => &self.inner.coopmat_affine_bf16,
            _ => return false,
        };
        *lock.get_or_init(|| match dtype {
            DType::F16 => self.probe_coopmat_affine_f16(),
            _ => self.probe_coopmat_affine_bf16(),
        })
    }

    pub(crate) fn allocator(&self) -> &Arc<GpuAllocator> {
        &self.inner.allocator
    }

    pub(crate) fn readback(&self) -> &Mutex<Option<Arc<GpuBuffer>>> {
        &self.inner.readback
    }

    pub(crate) fn readback_lock(&self) -> &Mutex<()> {
        &self.inner.readback_lock
    }

    pub(crate) fn reset_profile_token_batches(&self) {
        #[cfg(feature = "vulkan-debug")]
        self.inner
            .profile_batches_since_token
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn pool_take(&self, dtype: DType, bytes: usize) -> Option<BufferView<u8>> {
        let mut free = self.inner.pool_free.lock().ok()?;
        let by_size = free.map.get_mut(&dtype)?;
        let actual = *by_size.range(bytes..).next()?.0;
        let buf = {
            let entry = by_size.get_mut(&actual)?;
            let buf = entry.pop()?;
            if entry.is_empty() {
                by_size.remove(&actual);
            }
            buf
        };
        free.total_bytes -= actual;
        Some(BufferView::new(buf, 0, bytes))
    }

    pub(crate) fn pool_return(&self, dtype: DType, buf: Arc<GpuBuffer>) {
        let pending_batch = self
            .inner
            .pending
            .lock()
            .map(|p| !p.is_empty())
            .unwrap_or(true);
        let in_flight = self
            .inner
            .in_flight
            .load(std::sync::atomic::Ordering::SeqCst)
            > 0;
        if pending_batch || in_flight {
            let size = buf.size() as usize;
            if let Ok(mut pending) = self.inner.pool_pending.lock() {
                if pending.1.saturating_add(size) <= POOL_MAX_BYTES {
                    pending.0.push((dtype, buf));
                    pending.1 += size;
                    return;
                }
            }
            if self.synchronize().is_err() {
                if let Ok(mut pending) = self.inner.pool_pending.lock() {
                    pending.0.push((dtype, buf));
                    pending.1 = pending.1.saturating_add(size);
                }
                return;
            }
            if self
                .inner
                .in_flight
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
            {
                if let Ok(mut pending) = self.inner.pool_pending.lock() {
                    pending.0.push((dtype, buf));
                    pending.1 = pending.1.saturating_add(size);
                }
                return;
            }
        }
        if let Ok(mut free) = self.inner.pool_free.lock() {
            Self::pool_insert(&mut free, dtype, buf);
        }
    }

    fn pool_insert(free: &mut FreePool, dtype: DType, buf: Arc<GpuBuffer>) {
        let actual = buf.size() as usize;
        let entries: usize = free.map.values().map(|by_size| by_size.len()).sum();
        let by_size = free.map.entry(dtype).or_default();
        if !by_size.contains_key(&actual) && entries >= POOL_MAX_ENTRIES {
            return;
        }
        let entry = by_size.entry(actual).or_default();
        if entry.len() < POOL_MAX_PER_SIZE && free.total_bytes + actual <= POOL_MAX_BYTES {
            entry.push(buf);
            free.total_bytes += actual;
        }
    }

    pub(crate) fn buffer_instance_add(&self, buffer: &Arc<GpuBuffer>) {
        let mut map = match self.inner.buffer_instances.lock() {
            Ok(m) => m,
            Err(_) => return,
        };
        let entry = map.entry(Arc::as_ptr(buffer) as usize).or_insert_with(|| {
            Arc::new(BufferInstance {
                count: AtomicUsize::new(0),
            })
        });
        entry
            .count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn buffer_instance_sub(&self, buffer: &Arc<GpuBuffer>) -> bool {
        let mut map = match self.inner.buffer_instances.lock() {
            Ok(m) => m,
            Err(_) => return false,
        };
        let key = Arc::as_ptr(buffer) as usize;
        let Some(entry) = map.get(&key).cloned() else {
            return false;
        };
        let prev = entry
            .count
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        if prev == 1 {
            map.remove(&key);
            return true;
        }
        false
    }

    pub fn execute<F>(&self, encode: F) -> Result<()>
    where
        F: FnOnce(&mut candle_vulkan_kernels::CommandRecorder) -> std::result::Result<(), String>
            + Send
            + 'static,
    {
        if candle_vulkan_kernels::runtime::graph::capture_active() {
            let boxed: Encode = Box::new(encode);
            return match candle_vulkan_kernels::runtime::graph::capture_execute_encoder(boxed) {
                Some(Ok(())) => Ok(()),
                Some(Err(e)) => Err(Error::Vulkan(e.into())),
                None => Err(Error::Vulkan(
                    "Vulkan graph capture state disappeared during execute".into(),
                )),
            };
        }
        let reached_cap = {
            let mut pending = self
                .inner
                .pending
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            pending.push(Box::new(encode));
            let n = pending.len() as u64;
            let est_ns = n.saturating_mul(
                self.inner
                    .batch_ns_per_encode
                    .load(std::sync::atomic::Ordering::Relaxed),
            );
            n >= self.inner.max_batch_ops as u64 || est_ns > BATCH_TIME_LIMIT_NS
        };
        if reached_cap {
            self.synchronize()?;
        }
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        if candle_vulkan_kernels::runtime::graph::capture_active() {
            return Err(Error::Vulkan(
                "synchronization requested during Vulkan graph capture".into(),
            ));
        }
        self.wait_graph_outputs()?;
        match self.submit_batch()? {
            Some(batch) => self.finish_batch(&batch),
            None => Ok(()),
        }
    }

    /// Barriers for a dispatch that the non-captured path isolates with a
    /// full device synchronize (the RADV Q6_K ordering workaround): during a
    /// graph capture record a full memory barrier into the captured command
    /// buffer instead; otherwise synchronize.
    pub(crate) fn capture_barrier_or_synchronize(&self) -> Result<()> {
        if candle_vulkan_kernels::runtime::graph::capture_active() {
            match candle_vulkan_kernels::runtime::graph::capture_record_barrier() {
                Some(Ok(())) => Ok(()),
                Some(Err(e)) => Err(Error::Vulkan(e.to_string().into())),
                None => Err(Error::Vulkan(
                    "Vulkan graph capture state disappeared during barrier".into(),
                )),
            }
        } else {
            self.synchronize()
        }
    }

    pub(crate) fn register_graph_output(
        &self,
        buffer: &Arc<GpuBuffer>,
        completion: super::graph::GraphCompletion,
    ) -> Result<()> {
        let key = Arc::as_ptr(buffer) as usize;
        let mut outputs = self
            .inner
            .graph_outputs
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        outputs.insert(
            key,
            PendingGraphOutput {
                completion,
                buffer: buffer.clone(),
            },
        );
        Ok(())
    }

    pub(crate) fn wait_graph_outputs(&self) -> Result<()> {
        let pending = {
            let mut outputs = self
                .inner
                .graph_outputs
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            std::mem::take(&mut *outputs)
        };
        for (_, output) in pending {
            output.completion.wait()?;
        }
        Ok(())
    }

    pub fn submit_batch(&self) -> Result<Option<SubmittedBatch>> {
        let mut pending = self
            .inner
            .pending
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        let mut encodes = std::mem::take(&mut *pending);
        drop(pending);
        if encodes.is_empty() {
            return Ok(None);
        }
        self.inner
            .in_flight
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut in_flight_guard = InFlightGuard {
            counter: &self.inner.in_flight,
            armed: true,
        };
        let n_encodes = encodes.len();
        let slot = self
            .inner
            .fence_next
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % FENCE_RING_SIZE;
        let in_use = self
            .inner
            .fence_state
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?
            .get(slot)
            .map(|s| s.in_use)
            .unwrap_or(false);
        if in_use {
            self.inner
                .fences
                .wait(slot, u64::MAX)
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        }
        self.inner
            .fences
            .reset(slot)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        self.inner
            .descriptor_resources
            .prepare(
                slot,
                self.inner.max_batch_ops as u32 * MAX_DISPATCHES_PER_ENCODE,
                self.inner.max_batch_ops as u32
                    * MAX_DISPATCHES_PER_ENCODE
                    * MAX_STORAGE_BUFFERS_PER_DISPATCH,
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        #[cfg(feature = "vulkan-debug")]
        let t_record = Instant::now();
        #[cfg(feature = "vulkan-debug")]
        let desc_before = self.inner.descriptor_resources.slot_stats(slot).ok();
        let mut recorder = self
            .inner
            .command_pool
            .begin(slot)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        recorder
            .reserve_retained(n_encodes.saturating_mul(MAX_STORAGE_BUFFERS_PER_DISPATCH as usize));
        for encode in encodes.drain(..) {
            encode(&mut recorder).map_err(|e| Error::Vulkan(e.into()))?;
        }
        {
            let mut pending = self
                .inner
                .pending
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            if pending.is_empty() {
                *pending = encodes;
            }
        }
        #[cfg(feature = "vulkan-debug")]
        let record_stats = recorder.stats();
        #[cfg(feature = "vulkan-debug")]
        let desc_after = self.inner.descriptor_resources.slot_stats(slot).ok();
        #[cfg(feature = "vulkan-debug")]
        let descriptor_stats = match (desc_before, desc_after) {
            (Some(before), Some(after)) => descriptor_delta(after, before),
            _ => DescriptorCacheStats::default(),
        };
        #[cfg(feature = "vulkan-debug")]
        let encode_elapsed = t_record.elapsed();
        let retained = recorder.take_retained();
        let keepalive_f32 = std::mem::take(
            &mut *self
                .inner
                .keepalive_f32
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let keepalive_u32 = std::mem::take(
            &mut *self
                .inner
                .keepalive_u32
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let generation = {
            let mut states = self
                .inner
                .fence_state
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            let state = states
                .get_mut(slot)
                .ok_or_else(|| Error::Vulkan("fence ring index out of range".into()))?;
            state.in_use = true;
            state.generation = state.generation.wrapping_add(1);
            state.submit_time = Instant::now();
            state.generation
        };
        // VkQueue external synchronization requires all submissions to be
        // serialized; keep the queue lock held through vkQueueSubmit.
        let queue = self
            .inner
            .context
            .queue
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        let fence = self
            .inner
            .fences
            .fence(slot)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        #[cfg(feature = "vulkan-debug")]
        let t_submit = Instant::now();
        if let Err(e) = recorder.submit(*queue, fence) {
            drop(queue);
            if let Ok(mut states) = self.inner.fence_state.lock() {
                if let Some(state) = states.get_mut(slot) {
                    state.in_use = false;
                }
            }
            return Err(Error::Vulkan(e.to_string().into()));
        }
        drop(queue);
        #[cfg(feature = "vulkan-debug")]
        let batch_profile = {
            let batches_total = self
                .inner
                .profile_batches_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            self.inner
                .profile_batches_since_token
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(BatchProfile {
                stats: record_stats,
                descriptor: descriptor_stats,
                encode: encode_elapsed,
                submit: t_submit.elapsed(),
                batches_total,
            })
        };
        in_flight_guard.armed = false;

        Ok(Some(SubmittedBatch {
            slot,
            n_encodes,
            generation,
            retained: Mutex::new(retained),
            keepalive_f32: Mutex::new(keepalive_f32),
            keepalive_u32: Mutex::new(keepalive_u32),
            #[cfg(feature = "vulkan-debug")]
            profile: batch_profile,
        }))
    }

    pub fn finish_batch(&self, batch: &SubmittedBatch) -> Result<()> {
        #[cfg(feature = "vulkan-debug")]
        let t_wait = Instant::now();
        let signaled = self
            .inner
            .fences
            .wait(batch.slot, 60_000_000_000)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        if !signaled {
            return Err(Error::Vulkan("timed out waiting for Vulkan batch".into()));
        }
        #[cfg(feature = "vulkan-debug")]
        let fence_wait = t_wait.elapsed();
        if batch.n_encodes > 0 {
            let submit_elapsed_ns = self
                .inner
                .fence_state
                .lock()
                .ok()
                .and_then(|states| {
                    states
                        .get(batch.slot)
                        .filter(|s| s.generation == batch.generation)
                        .map(|s| s.submit_time.elapsed().as_nanos() as u64)
                })
                .unwrap_or(0);
            let measured_ns = std::cmp::max(1_000, submit_elapsed_ns / batch.n_encodes as u64);
            let old = self
                .inner
                .batch_ns_per_encode
                .load(std::sync::atomic::Ordering::Relaxed);
            // Rise immediately when work gets heavier (protecting against a
            // slow prefill batch after light load-time copies), and decay
            // gradually when it gets lighter so the estimate stays
            // conservative across bursts.
            let new = if measured_ns > old {
                measured_ns
            } else {
                old.saturating_add(measured_ns) / 2
            };
            self.inner
                .batch_ns_per_encode
                .store(new, std::sync::atomic::Ordering::Relaxed);
        }
        let was_in_use = self
            .inner
            .fence_state
            .lock()
            .ok()
            .and_then(|mut states| {
                states
                    .get_mut(batch.slot)
                    .filter(|s| s.generation == batch.generation)
                    .map(|state| {
                        let was = state.in_use;
                        state.in_use = false;
                        was
                    })
            })
            .unwrap_or(false);
        if was_in_use {
            self.inner
                .in_flight
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
        let pending_empty = self
            .inner
            .pending
            .lock()
            .map(|p| p.is_empty())
            .unwrap_or(false);
        if self
            .inner
            .in_flight
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
            && pending_empty
        {
            let drained = {
                let mut pending = self
                    .inner
                    .pool_pending
                    .lock()
                    .map_err(|e| Error::Vulkan(e.to_string().into()))?;
                pending.1 = 0;
                std::mem::take(&mut pending.0)
            };
            if !drained.is_empty() {
                let mut free = self
                    .inner
                    .pool_free
                    .lock()
                    .map_err(|e| Error::Vulkan(e.to_string().into()))?;
                for (dtype, buf) in drained {
                    Self::pool_insert(&mut free, dtype, buf);
                }
            }
        }
        #[cfg(feature = "vulkan-debug")]
        if let Some(profile) = &batch.profile {
            tracing::debug!(
                "vulkan profile: batch={} slot={} encodes={} dispatches={} pipeline_binds={} pipeline_bind_skips={} descriptor_binds={} descriptor_bind_skips={} push_constants={} push_constant_skips={} barriers={} retained_buffers={} dscache_hits={} dscache_misses={} dscache_allocated={} dscache_resets={} encode={:?} submit={:?} fence_wait={:?}",
                profile.batches_total,
                batch.slot,
                batch.n_encodes,
                profile.stats.dispatches,
                profile.stats.pipeline_binds,
                profile.stats.pipeline_bind_skips,
                profile.stats.descriptor_binds,
                profile.stats.descriptor_bind_skips,
                profile.stats.push_constants,
                profile.stats.push_constant_skips,
                profile.stats.barriers,
                profile.stats.retained_buffers,
                profile.descriptor.hits,
                profile.descriptor.misses,
                profile.descriptor.sets_allocated,
                profile.descriptor.pool_resets,
                profile.encode,
                profile.submit,
                fence_wait,
            );
        }
        if let Ok(mut retained) = batch.retained.lock() {
            drop(std::mem::take(&mut *retained));
        }
        if let Ok(mut keepalive) = batch.keepalive_f32.lock() {
            drop(std::mem::take(&mut *keepalive));
        }
        if let Ok(mut keepalive) = batch.keepalive_u32.lock() {
            drop(std::mem::take(&mut *keepalive));
        }
        Ok(())
    }

    fn id_ring_buffer(&self) -> Result<BufferView<u8>> {
        let bytes = ID_RING_SLOTS as u64 * ID_RING_SLOT_BYTES;
        let mut ring = self
            .inner
            .id_ring
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        if let Some(buffer) = ring.as_ref() {
            return Ok(BufferView::new(buffer.clone(), 0, bytes as usize));
        }
        let buffer = Arc::new(
            GpuBuffer::new(
                self.inner.allocator.clone(),
                bytes,
                buffer_usage(),
                MemoryLocation::CpuToGpu,
                "id-readback-ring",
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let view = BufferView::new(buffer.clone(), 0, bytes as usize);
        *ring = Some(buffer);
        Ok(view)
    }

    pub fn submit_id_readback(&self, id: &VulkanStorage) -> Result<PipedId> {
        let src = match id.buffer() {
            VulkanStorageBuffer::U32(sub) if sub.len() == 1 && sub.offset() == 0 => {
                id.buffer().as_u8().slice(0..4)
            }
            _ => {
                return Err(Error::Vulkan(
                    "submit_id_readback: id must be a one-element U32 storage".into(),
                ))
            }
        };
        let buffer = id.buffer().buffer();
        let graph_output = {
            let mut outputs = self
                .inner
                .graph_outputs
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            outputs.remove(&(Arc::as_ptr(&buffer) as usize))
        };
        if let Some(output) = graph_output {
            return Ok(PipedId {
                device: self.clone(),
                inner: PipedIdInner::Graph {
                    completion: output.completion,
                    buffer: output.buffer,
                },
            });
        }
        let ring = self.id_ring_buffer()?;
        let id_slot = self
            .inner
            .id_ring_next
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % ID_RING_SLOTS;
        let offset = id_slot as u64 * ID_RING_SLOT_BYTES;
        let dst = ring.slice(offset..offset + 4);
        {
            let mut pending = self
                .inner
                .pending
                .lock()
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            pending.push(Box::new(move |cbb| {
                cbb.copy_buffer(&src, &dst).map_err(|e| e.to_string())?;
                Ok(())
            }));
        }
        let batch = self
            .submit_batch()?
            .ok_or_else(|| Error::Vulkan("submit_id_readback: no batch was submitted".into()))?;
        #[cfg(feature = "vulkan-debug")]
        {
            let token_batches = self
                .inner
                .profile_batches_since_token
                .swap(0, std::sync::atomic::Ordering::Relaxed);
            tracing::debug!("vulkan profile: token batches={token_batches}");
        }
        Ok(PipedId {
            device: self.clone(),
            inner: PipedIdInner::Batch { batch, id_slot },
        })
    }

    fn read_id_slot(&self, batch: SubmittedBatch, id_slot: usize) -> Result<u32> {
        self.finish_batch(&batch)?;
        let ring = self.id_ring_buffer()?;
        let offset = id_slot as u64 * ID_RING_SLOT_BYTES;
        let bytes = ring
            .buffer()
            .read_mapped(offset, 4)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<BufferView<f32>> {
        self.upload_typed(data, "upload-f32", false)
    }

    pub fn upload_u8(&self, data: &[u8]) -> Result<BufferView<u8>> {
        self.upload_typed(data, "upload-u8", false)
    }

    pub fn upload_u32(&self, data: &[u32]) -> Result<BufferView<u32>> {
        self.upload_typed(data, "upload-u32", false)
    }

    pub(crate) fn upload_u32_for_blocks(
        &self,
        data: &[u32],
        block_len: usize,
    ) -> Result<BufferView<u32>> {
        // A host-visible index is read once per output element, so the
        // read amplification is `block_len`. Keep large-block gathers in
        // device-local memory; small-block copies benefit from skipping the
        // staging allocation and copy.
        self.upload_typed(data, "upload-u32", block_len <= 64)
    }

    fn upload_typed<T: Copy + Send + Sync + 'static>(
        &self,
        data: &[T],
        name: &str,
        direct_small: bool,
    ) -> Result<BufferView<T>> {
        let bytes_len = std::mem::size_of_val(data);
        // Small index uploads are cheaper to place in host-visible memory
        // and read directly than to allocate a separate device-local buffer
        // plus staging buffer and record a copy.
        const DIRECT_UPLOAD_MAX_BYTES: usize = 256 * 1024;
        if direct_small && bytes_len <= DIRECT_UPLOAD_MAX_BYTES {
            let buffer = Arc::new(
                GpuBuffer::new(
                    self.inner.allocator.clone(),
                    bytes_len.max(1) as u64,
                    buffer_usage(),
                    MemoryLocation::CpuToGpu,
                    name,
                )
                .map_err(|e| Error::Vulkan(e.to_string().into()))?,
            );
            let bytes =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes_len) };
            buffer
                .write_mapped(0, bytes)
                .map_err(|e| Error::Vulkan(e.to_string().into()))?;
            return Ok(BufferView::<T>::new(buffer, 0, data.len()));
        }
        let buffer = Arc::new(
            GpuBuffer::new(
                self.inner.allocator.clone(),
                bytes_len.max(1) as u64,
                buffer_usage(),
                MemoryLocation::GpuOnly,
                name,
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let staging = Arc::new(
            GpuBuffer::new(
                self.inner.allocator.clone(),
                bytes_len.max(1) as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
                "upload-staging",
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes_len) };
        staging
            .write_mapped(0, bytes)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        let src = BufferView::<T>::new(staging, 0, data.len());
        let dst = BufferView::<T>::new(buffer, 0, data.len());
        let dst_ret = dst.clone();
        self.execute(move |cbb| {
            cbb.copy_buffer(&src, &dst).map_err(|e| e.to_string())?;
            Ok(())
        })?;
        Ok(dst_ret)
    }

    pub fn new_f32_buffer(&self, len: usize) -> Result<BufferView<f32>> {
        let buffer = Arc::new(
            GpuBuffer::new(
                self.inner.allocator.clone(),
                (len * std::mem::size_of::<f32>()).max(1) as u64,
                buffer_usage(),
                MemoryLocation::GpuOnly,
                "f32-buffer",
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let view = BufferView::<f32>::new(buffer, 0, len);
        let dst = view.clone();
        self.execute(move |cbb| {
            cbb.fill_buffer(&dst, 0).map_err(|e| e.to_string())?;
            Ok(())
        })?;
        self.inner
            .keepalive_f32
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?
            .push(view.clone());
        Ok(view)
    }

    pub fn new_u32_buffer(&self, len: usize) -> Result<BufferView<u32>> {
        let buffer = Arc::new(
            GpuBuffer::new(
                self.inner.allocator.clone(),
                (len * std::mem::size_of::<u32>()).max(1) as u64,
                buffer_usage(),
                MemoryLocation::GpuOnly,
                "u32-buffer",
            )
            .map_err(|e| Error::Vulkan(e.to_string().into()))?,
        );
        let view = BufferView::<u32>::new(buffer, 0, len);
        let dst = view.clone();
        self.execute(move |cbb| {
            cbb.fill_buffer(&dst, 0).map_err(|e| e.to_string())?;
            Ok(())
        })?;
        self.inner
            .keepalive_u32
            .lock()
            .map_err(|e| Error::Vulkan(e.to_string().into()))?
            .push(view.clone());
        Ok(view)
    }

    pub fn seed_atomic(&self) -> &AtomicU64 {
        &self.inner.seed
    }

    pub fn gpu_id(&self) -> usize {
        self.inner.gpu_id
    }

    /// Vulkan vendor ID of the physical device (e.g. `0x10de` NVIDIA,
    /// `0x1002` AMD, `0x8086` Intel).
    pub fn adapter_vendor_id(&self) -> u32 {
        self.inner.context.properties.vendor_id
    }

    /// Whether this device is eligible for captured decode graphs. CPU
    /// software Vulkan adapters such as llvmpipe are excluded; graph replay
    /// supports both classic descriptor pools and optional descriptor
    /// buffers, and per-slot fences or timeline semaphores.
    pub fn supports_captured_decode_graphs(&self) -> bool {
        self.inner.supports_captured_decode_graphs
    }

    /// `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment` (clamped to
    /// at least 1). Graph arena slices used as storage buffer descriptors are
    /// aligned to this so descriptor-buffer addresses stay valid.
    pub(crate) fn min_storage_buffer_offset_alignment(&self) -> u64 {
        self.inner
            .context
            .limits
            .min_storage_buffer_offset_alignment
            .max(1) as u64
    }

    /// Human-readable physical device name reported by the Vulkan driver.
    pub fn adapter_name(&self) -> String {
        let name = &self.inner.context.properties.device_name;
        let bytes: Vec<u8> = name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn kernels(&self) -> Arc<AshKernels> {
        self.inner.kernels.clone()
    }

    /// Vulkan context and allocator used by graph capture.
    pub(crate) fn graph_resources(&self) -> (Arc<VulkanContext>, Arc<GpuAllocator>) {
        (self.inner.context.clone(), self.inner.allocator.clone())
    }

    fn probe_coopmat_f16(
        &self,
        source: candle_vulkan_kernels::Source,
        name: candle_vulkan_kernels::KernelName,
    ) -> bool {
        let a = vec![f16::from_f32(1.0); 16 * 32];
        let b: Vec<f16> = (0..32 * 16)
            .map(|i| f16::from_f32((i % 16) as f32 * 0.5))
            .collect();
        let params = candle_vulkan_kernels::push_constants::GemmParams {
            batch: 1,
            m: 16,
            n: 16,
            k: 32,
            rhs_transposed: 0,
            sk: 32,
            sn: 16,
        };
        let kernels = self.kernels();
        if self.inner.coopmat_conversions {
            let out = vec![f16::from_f32(0.0); 16 * 16];
            let a_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F16(a)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let b_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F16(b)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let out_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F16(out)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let (a_b, b_b, out_b) = match (a_s.buffer(), b_s.buffer(), out_s.buffer()) {
                (
                    VulkanStorageBuffer::F16(a),
                    VulkanStorageBuffer::F16(b),
                    VulkanStorageBuffer::F16(o),
                ) => (a.clone(), b.clone(), o.clone()),
                _ => return false,
            };
            let tile_cols = self.coopmat_tiles_per_workgroup();
            if self
                .execute(move |cbb| {
                    candle_vulkan_kernels::call_gemm_slang::<f16>(
                        cbb, &kernels, source, name, &a_b, &b_b, &out_b, &params, 1, 16, 16,
                        tile_cols,
                    )
                    .map_err(|e| e.to_string())
                })
                .is_err()
            {
                return false;
            }
            match out_s.to_cpu_storage() {
                Ok(cpu) => match cpu.as_slice::<f16>() {
                    Ok(got) => got
                        .iter()
                        .enumerate()
                        .all(|(i, v)| (v.to_f32() - 16.0 * (i % 16) as f32).abs() < 0.05),
                    Err(_) => false,
                },
                Err(_) => false,
            }
        } else {
            let out = vec![0.0f32; 16 * 16];
            let a_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F16(a)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let b_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F16(b)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let out_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F32(out)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let (a_b, b_b, out_b) = match (a_s.buffer(), b_s.buffer(), out_s.buffer()) {
                (
                    VulkanStorageBuffer::F16(a),
                    VulkanStorageBuffer::F16(b),
                    VulkanStorageBuffer::F32(o),
                ) => (a.clone(), b.clone(), o.clone()),
                _ => return false,
            };
            let tile_cols = self.coopmat_tiles_per_workgroup();
            if self
                .execute(move |cbb| {
                    candle_vulkan_kernels::call_gemm_coopmat_f32_out::<f16>(
                        cbb, &kernels, source, name, &a_b, &b_b, &out_b, &params, 1, 16, 16,
                        tile_cols,
                    )
                    .map_err(|e| e.to_string())
                })
                .is_err()
            {
                return false;
            }
            match out_s.to_cpu_storage() {
                Ok(cpu) => match cpu.as_slice::<f32>() {
                    Ok(got) => got
                        .iter()
                        .enumerate()
                        .all(|(i, v)| (v - 16.0 * (i % 16) as f32).abs() < 0.05),
                    Err(_) => false,
                },
                Err(_) => false,
            }
        }
    }

    fn probe_coopmat_bf16(
        &self,
        source: candle_vulkan_kernels::Source,
        name: candle_vulkan_kernels::KernelName,
    ) -> bool {
        let a = vec![half::bf16::from_f32(1.0); 16 * 32];
        let b: Vec<half::bf16> = (0..32 * 16)
            .map(|i| half::bf16::from_f32((i % 16) as f32 * 0.5))
            .collect();
        let params = candle_vulkan_kernels::push_constants::GemmParams {
            batch: 1,
            m: 16,
            n: 16,
            k: 32,
            rhs_transposed: 0,
            sk: 32,
            sn: 16,
        };
        let kernels = self.kernels();
        if self.inner.coopmat_conversions {
            let out = vec![half::bf16::from_f32(0.0); 16 * 16];
            let a_s = match self.storage_from_cpu_storage(&crate::CpuStorage::BF16(a)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let b_s = match self.storage_from_cpu_storage(&crate::CpuStorage::BF16(b)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let out_s = match self.storage_from_cpu_storage(&crate::CpuStorage::BF16(out)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let (a_b, b_b, out_b) = match (a_s.buffer(), b_s.buffer(), out_s.buffer()) {
                (
                    VulkanStorageBuffer::BF16(a),
                    VulkanStorageBuffer::BF16(b),
                    VulkanStorageBuffer::BF16(o),
                ) => (a.clone(), b.clone(), o.clone()),
                _ => return false,
            };
            let tile_cols = self.coopmat_tiles_per_workgroup();
            if self
                .execute(move |cbb| {
                    candle_vulkan_kernels::call_gemm_slang::<half::bf16>(
                        cbb, &kernels, source, name, &a_b, &b_b, &out_b, &params, 1, 16, 16,
                        tile_cols,
                    )
                    .map_err(|e| e.to_string())
                })
                .is_err()
            {
                return false;
            }
            match out_s.to_cpu_storage() {
                Ok(cpu) => match cpu.as_slice::<half::bf16>() {
                    Ok(got) => got
                        .iter()
                        .enumerate()
                        .all(|(i, v)| (v.to_f32() - 16.0 * (i % 16) as f32).abs() < 0.5),
                    Err(_) => false,
                },
                Err(_) => false,
            }
        } else {
            let out = vec![0.0f32; 16 * 16];
            let a_s = match self.storage_from_cpu_storage(&crate::CpuStorage::BF16(a)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let b_s = match self.storage_from_cpu_storage(&crate::CpuStorage::BF16(b)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let out_s = match self.storage_from_cpu_storage(&crate::CpuStorage::F32(out)) {
                Ok(s) => s,
                Err(_) => return false,
            };
            let (a_b, b_b, out_b) = match (a_s.buffer(), b_s.buffer(), out_s.buffer()) {
                (
                    VulkanStorageBuffer::BF16(a),
                    VulkanStorageBuffer::BF16(b),
                    VulkanStorageBuffer::F32(o),
                ) => (a.clone(), b.clone(), o.clone()),
                _ => return false,
            };
            let tile_cols = self.coopmat_tiles_per_workgroup();
            if self
                .execute(move |cbb| {
                    candle_vulkan_kernels::call_gemm_coopmat_f32_out::<half::bf16>(
                        cbb, &kernels, source, name, &a_b, &b_b, &out_b, &params, 1, 16, 16,
                        tile_cols,
                    )
                    .map_err(|e| e.to_string())
                })
                .is_err()
            {
                return false;
            }
            match out_s.to_cpu_storage() {
                Ok(cpu) => match cpu.as_slice::<f32>() {
                    Ok(got) => got
                        .iter()
                        .enumerate()
                        .all(|(i, v)| (v - 16.0 * (i % 16) as f32).abs() < 0.05),
                    Err(_) => false,
                },
                Err(_) => false,
            }
        }
    }

    fn probe_coopmat_affine_f16(&self) -> bool {
        let a = vec![f16::from_f32(1.0); 256];
        let b = vec![f16::from_f32(0.0); 256];
        let bias: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32 * 0.5)).collect();
        let out = vec![f16::from_f32(0.0); 256];
        let (a_s, b_s, bias_s, out_s) = match (
            self.storage_from_cpu_storage(&crate::CpuStorage::F16(a)),
            self.storage_from_cpu_storage(&crate::CpuStorage::F16(b)),
            self.storage_from_cpu_storage(&crate::CpuStorage::F16(bias)),
            self.storage_from_cpu_storage(&crate::CpuStorage::F16(out)),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            _ => return false,
        };
        let (a_b, b_b, bias_b, out_b) =
            match (a_s.buffer(), b_s.buffer(), bias_s.buffer(), out_s.buffer()) {
                (
                    VulkanStorageBuffer::F16(a),
                    VulkanStorageBuffer::F16(b),
                    VulkanStorageBuffer::F16(c),
                    VulkanStorageBuffer::F16(d),
                ) => (a.clone(), b.clone(), c.clone(), d.clone()),
                _ => return false,
            };
        let params = candle_vulkan_kernels::push_constants::GemmParams {
            batch: 1,
            m: 16,
            n: 16,
            k: 16,
            rhs_transposed: 0,
            sk: 16,
            sn: 16,
        };
        let kernels = self.kernels();
        let tile_cols = self.coopmat_tiles_per_workgroup();
        if self
            .execute(move |cbb| {
                candle_vulkan_kernels::call_affine_coopmat_slang::<f16>(
                    cbb,
                    &kernels,
                    candle_vulkan_kernels::Source::AffineCoopMatF16,
                    candle_vulkan_kernels::KernelName::AffineCoopMatF16,
                    &a_b,
                    &b_b,
                    &bias_b,
                    &out_b,
                    &params,
                    1,
                    16,
                    16,
                    tile_cols,
                )
                .map_err(|e| e.to_string())
            })
            .is_err()
        {
            return false;
        }
        match out_s.to_cpu_storage() {
            Ok(cpu) => match cpu.as_slice::<f16>() {
                Ok(got) => got
                    .iter()
                    .enumerate()
                    .all(|(i, v)| (v.to_f32() - ((i % 16) as f32) * 0.5).abs() < 0.05),
                Err(_) => false,
            },
            Err(_) => false,
        }
    }

    fn probe_coopmat_affine_bf16(&self) -> bool {
        let a = vec![half::bf16::from_f32(1.0); 256];
        let b = vec![half::bf16::from_f32(0.0); 256];
        let bias: Vec<half::bf16> = (0..16)
            .map(|i| half::bf16::from_f32(i as f32 * 0.5))
            .collect();
        let out = vec![half::bf16::from_f32(0.0); 256];
        let (a_s, b_s, bias_s, out_s) = match (
            self.storage_from_cpu_storage(&crate::CpuStorage::BF16(a)),
            self.storage_from_cpu_storage(&crate::CpuStorage::BF16(b)),
            self.storage_from_cpu_storage(&crate::CpuStorage::BF16(bias)),
            self.storage_from_cpu_storage(&crate::CpuStorage::BF16(out)),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            _ => return false,
        };
        let (a_b, b_b, bias_b, out_b) =
            match (a_s.buffer(), b_s.buffer(), bias_s.buffer(), out_s.buffer()) {
                (
                    VulkanStorageBuffer::BF16(a),
                    VulkanStorageBuffer::BF16(b),
                    VulkanStorageBuffer::BF16(c),
                    VulkanStorageBuffer::BF16(d),
                ) => (a.clone(), b.clone(), c.clone(), d.clone()),
                _ => return false,
            };
        let params = candle_vulkan_kernels::push_constants::GemmParams {
            batch: 1,
            m: 16,
            n: 16,
            k: 16,
            rhs_transposed: 0,
            sk: 16,
            sn: 16,
        };
        let kernels = self.kernels();
        let tile_cols = self.coopmat_tiles_per_workgroup();
        let (source, name) = if self.inner.coopmat_conversions {
            (
                candle_vulkan_kernels::Source::AffineCoopMatBf16Conv,
                candle_vulkan_kernels::KernelName::AffineCoopMatBf16Conv,
            )
        } else {
            (
                candle_vulkan_kernels::Source::AffineCoopMatBf16,
                candle_vulkan_kernels::KernelName::AffineCoopMatBf16,
            )
        };
        if self
            .execute(move |cbb| {
                candle_vulkan_kernels::call_affine_coopmat_slang::<half::bf16>(
                    cbb, &kernels, source, name, &a_b, &b_b, &bias_b, &out_b, &params, 1, 16, 16,
                    tile_cols,
                )
                .map_err(|e| e.to_string())
            })
            .is_err()
        {
            return false;
        }
        match out_s.to_cpu_storage() {
            Ok(cpu) => match cpu.as_slice::<half::bf16>() {
                Ok(got) => got
                    .iter()
                    .enumerate()
                    .all(|(i, v)| (v.to_f32() - ((i % 16) as f32) * 0.5).abs() < 0.5),
                Err(_) => false,
            },
            Err(_) => false,
        }
    }
}

#[derive(Clone)]
pub enum VBuf {
    F16(BufferView<f16>),
    F32(BufferView<f32>),
    U32(BufferView<u32>),
}

impl VBuf {
    pub fn as_f32(&self) -> Option<&BufferView<f32>> {
        match self {
            Self::F32(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<&BufferView<u32>> {
        match self {
            Self::U32(b) => Some(b),
            _ => None,
        }
    }
}
