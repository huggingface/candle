//! Backend-level graph capture/replay wrappers for the Vulkan backend.
//!
//! V9 exposes the `candle-vulkan-kernels` graph infrastructure through
//! [`VulkanGraph`], which owns the captured graph and keeps the
//! [`VulkanDevice`] alive for its duration. V10 adds [`DecodeGraph`]: a
//! captured decode step with per-slot persistent token output buffers and
//! host-written [`GraphParams`] (token id, KV row/length, RoPE offset,
//! flags) plus helpers to capture the token-input and token-output nodes of
//! the quantized Qwen3/Gemma3 greedy decode path.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

pub use candle_vulkan_kernels::runtime::{
    Graph, GraphCaptureContext, GraphConfig, GraphParams, GraphReplay, GraphSyncMode,
    GRAPH_PARAM_BLOCK_BYTES,
};

use candle_vulkan_kernels::runtime::graph::capture_active;
use candle_vulkan_kernels::runtime::{buffer_usage, BufferView, GpuBuffer, GraphArenaLocation};
use candle_vulkan_kernels::VulkanKernelError;
use gpu_allocator::MemoryLocation;

use super::{VulkanDevice, VulkanStorage, VulkanStorageBuffer as CoreStorageBuffer};
use crate::op::BackpropOp;
use crate::storage::Storage;
use crate::tensor::from_storage;
use crate::{Error, Result, Tensor};

/// A captured, replayable Vulkan graph owned by a backend device.
pub struct VulkanGraph {
    graph: Graph,
    /// Keeps the backend device (and its Vulkan context/allocator) alive for
    /// the lifetime of the captured graph.
    _device: VulkanDevice,
}

impl VulkanGraph {
    /// Captures a graph on `device`. The recording closure is called once
    /// per slot with the device and its capture context.
    pub fn capture<F>(device: &VulkanDevice, config: GraphConfig, mut record: F) -> Result<Self>
    where
        F: FnMut(
            &VulkanDevice,
            &mut GraphCaptureContext<'_>,
        ) -> std::result::Result<(), VulkanKernelError>,
    {
        let (context, allocator) = device.graph_resources();
        let graph = Graph::capture(context, allocator, config, |capture| {
            record(device, capture)
        })
        .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        Ok(Self {
            graph,
            _device: device.clone(),
        })
    }

    /// The captured runtime graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Submits the next slot with `params` and returns a wait handle.
    pub fn replay(&self, params: &GraphParams) -> Result<GraphReplay<'_>> {
        self.graph
            .replay(params)
            .map_err(|e| Error::Vulkan(e.to_string().into()))
    }

    /// Replays and waits for completion synchronously.
    pub fn replay_sync(&self, params: &GraphParams) -> Result<()> {
        self.graph
            .replay_sync(params)
            .map_err(|e| Error::Vulkan(e.to_string().into()))
    }

    /// Waits for all in-flight slot submissions.
    pub fn wait_all(&self) -> Result<()> {
        self.graph
            .wait_all()
            .map_err(|e| Error::Vulkan(e.to_string().into()))
    }

    /// Marks the captured graph invalid.
    pub fn invalidate(&self) {
        self.graph.invalidate();
    }
}

/// Waits on one captured graph replay generation. Owned (holds an `Arc` to
/// the runtime graph) so it can be stored in [`PipedId`] until the host waits
/// for the sampled token.
pub(crate) struct GraphCompletion {
    graph: Arc<Graph>,
    slot: usize,
    generation: u64,
}

impl GraphCompletion {
    pub(crate) fn wait(self) -> Result<()> {
        self.graph
            .wait_slot(self.slot, self.generation)
            .map_err(|e| Error::Vulkan(e.to_string().into()))
    }
}

/// A persistent, host-visible one-element token buffer owned by one decode
/// graph slot. The captured graph computes the sampled token into it (via a
/// compute copy), the host reads it after waiting for the slot, and the next
/// slot's captured embedding consumes it directly on the device for pipelined
/// decoding.
#[derive(Clone)]
pub struct DecodeGraphTokenBuffer {
    pub(crate) buffer: Arc<GpuBuffer>,
}

impl std::fmt::Debug for DecodeGraphTokenBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeGraphTokenBuffer")
            .field("buffer", &self.buffer.buffer())
            .finish()
    }
}

impl DecodeGraphTokenBuffer {
    fn new(device: &VulkanDevice) -> Result<Self> {
        let buffer = GpuBuffer::new(
            device.allocator().clone(),
            4,
            buffer_usage(),
            MemoryLocation::CpuToGpu,
            "decode-graph-token",
        )
        .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        Ok(Self {
            buffer: Arc::new(buffer),
        })
    }

    pub(crate) fn view(&self) -> BufferView<u32> {
        BufferView::new(self.buffer.clone(), 0, 1)
    }

    /// A scalar `U32` tensor view backed by this persistent token buffer.
    pub fn tensor(&self, device: &VulkanDevice) -> Result<Tensor> {
        let storage = VulkanStorage::from_graph_token_buffer(device.clone(), self.buffer.clone());
        Ok(from_storage(
            Storage::Vulkan(storage),
            (),
            BackpropOp::none(),
            false,
        ))
    }

    /// Whether `tensor` is a (view of a) tensor backed by this token buffer.
    pub fn is_tensor(&self, tensor: &Tensor) -> bool {
        let (storage, _) = tensor.storage_and_layout();
        match &*storage {
            Storage::Vulkan(vulkan) => match vulkan.buffer() {
                CoreStorageBuffer::U32(view) => Arc::ptr_eq(&self.buffer, &view.buffer()),
                _ => false,
            },
            _ => false,
        }
    }
}

/// A captured quantized-model decode graph: `slots` pre-recorded command
/// buffers with per-slot activation arenas, descriptors, parameter blocks and
/// persistent sampled-token output buffers.
pub struct DecodeGraph {
    graph: Arc<Graph>,
    device: VulkanDevice,
    token_buffers: Vec<DecodeGraphTokenBuffer>,
    slots: usize,
    next_slot: AtomicUsize,
    replay_count: AtomicU64,
}

impl std::fmt::Debug for DecodeGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeGraph")
            .field("slots", &self.slots)
            .field("next_slot", &self.next_slot.load(Ordering::Relaxed))
            .field("replay_count", &self.replay_count.load(Ordering::Relaxed))
            .field("graph", &self.graph)
            .finish()
    }
}

impl DecodeGraph {
    /// Captures a decode graph. `record` is invoked once per slot with that
    /// slot's capture context, slot index and the per-slot token buffers
    /// (slot `s` reads the previous slot's output as its device-side token
    /// source when the host-token flag is clear). The device is synchronized
    /// before capture so previous pending work is drained; any synchronization
    /// requested from inside the callback fails the capture (and the caller
    /// falls back to the non-graph path).
    pub fn capture<F>(
        device: &VulkanDevice,
        slots: usize,
        slot_region_bytes: u64,
        mut record: F,
    ) -> Result<Self>
    where
        F: FnMut(
            &VulkanDevice,
            &mut GraphCaptureContext<'_>,
            usize,
            &[DecodeGraphTokenBuffer],
        ) -> Result<()>,
    {
        if !(2..=4).contains(&slots) {
            return Err(Error::Vulkan(
                format!("decode graph slots must be between 2 and 4, got {slots}").into(),
            ));
        }
        device.synchronize()?;
        let mut token_buffers = Vec::with_capacity(slots);
        for _ in 0..slots {
            token_buffers.push(DecodeGraphTokenBuffer::new(device)?);
        }
        let (context, allocator) = device.graph_resources();
        let config = GraphConfig {
            slots,
            slot_region_bytes,
            param_block_bytes: GRAPH_PARAM_BLOCK_BYTES,
            arena_chunk_bytes: 8 * 1024 * 1024,
            arena_location: GraphArenaLocation::Device,
            sync_mode: GraphSyncMode::Auto,
        };
        let mut callback_error: Option<Error> = None;
        let graph = Graph::capture(context, allocator, config, |capture| {
            let slot = capture.slot();
            capture.recorder().prior_submission_barrier();
            match record(device, capture, slot, &token_buffers) {
                Ok(()) => Ok(()),
                Err(error) => {
                    let message = error.to_string();
                    callback_error = Some(error);
                    Err(VulkanKernelError::Runtime(message))
                }
            }
        });
        match graph {
            Ok(graph) => Ok(Self {
                graph: Arc::new(graph),
                device: device.clone(),
                token_buffers,
                slots,
                next_slot: AtomicUsize::new(0),
                replay_count: AtomicU64::new(0),
            }),
            Err(error) => {
                Err(callback_error.unwrap_or_else(|| Error::Vulkan(error.to_string().into())))
            }
        }
    }

    /// Number of slots in the graph ring.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Index of the slot the next [`Self::replay`] will use.
    pub fn next_slot(&self) -> usize {
        self.next_slot.load(Ordering::Relaxed) % self.slots
    }

    /// Persistent token output buffer for `slot`.
    pub fn token_buffer(&self, slot: usize) -> Option<&DecodeGraphTokenBuffer> {
        self.token_buffers.get(slot)
    }

    /// Slot index whose persistent token buffer backs `tensor`, if any.
    pub fn token_slot_for_tensor(&self, tensor: &Tensor) -> Option<usize> {
        self.token_buffers
            .iter()
            .position(|buffer| buffer.is_tensor(tensor))
    }

    /// Number of replays submitted so far.
    pub fn replay_count(&self) -> u64 {
        self.replay_count.load(Ordering::Relaxed)
    }

    /// Submits the next slot with `params`, registers its sampled-token
    /// output for readback, and returns a scalar U32 tensor view backed by
    /// that slot's persistent token buffer.
    pub fn replay(&self, params: &GraphParams) -> Result<Tensor> {
        let expected = self.next_slot();
        let replay = self
            .graph
            .replay(params)
            .map_err(|e| Error::Vulkan(e.to_string().into()))?;
        let slot = replay.slot();
        let generation = replay.generation();
        drop(replay);
        if slot != expected {
            return Err(Error::Vulkan(
                format!("decode graph slot mismatch: expected {expected}, submitted {slot}").into(),
            ));
        }
        let completion = GraphCompletion {
            graph: self.graph.clone(),
            slot,
            generation,
        };
        let token = &self.token_buffers[slot];
        self.device
            .register_graph_output(&token.buffer, completion)?;
        self.next_slot
            .store((slot + 1) % self.slots, Ordering::Relaxed);
        self.replay_count.fetch_add(1, Ordering::Relaxed);
        token.tensor(&self.device)
    }

    /// Marks the underlying graph invalid.
    pub fn invalidate(&self) {
        self.graph.invalidate();
    }

    /// Waits for all in-flight slot submissions.
    pub fn wait_all(&self) -> Result<()> {
        self.graph
            .wait_all()
            .map_err(|e| Error::Vulkan(e.to_string().into()))
    }
}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        // Consume any unconsumed token output completions and wait for
        // in-flight slots before the graph's command buffers/descriptors and
        // the token buffers are destroyed.
        let _ = self.device.wait_graph_outputs();
        let _ = self.graph.wait_all();
    }
}

/// Elements of the f32 decode-attention scratch tensor for `num_heads`,
/// `head_dim`, and a cache capacity of `max_len` positions.
pub fn decode_attention_graph_scratch_len(
    num_heads: usize,
    head_dim: usize,
    max_len: usize,
) -> usize {
    let max_chunks = max_len.div_ceil(candle_vulkan_kernels::DECODE_ATTENTION_CHUNK);
    num_heads * max_chunks * (2 + head_dim)
}

/// Captures the token-input node: allocates a one-element `U32` activation
/// from the active capture arena and records the token-select compute shader,
/// which picks the host `token_id` or the previous slot's sampled token from
/// the slot's persistent token buffer according to the flags word.
pub fn capture_token_input(
    device: &VulkanDevice,
    capture: &mut GraphCaptureContext<'_>,
    token_source: &DecodeGraphTokenBuffer,
) -> Result<Tensor> {
    if !capture_active() {
        return Err(Error::Vulkan(
            "capture_token_input requires an active Vulkan graph capture".into(),
        ));
    }
    let storage = VulkanStorage::new(device, 1, crate::DType::U32)?;
    let out = match storage.buffer() {
        CoreStorageBuffer::U32(view) => view.clone(),
        _ => {
            return Err(Error::Vulkan(
                "capture_token_input: output storage is not U32".into(),
            ))
        }
    };
    let ctrl = capture
        .params_view::<u32>(0, 8)
        .map_err(|e| Error::Vulkan(e.to_string().into()))?;
    let src = token_source.view();
    let kernels = device.kernels();
    candle_vulkan_kernels::call_decode_token_select_slang(
        capture.recorder(),
        &kernels,
        &ctrl,
        &src,
        &out,
    )
    .map_err(|e| Error::Vulkan(e.to_string().into()))?;
    Ok(from_storage(
        Storage::Vulkan(storage),
        (1, 1),
        BackpropOp::none(),
        false,
    ))
}

/// Captures the token-output node: records a one-thread compute copy from
/// the sampled scalar `U32` tensor (`token_out`, an arena activation) into
/// `destination`'s persistent token buffer and a host-read barrier. A compute
/// copy is used instead of a transfer command so the captured command buffer
/// contains no transfers (matching the RADV Q6_K isolation workaround).
pub fn capture_output_token(
    device: &VulkanDevice,
    capture: &mut GraphCaptureContext<'_>,
    token_out: &Tensor,
    destination: &DecodeGraphTokenBuffer,
) -> Result<()> {
    if !capture_active() {
        return Err(Error::Vulkan(
            "capture_output_token requires an active Vulkan graph capture".into(),
        ));
    }
    if token_out.dtype() != crate::DType::U32 || token_out.elem_count() != 1 {
        return Err(Error::Vulkan(
            "capture_output_token: sampled token must be a scalar U32 tensor".into(),
        ));
    }
    let (storage, layout) = token_out.storage_and_layout();
    let src = match &*storage {
        Storage::Vulkan(vulkan) => match vulkan.buffer() {
            CoreStorageBuffer::U32(view) if view.len() == 1 && layout.start_offset() == 0 => {
                view.clone()
            }
            _ => {
                return Err(Error::Vulkan(
                    "capture_output_token: unsupported sampled token storage".into(),
                ))
            }
        },
        _ => {
            return Err(Error::Vulkan(
                "capture_output_token: sampled token is not on Vulkan".into(),
            ))
        }
    };
    let ctrl = capture
        .params_view::<u32>(0, 8)
        .map_err(|e| Error::Vulkan(e.to_string().into()))?;
    let dst = destination.view();
    let kernels = device.kernels();
    candle_vulkan_kernels::call_copy_token_u32_slang(
        capture.recorder(),
        &kernels,
        &ctrl,
        &src,
        &dst,
    )
    .map_err(|e| Error::Vulkan(e.to_string().into()))?;
    capture.recorder().retain_buffer(destination.buffer.clone());
    capture.recorder().host_read_barrier();
    Ok(())
}
