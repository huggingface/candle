//! Shared captured-decode-graph state for the quantized Qwen3/Gemma3 greedy
//! decode paths (V10).
//!
//! The graph itself lives in `candle-core`'s Vulkan backend
//! (`candle::vulkan_backend::DecodeGraph`); this module holds the
//! model-specific capture signature/cache and the cached automatic
//! eligibility policy. Only the `vulkan` feature builds the real state;
//! other builds get an empty placeholder so the model structs keep their
//! derives.

#[cfg(feature = "vulkan")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "vulkan")]
use std::sync::Arc;

#[cfg(feature = "vulkan")]
use candle::vulkan_backend::{DecodeGraph, GraphParams, VulkanDevice};
use candle::DType;
#[cfg(feature = "vulkan")]
use candle::{Result, Tensor};

/// Per-slot activation arena size reserved when capturing a decode graph.
/// The decode forward's activations are bump-allocated once during capture;
/// this comfortably covers the quantized Qwen3-0.6B/4B and Gemma3-4B
/// activation working sets plus the single shared attention scratch buffer.
pub(crate) const DECODE_GRAPH_SLOT_REGION_BYTES: u64 = 64 * 1024 * 1024;

/// Default number of in-flight graph slots: two slots cover the
/// one-token-behind pipelined greedy loop and satisfy the graph runtime's
/// `2..=4` validation.
pub(crate) const DECODE_GRAPH_SLOTS: usize = 2;

/// Model family used for model-specific graph eligibility rules.
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeGraphModel {
    Qwen3,
    Gemma3,
}

/// Cached decode-graph eligibility and slot configuration for one
/// model/device. Computed once and stored in `DecodeGraphCache`.
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeGraphPolicy {
    pub(crate) enabled: bool,
    pub(crate) slots: usize,
}

#[cfg(feature = "vulkan")]
impl DecodeGraphPolicy {
    pub(crate) fn from_capabilities(
        model: DecodeGraphModel,
        graph_capable: bool,
        vendor_id: u32,
    ) -> Self {
        // On AMD Vulkan (RADV), capturing the Gemma3-4B decode graph leaves
        // the driver in a state where a later normal prefill intermittently
        // aborts with `ERROR_DEVICE_LOST` (RADV hard recovery, observed on
        // Mesa 26.3.2 / RAPHAEL_MENDOCINO after captured decode replays).
        // Gemma3 therefore keeps the non-graph decode path on AMD Vulkan;
        // NVIDIA devices capture and replay the graph. Qwen3 remains eligible
        // on both vendors when the device supports graph execution.
        let amd_gemma3 = matches!(model, DecodeGraphModel::Gemma3) && vendor_id == 0x1002;
        let enabled = graph_capable && !amd_gemma3;
        Self {
            enabled,
            slots: if enabled { DECODE_GRAPH_SLOTS } else { 0 },
        }
    }

    pub(crate) fn auto(device: &VulkanDevice, model: DecodeGraphModel) -> Self {
        Self::from_capabilities(
            model,
            device.supports_captured_decode_graphs(),
            device.adapter_vendor_id(),
        )
    }

    pub(crate) fn forced(enabled: bool, slots: usize) -> Self {
        Self {
            enabled,
            slots: if enabled { slots.clamp(2, 4) } else { 0 },
        }
    }
}

/// Bit 0 of `GraphParams::flags`: use `token_id` from the host-written
/// parameter block; clear means read the previous slot's persistent token
/// output buffer on the device (pipelined replay).
pub(crate) const TOKEN_FROM_PARAMS_FLAG: u32 = 1;

/// Model/shape/config identity of a captured decode graph; a mismatch
/// invalidates and re-captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeGraphSignature {
    pub gpu_id: usize,
    pub dtype: DType,
    pub max_kv_len: usize,
    pub max_positions: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub slots: usize,
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Default)]
pub(crate) struct DecodeGraphCache {
    pub(crate) graph: Option<Arc<DecodeGraphState>>,
    pub(crate) failed: Option<DecodeGraphSignature>,
    pub(crate) policy: Option<DecodeGraphPolicy>,
}

#[cfg(feature = "vulkan")]
impl std::fmt::Debug for DecodeGraphCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeGraphCache")
            .field("captured", &self.graph.is_some())
            .field("failed", &self.failed.is_some())
            .finish()
    }
}

#[cfg(feature = "vulkan")]
impl DecodeGraphCache {
    pub(crate) fn clear(&mut self) {
        self.graph = None;
        self.failed = None;
    }

    pub(crate) fn policy(
        &mut self,
        device: &VulkanDevice,
        model: DecodeGraphModel,
    ) -> DecodeGraphPolicy {
        if let Some(policy) = self.policy {
            return policy;
        }
        let policy = DecodeGraphPolicy::auto(device, model);
        self.policy = Some(policy);
        policy
    }

    pub(crate) fn set_policy_for_test(&mut self, enabled: bool, slots: usize) {
        self.policy = Some(DecodeGraphPolicy::forced(enabled, slots));
    }
}

#[cfg(not(feature = "vulkan"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct DecodeGraphCache;

#[cfg(feature = "vulkan")]
pub(crate) struct DecodeGraphState {
    pub(crate) graph: DecodeGraph,
    pub(crate) signature: DecodeGraphSignature,
    replays: AtomicU64,
}

#[cfg(feature = "vulkan")]
impl std::fmt::Debug for DecodeGraphState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeGraphState")
            .field("signature", &self.signature)
            .field("replays", &self.replays.load(Ordering::Relaxed))
            .field("graph", &self.graph)
            .finish()
    }
}

#[cfg(feature = "vulkan")]
impl DecodeGraphState {
    pub(crate) fn new(graph: DecodeGraph, signature: DecodeGraphSignature) -> Self {
        Self {
            graph,
            signature,
            replays: AtomicU64::new(0),
        }
    }

    pub(crate) fn slots(&self) -> usize {
        self.graph.slots()
    }

    pub(crate) fn next_slot(&self) -> usize {
        self.graph.next_slot()
    }

    pub(crate) fn token_slot_for_tensor(&self, tensor: &Tensor) -> Option<usize> {
        self.graph.token_slot_for_tensor(tensor)
    }

    pub(crate) fn replay(&self, params: &GraphParams) -> Result<Tensor> {
        let slot = self.graph.next_slot();
        let token = self.graph.replay(params)?;
        let replay = self.replays.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::debug!(
            "vulkan decode graph: replay #{replay} slot={slot} flags={} offset={} kv_len={}",
            params.flags,
            params.kv_offset,
            params.kv_seqlen
        );
        Ok(token)
    }

    pub(crate) fn replay_count(&self) -> u64 {
        self.replays.load(Ordering::Relaxed)
    }
}

/// Length of the shared f32 decode-attention scratch tensor for a graph:
/// `num_heads * ceil(max_len / chunk) * (2 + head_dim)`.
pub(crate) fn attention_scratch_len(num_heads: usize, head_dim: usize, max_len: usize) -> usize {
    candle_vulkan_scratch_len(num_heads, head_dim, max_len)
}

#[cfg(feature = "vulkan")]
fn candle_vulkan_scratch_len(num_heads: usize, head_dim: usize, max_len: usize) -> usize {
    candle::vulkan_backend::decode_attention_graph_scratch_len(num_heads, head_dim, max_len)
}

#[cfg(not(feature = "vulkan"))]
fn candle_vulkan_scratch_len(num_heads: usize, head_dim: usize, max_len: usize) -> usize {
    let max_chunks = max_len.div_ceil(128);
    num_heads * max_chunks * (2 + head_dim)
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::{DecodeGraphModel, DecodeGraphPolicy, DECODE_GRAPH_SLOTS};

    #[test]
    fn decode_graph_policy_auto_rules() {
        let nvidia = 0x10de;
        let amd = 0x1002;

        let qwen_nvidia =
            DecodeGraphPolicy::from_capabilities(DecodeGraphModel::Qwen3, true, nvidia);
        assert!(qwen_nvidia.enabled);
        assert_eq!(qwen_nvidia.slots, DECODE_GRAPH_SLOTS);

        let qwen_amd = DecodeGraphPolicy::from_capabilities(DecodeGraphModel::Qwen3, true, amd);
        assert!(qwen_amd.enabled);
        assert_eq!(qwen_amd.slots, DECODE_GRAPH_SLOTS);

        let gemma_nvidia =
            DecodeGraphPolicy::from_capabilities(DecodeGraphModel::Gemma3, true, nvidia);
        assert!(gemma_nvidia.enabled);
        assert_eq!(gemma_nvidia.slots, DECODE_GRAPH_SLOTS);

        let gemma_amd = DecodeGraphPolicy::from_capabilities(DecodeGraphModel::Gemma3, true, amd);
        assert!(!gemma_amd.enabled);
        assert_eq!(gemma_amd.slots, 0);

        let unsupported =
            DecodeGraphPolicy::from_capabilities(DecodeGraphModel::Qwen3, false, nvidia);
        assert!(!unsupported.enabled);
        assert_eq!(unsupported.slots, 0);
    }

    #[test]
    fn forced_policy_clamps_slots() {
        assert_eq!(
            DecodeGraphPolicy::forced(true, 1),
            DecodeGraphPolicy {
                enabled: true,
                slots: 2
            }
        );
        assert_eq!(
            DecodeGraphPolicy::forced(true, 9),
            DecodeGraphPolicy {
                enabled: true,
                slots: 4
            }
        );
        assert!(!DecodeGraphPolicy::forced(false, 4).enabled);
    }
}
