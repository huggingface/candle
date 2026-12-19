//! Backend-level graph capture/replay wrappers for the Vulkan backend.
//!
//! V9 exposes the `candle-vulkan-kernels` graph infrastructure through
//! [`VulkanGraph`], which owns the captured graph and keeps the
//! [`VulkanDevice`] alive for its duration. Model capture (V10) will build
//! the captured quantized decode plan on top of this API; V9 itself only
//! provides the plumbing and tests the runtime graph API directly.

pub use candle_vulkan_kernels::runtime::{
    Graph, GraphCaptureContext, GraphConfig, GraphParams, GraphReplay, GraphSyncMode,
};

use candle_vulkan_kernels::VulkanKernelError;

use super::VulkanDevice;
use crate::{Error, Result};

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
