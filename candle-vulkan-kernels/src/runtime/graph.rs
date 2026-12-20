//! Recorded graph capture/replay infrastructure for compute workloads.
//!
//! V9 provides the reusable plumbing for a captured graph: a persistent
//! activation arena with stable offsets, a per-slot mapped parameter block
//! (`GraphParams`), persistent descriptor memory (descriptor buffers when
//! `VK_EXT_descriptor_buffer` is available, classic descriptor pools
//! otherwise), one recorded primary command buffer per slot (recorded
//! without `ONE_TIME_SUBMIT`), and per-slot fence or timeline-semaphore
//! completion synchronization.
//!
//! Replaying a graph waits for the chosen slot, writes the slot's parameter
//! block, and submits the already-recorded command buffer with no host
//! recording, descriptor allocation, or GPU allocation. Model capture
//! (moving token/KV/RoPE parameters from push constants into `GraphParams`)
//! is layered on this infrastructure later (V10).

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;

use crate::err::VulkanKernelError;

use super::allocator::GpuAllocator;
use super::buffer::{buffer_usage, BufferView, GpuBuffer};
use super::command::{CommandRecorder, RecordStats};
use super::context::VulkanContext;
use super::descriptor::{
    write_buffer_descriptors, DescriptorBinding, DescriptorKey, DescriptorSetLayout,
    DescriptorSetRef,
};
use super::descriptor_buffer::DescriptorBufferDevice;
use super::fx::FxBuildHasher;
use super::vk_ok;

/// Default size of the per-slot parameter storage buffer. `GraphParams`
/// occupies the first bytes; V10 can grow the struct into the remaining
/// space without changing the slot layout.
pub const GRAPH_PARAM_BLOCK_BYTES: u64 = 256;

/// Minimum and maximum supported slot-ring sizes.
const MIN_GRAPH_SLOTS: usize = 2;
const MAX_GRAPH_SLOTS: usize = 4;
/// Default bytes reserved for each slot's activation arena region.
const DEFAULT_SLOT_REGION_BYTES: u64 = 1024 * 1024;
/// Default growth granularity of the backing activation arena.
const DEFAULT_ARENA_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Alignment used for slot activation regions carved from the arena.
const GRAPH_REGION_ALIGNMENT: u64 = 256;
/// Descriptor-buffer slab chunk size for a captured slot.
const GRAPH_DESCRIPTOR_CHUNK_BYTES: vk::DeviceSize = 64 * 1024;
/// Classic descriptor-pool capacity per pool created for a captured slot.
const CLASSIC_POOL_MAX_SETS: u32 = 256;
const CLASSIC_POOL_STORAGE_BUFFERS: u32 = 4096;
/// Host wait timeout for an individual replay slot.
const GRAPH_WAIT_TIMEOUT_NS: u64 = 60_000_000_000;

thread_local! {
    /// Active capture context while [`Graph::capture`] invokes its recording
    /// closure on this thread. Used by backend storage allocation and
    /// `VulkanDevice::execute` to route generic tensor ops into the current
    /// slot's arena and command buffer.
    static ACTIVE_CAPTURE: Cell<*mut GraphCaptureContext<'static>> =
        const { Cell::new(std::ptr::null_mut()) };
    static CAPTURE_BUSY: Cell<bool> = const { Cell::new(false) };
}

struct ActiveCaptureGuard {
    previous: *mut GraphCaptureContext<'static>,
}

impl ActiveCaptureGuard {
    fn install(context: &mut GraphCaptureContext<'_>) -> Self {
        let pointer =
            (context as *mut GraphCaptureContext<'_>).cast::<GraphCaptureContext<'static>>();
        let previous = ACTIVE_CAPTURE.with(|cell| cell.replace(pointer));
        CAPTURE_BUSY.with(|busy| busy.set(false));
        Self { previous }
    }
}

impl Drop for ActiveCaptureGuard {
    fn drop(&mut self) {
        ACTIVE_CAPTURE.with(|cell| cell.set(self.previous));
        CAPTURE_BUSY.with(|busy| busy.set(false));
    }
}

/// Whether a graph capture is currently being recorded on this thread.
pub fn capture_active() -> bool {
    ACTIVE_CAPTURE.with(|cell| !cell.get().is_null())
}

/// Allocates `size` bytes aligned to `alignment` from the active capture
/// slot's activation region. Returns `None` when no graph capture is active.
pub fn capture_alloc_bytes(
    size: u64,
    alignment: u64,
) -> Option<Result<BufferView<u8>, VulkanKernelError>> {
    let pointer = ACTIVE_CAPTURE.with(|cell| cell.get());
    if pointer.is_null() {
        return None;
    }
    let capture = unsafe { &mut *pointer };
    let size = size.max(1);
    Some(
        capture
            .arena
            .allocate(size, alignment.max(1))
            .map(|slice| BufferView::new(slice.buffer().clone(), slice.offset(), size as usize)),
    )
}

pub type GraphEncode = Box<dyn FnOnce(&mut CommandRecorder<'_>) -> Result<(), String> + Send>;

/// Runs a deferred kernel encoder immediately against the active capture
/// recorder. Returns `None` when no graph capture is active.
pub fn capture_execute_encoder(encode: GraphEncode) -> Option<Result<(), String>> {
    let pointer = ACTIVE_CAPTURE.with(|cell| cell.get());
    if pointer.is_null() {
        return None;
    }
    if CAPTURE_BUSY.with(|busy| busy.replace(true)) {
        return Some(Err("nested graph capture execute".into()));
    }
    struct BusyGuard;
    impl Drop for BusyGuard {
        fn drop(&mut self) {
            CAPTURE_BUSY.with(|busy| busy.set(false));
        }
    }
    let _guard = BusyGuard;
    let capture = unsafe { &mut *pointer };
    Some(encode(capture.recorder()))
}

/// Typed view into the active capture slot's parameter block.
pub fn capture_params_view_u32(
    offset: u64,
    len: usize,
) -> Option<Result<BufferView<u32>, VulkanKernelError>> {
    let pointer = ACTIVE_CAPTURE.with(|cell| cell.get());
    if pointer.is_null() {
        return None;
    }
    let capture = unsafe { &mut *pointer };
    Some(capture.params_view::<u32>(offset, len))
}

/// Records a full compute/transfer memory barrier in the active capture
/// command buffer. Used where the non-captured path isolates a dispatch by
/// synchronizing (`VulkanDevice::synchronize` cannot wait inside capture).
pub fn capture_record_barrier() -> Option<Result<(), VulkanKernelError>> {
    let pointer = ACTIVE_CAPTURE.with(|cell| cell.get());
    if pointer.is_null() {
        return None;
    }
    let capture = unsafe { &mut *pointer };
    capture.recorder().barrier_all();
    Some(Ok(()))
}

/// Host-written dynamic parameters for a captured graph.
///
/// The block is stored in a per-slot, host-visible storage buffer bound as
/// descriptor binding 0 by kernels that consume it. `Graph::replay` writes
/// the struct, flushes the mapped range when the memory is not coherent,
/// and the captured command buffer starts with a `HOST_WRITE` ->
/// shader/transfer barrier so the new values are visible to the replay.
///
/// `scalar0`/`scalar1` are generic V9 test parameters; `token_id`,
/// `kv_offset`, `kv_seqlen`, `rope_offset` and `flags` are the fields the
/// V10 model graph will consume. The struct is 32 bytes with no implicit
/// padding (the buffer itself is `GRAPH_PARAM_BLOCK_BYTES` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GraphParams {
    /// Generic scalar parameter 0 (V9 tests).
    pub scalar0: f32,
    /// Generic scalar parameter 1 (V9 tests).
    pub scalar1: f32,
    /// Token id (V10 decode).
    pub token_id: u32,
    /// KV cache base/row offset (V10 decode).
    pub kv_offset: u32,
    /// KV sequence length (V10 decode).
    pub kv_seqlen: u32,
    /// RoPE position offset (V10 decode).
    pub rope_offset: u32,
    /// Sampling/control flags (V10 decode).
    pub flags: u32,
    /// Reserved for future V10 fields.
    pub reserved: u32,
}

impl GraphParams {
    /// Size of the host-written parameter struct in bytes.
    pub const SIZE: usize = std::mem::size_of::<Self>();
    /// Size of the struct as a `u64`.
    pub const SIZE_U64: u64 = Self::SIZE as u64;

    /// View the struct as raw bytes for writing into the mapped slot buffer.
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

const _: () = assert!(GraphParams::SIZE == 32);

/// Memory location for activation arena chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphArenaLocation {
    /// Device-local memory (`MemoryLocation::GpuOnly`) for real workloads.
    #[default]
    Device,
    /// Host-visible memory (`MemoryLocation::CpuToGpu`) for tests/readback.
    Host,
}

impl GraphArenaLocation {
    fn memory_location(self) -> MemoryLocation {
        match self {
            Self::Device => MemoryLocation::GpuOnly,
            Self::Host => MemoryLocation::CpuToGpu,
        }
    }
}

/// Completion synchronization strategy for a captured graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphSyncMode {
    /// Use timeline semaphores when the device supports them, otherwise
    /// per-slot fences.
    #[default]
    Auto,
    /// Per-slot `VkFence` completion.
    Fences,
    /// Per-slot timeline semaphore (`VK_KHR_timeline_semaphore`/Vulkan 1.2
    /// core feature). Requesting this on an unsupported device is an error.
    Timeline,
}

/// Configuration for capturing a graph.
#[derive(Clone, Debug)]
pub struct GraphConfig {
    /// Number of in-flight slots (2-4). Each slot records its own command
    /// buffer and owns its own activation region, descriptor region, and
    /// parameter buffer.
    pub slots: usize,
    /// Bytes reserved in the activation arena for each slot.
    pub slot_region_bytes: u64,
    /// Size of each slot's host-visible parameter buffer. Must be at least
    /// `GraphParams::SIZE_U64`.
    pub param_block_bytes: u64,
    /// Growth granularity of the backing activation arena.
    pub arena_chunk_bytes: u64,
    /// Memory location for activation arena chunks.
    pub arena_location: GraphArenaLocation,
    /// Completion synchronization strategy.
    pub sync_mode: GraphSyncMode,
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            slots: MIN_GRAPH_SLOTS,
            slot_region_bytes: DEFAULT_SLOT_REGION_BYTES,
            param_block_bytes: GRAPH_PARAM_BLOCK_BYTES,
            arena_chunk_bytes: DEFAULT_ARENA_CHUNK_BYTES,
            arena_location: GraphArenaLocation::Device,
            sync_mode: GraphSyncMode::Auto,
        }
    }
}

impl GraphConfig {
    fn validate(&self) -> Result<(), VulkanKernelError> {
        if !(MIN_GRAPH_SLOTS..=MAX_GRAPH_SLOTS).contains(&self.slots) {
            return Err(VulkanKernelError::Runtime(format!(
                "graph slot count must be between {MIN_GRAPH_SLOTS} and {MAX_GRAPH_SLOTS}, got {}",
                self.slots
            )));
        }
        if self.slot_region_bytes == 0 {
            return Err(VulkanKernelError::Runtime(
                "graph slot_region_bytes must be greater than zero".into(),
            ));
        }
        if self.param_block_bytes < GraphParams::SIZE_U64 {
            return Err(VulkanKernelError::Runtime(format!(
                "graph param_block_bytes ({}) must be at least GraphParams size ({})",
                self.param_block_bytes,
                GraphParams::SIZE
            )));
        }
        if self.arena_chunk_bytes == 0 {
            return Err(VulkanKernelError::Runtime(
                "graph arena_chunk_bytes must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

#[inline]
fn align_up(value: u64, alignment: u64) -> Result<u64, VulkanKernelError> {
    if alignment <= 1 {
        return Ok(value);
    }
    if !alignment.is_power_of_two() {
        return Err(VulkanKernelError::Runtime(format!(
            "graph arena alignment must be a power of two, got {alignment}"
        )));
    }
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or_else(|| VulkanKernelError::Runtime("graph arena alignment overflow".into()))
}

/// A stable slice of a graph-owned GPU buffer. The backing allocation is
/// never resized or freed while the graph (or arena) is alive.
#[derive(Clone)]
pub struct GraphBuffer {
    buffer: Arc<GpuBuffer>,
    offset: u64,
    size: u64,
}

impl std::fmt::Debug for GraphBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphBuffer")
            .field("buffer", &self.buffer.buffer())
            .field("offset", &self.offset)
            .field("size", &self.size)
            .finish()
    }
}

impl GraphBuffer {
    /// The underlying `GpuBuffer`.
    pub fn buffer(&self) -> &Arc<GpuBuffer> {
        &self.buffer
    }

    /// Byte offset of this slice within the underlying buffer.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Byte size of this slice.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Build a typed `BufferView<T>` over this slice, validating alignment
    /// and that the slice size is a multiple of `size_of::<T>()`.
    pub fn view<T>(&self) -> Result<BufferView<T>, VulkanKernelError> {
        let elem_size = std::mem::size_of::<T>() as u64;
        let align = std::mem::align_of::<T>() as u64;
        if elem_size == 0 {
            return Err(VulkanKernelError::Runtime(
                "cannot create a view of a zero-sized type".into(),
            ));
        }
        if !self.offset.is_multiple_of(align) || !self.size.is_multiple_of(elem_size) {
            return Err(VulkanKernelError::Runtime(format!(
                "graph buffer slice (offset {offset}, size {size}) is not aligned for {ty}",
                offset = self.offset,
                size = self.size,
                ty = std::any::type_name::<T>()
            )));
        }
        Ok(BufferView::new(
            self.buffer.clone(),
            self.offset,
            (self.size / elem_size) as usize,
        ))
    }
}

struct GraphArenaState {
    chunks: Vec<Arc<GpuBuffer>>,
    current: usize,
    offset: u64,
    used_bytes: u64,
    allocations: u64,
}

/// Growable bump/suballocating GPU buffer arena used for captured
/// activations. Allocations return stable slices of immutable-in-size chunk
/// buffers; nothing is freed until the arena (and graph) is dropped, so
/// replay never calls `gpu-allocator`.
pub struct GraphArena {
    allocator: Arc<GpuAllocator>,
    chunk_bytes: u64,
    location: GraphArenaLocation,
    state: Mutex<GraphArenaState>,
}

impl GraphArena {
    /// Creates an empty arena that grows in chunks of at least `chunk_bytes`.
    pub fn new(
        allocator: Arc<GpuAllocator>,
        chunk_bytes: u64,
        location: GraphArenaLocation,
    ) -> Result<Self, VulkanKernelError> {
        if chunk_bytes == 0 {
            return Err(VulkanKernelError::Runtime(
                "graph arena chunk_bytes must be non-zero".into(),
            ));
        }
        Ok(Self {
            allocator,
            chunk_bytes,
            location,
            state: Mutex::new(GraphArenaState {
                chunks: Vec::new(),
                current: 0,
                offset: 0,
                used_bytes: 0,
                allocations: 0,
            }),
        })
    }

    /// Allocates `size` bytes aligned to `alignment`, returning a stable
    /// slice. Allocates a new chunk only when the current chunk lacks room;
    /// existing slices never move.
    pub fn allocate(&self, size: u64, alignment: u64) -> Result<GraphBuffer, VulkanKernelError> {
        let size = size.max(1);
        let alignment = alignment.max(1);
        if !alignment.is_power_of_two() {
            return Err(VulkanKernelError::Runtime(format!(
                "graph arena alignment must be a power of two, got {alignment}"
            )));
        }
        let mut state = self
            .state
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(format!("graph arena lock: {e}")))?;
        if !state.chunks.is_empty() {
            let chunk = state.chunks[state.current].clone();
            let start = align_up(state.offset, alignment)?;
            if let Some(end) = start.checked_add(size) {
                if end <= chunk.size() {
                    state.offset = end;
                    state.used_bytes = state.used_bytes.saturating_add(size);
                    state.allocations = state.allocations.saturating_add(1);
                    return Ok(GraphBuffer {
                        buffer: chunk,
                        offset: start,
                        size,
                    });
                }
            }
        }
        let chunk_size = align_up(self.chunk_bytes.max(size), alignment)?;
        let buffer = Arc::new(GpuBuffer::new(
            self.allocator.clone(),
            chunk_size,
            buffer_usage(),
            self.location.memory_location(),
            "graph-arena",
        )?);
        let chunk_size = buffer.size();
        let start = 0u64;
        if size > chunk_size {
            return Err(VulkanKernelError::Runtime(format!(
                "graph arena chunk of {chunk_size} bytes cannot hold allocation of {size} bytes"
            )));
        }
        state.chunks.push(buffer.clone());
        state.current = state.chunks.len() - 1;
        state.offset = start + size;
        state.used_bytes = state.used_bytes.saturating_add(size);
        state.allocations = state.allocations.saturating_add(1);
        Ok(GraphBuffer {
            buffer,
            offset: start,
            size,
        })
    }

    /// Number of backing chunk buffers allocated so far.
    pub fn chunk_count(&self) -> usize {
        self.state
            .lock()
            .map(|state| state.chunks.len())
            .unwrap_or(0)
    }

    /// Total bytes allocated in backing chunks.
    pub fn capacity_bytes(&self) -> u64 {
        self.state
            .lock()
            .map(|state| state.chunks.iter().map(|chunk| chunk.size()).sum())
            .unwrap_or(0)
    }

    /// Sum of requested allocation sizes.
    pub fn used_bytes(&self) -> u64 {
        self.state.lock().map(|state| state.used_bytes).unwrap_or(0)
    }

    /// Total number of allocation calls.
    pub fn allocation_count(&self) -> u64 {
        self.state
            .lock()
            .map(|state| state.allocations)
            .unwrap_or(0)
    }
}

/// Bump suballocator for one slot's activation region carved from the
/// shared [`GraphArena`]. Allocations are deterministic for a fixed
/// allocation sequence and never move or free until the graph is dropped.
pub struct GraphArenaRegion {
    buffer: Arc<GpuBuffer>,
    base_offset: u64,
    size: u64,
    cursor: u64,
    allocations: u64,
}

impl GraphArenaRegion {
    /// Creates a region over `region` (obtained from `GraphArena::allocate`).
    pub fn new(region: GraphBuffer) -> Self {
        Self {
            buffer: region.buffer,
            base_offset: region.offset,
            size: region.size,
            cursor: 0,
            allocations: 0,
        }
    }

    /// Allocates `size` bytes aligned to `alignment` within the region.
    pub fn allocate(
        &mut self,
        size: u64,
        alignment: u64,
    ) -> Result<GraphBuffer, VulkanKernelError> {
        let size = size.max(1);
        let alignment = alignment.max(1);
        if !alignment.is_power_of_two() {
            return Err(VulkanKernelError::Runtime(format!(
                "graph region alignment must be a power of two, got {alignment}"
            )));
        }
        let start = align_up(self.base_offset + self.cursor, alignment)?;
        let end = start.checked_add(size).ok_or_else(|| {
            VulkanKernelError::Runtime("graph activation region size overflow".into())
        })?;
        let limit = self.base_offset + self.size;
        if end > limit {
            return Err(VulkanKernelError::Runtime(format!(
                "graph activation region exhausted: needed {size} bytes aligned to {alignment} at offset {start}, region capacity {} bytes (used {})",
                self.size, self.cursor
            )));
        }
        self.cursor = end - self.base_offset;
        self.allocations = self.allocations.saturating_add(1);
        Ok(GraphBuffer {
            buffer: self.buffer.clone(),
            offset: start,
            size,
        })
    }

    /// Region capacity in bytes.
    pub fn capacity_bytes(&self) -> u64 {
        self.size
    }

    /// Bytes consumed so far in the region.
    pub fn used_bytes(&self) -> u64 {
        self.cursor
    }

    /// Number of allocations made in the region.
    pub fn allocation_count(&self) -> u64 {
        self.allocations
    }
}

struct DescriptorBufferChunk {
    buffer: GpuBuffer,
    address: vk::DeviceAddress,
    size: vk::DeviceSize,
}

struct DescriptorBufferBacking {
    device: DescriptorBufferDevice,
    chunks: Vec<DescriptorBufferChunk>,
    current: usize,
    offset: vk::DeviceSize,
}

struct ClassicDescriptorBacking {
    device: ash::Device,
    pools: Vec<vk::DescriptorPool>,
    pools_created: u64,
}

enum DescriptorBacking {
    Buffer(DescriptorBufferBacking),
    Classic(Box<ClassicDescriptorBacking>),
}

struct DescriptorRegionState {
    backing: DescriptorBacking,
    cache: HashMap<DescriptorKey, DescriptorSetRef, FxBuildHasher>,
    sets_allocated: u64,
    cache_hits: u64,
}

/// Statistics for a captured slot's persistent descriptor region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphDescriptorStats {
    /// Whether the region lives in `VK_EXT_descriptor_buffer` memory.
    pub descriptor_buffer: bool,
    /// Number of descriptor sets written into the region.
    pub sets_allocated: u64,
    /// Number of descriptor-set cache hits during capture.
    pub cache_hits: u64,
    /// Number of backing descriptor-buffer chunks (or classic pools).
    pub chunks: u64,
}

/// Persistent descriptor memory owned by one graph slot. Never reset while
/// the graph is alive: captured command buffers reference its descriptor
/// buffer addresses/offsets or classic descriptor sets forever.
pub(crate) struct GraphDescriptorRegion {
    allocator: Arc<GpuAllocator>,
    state: Mutex<DescriptorRegionState>,
}

impl GraphDescriptorRegion {
    pub(crate) fn new(
        device: &ash::Device,
        descriptor_buffer: Option<DescriptorBufferDevice>,
        allocator: Arc<GpuAllocator>,
    ) -> Self {
        let backing = match descriptor_buffer {
            Some(device) => DescriptorBacking::Buffer(DescriptorBufferBacking {
                device,
                chunks: Vec::new(),
                current: 0,
                offset: 0,
            }),
            None => DescriptorBacking::Classic(Box::new(ClassicDescriptorBacking {
                device: device.clone(),
                pools: Vec::new(),
                pools_created: 0,
            })),
        };
        Self {
            allocator,
            state: Mutex::new(DescriptorRegionState {
                backing,
                cache: HashMap::with_hasher(FxBuildHasher),
                sets_allocated: 0,
                cache_hits: 0,
            }),
        }
    }

    pub(crate) fn allocate(
        &self,
        layout: &DescriptorSetLayout,
        buffers: &[DescriptorBinding<'_>],
    ) -> Result<DescriptorSetRef, VulkanKernelError> {
        let key = DescriptorKey::new(layout.handle(), buffers);
        let mut state = self
            .state
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(format!("graph descriptor lock: {e}")))?;
        if let Some(key) = key {
            let hit = state.cache.get(&key).copied();
            if let Some(set) = hit {
                state.cache_hits = state.cache_hits.saturating_add(1);
                return Ok(set);
            }
        }
        let set = match &mut state.backing {
            DescriptorBacking::Buffer(backing) => {
                let db_layout = layout.descriptor_buffer_layout().ok_or_else(|| {
                    VulkanKernelError::Runtime(
                        "descriptor set layout lacks descriptor buffer metadata".into(),
                    )
                })?;
                allocate_descriptor_buffer_set(backing, &self.allocator, db_layout, buffers)?
            }
            DescriptorBacking::Classic(backing) => {
                allocate_classic_descriptor_set(backing, layout.handle(), buffers)?
            }
        };
        state.sets_allocated = state.sets_allocated.saturating_add(1);
        if let Some(key) = key {
            state.cache.insert(key, set);
        }
        Ok(set)
    }

    pub(crate) fn stats(&self) -> Result<GraphDescriptorStats, VulkanKernelError> {
        let state = self
            .state
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(format!("graph descriptor lock: {e}")))?;
        let (descriptor_buffer, chunks) = match &state.backing {
            DescriptorBacking::Buffer(backing) => (true, backing.chunks.len() as u64),
            DescriptorBacking::Classic(backing) => (false, backing.pools_created),
        };
        Ok(GraphDescriptorStats {
            descriptor_buffer,
            sets_allocated: state.sets_allocated,
            cache_hits: state.cache_hits,
            chunks,
        })
    }
}

impl Drop for GraphDescriptorRegion {
    fn drop(&mut self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if let DescriptorBacking::Classic(backing) = &mut state.backing {
            for pool in backing.pools.drain(..) {
                unsafe { backing.device.destroy_descriptor_pool(pool, None) };
            }
        }
    }
}

fn create_descriptor_buffer_chunk(
    allocator: &Arc<GpuAllocator>,
    size: vk::DeviceSize,
) -> Result<DescriptorBufferChunk, VulkanKernelError> {
    let buffer = GpuBuffer::new(
        allocator.clone(),
        size,
        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
        MemoryLocation::CpuToGpu,
        "graph-descriptor-buffer",
    )?;
    let address = buffer.device_address().ok_or_else(|| {
        VulkanKernelError::Runtime("graph descriptor buffer has no device address".into())
    })?;
    let size = buffer.size();
    Ok(DescriptorBufferChunk {
        buffer,
        address,
        size,
    })
}

fn allocate_descriptor_buffer_set(
    backing: &mut DescriptorBufferBacking,
    allocator: &Arc<GpuAllocator>,
    layout: &super::descriptor::DescriptorBufferLayout,
    buffers: &[DescriptorBinding<'_>],
) -> Result<DescriptorSetRef, VulkanKernelError> {
    let device = &backing.device;
    let descriptor_size = device.storage_buffer_size();
    if descriptor_size == 0 {
        return Err(VulkanKernelError::Runtime(
            "descriptor buffer storage descriptor size is zero".into(),
        ));
    }
    let alignment = device.alignment();
    let set_size = layout.size();
    let chunk_size = align_up(set_size.max(1), alignment)?;
    let chunk_size = chunk_size.max(GRAPH_DESCRIPTOR_CHUNK_BYTES);
    let mut start = align_up(backing.offset, alignment)?;
    loop {
        if backing.chunks.is_empty() {
            let chunk = create_descriptor_buffer_chunk(allocator, chunk_size)?;
            backing.chunks.push(chunk);
            backing.current = 0;
            backing.offset = 0;
            start = 0;
        }
        let current = backing.current;
        let (address, current_size) = {
            let chunk = &backing.chunks[current];
            (chunk.address, chunk.size)
        };
        if start.saturating_add(set_size) > current_size {
            backing.current += 1;
            if backing.current >= backing.chunks.len() {
                let chunk = create_descriptor_buffer_chunk(allocator, chunk_size)?;
                backing.chunks.push(chunk);
            }
            backing.offset = 0;
            start = 0;
            continue;
        }
        for (binding, buffer, offset, range) in buffers {
            let binding_offset = layout.binding_offset(*binding).ok_or_else(|| {
                VulkanKernelError::Runtime(format!(
                    "missing descriptor buffer binding offset for binding {binding}"
                ))
            })?;
            let address = buffer.device_address().ok_or_else(|| {
                VulkanKernelError::Runtime(
                    "graph-bound buffer was not created with a device address".into(),
                )
            })?;
            let dst_offset = start + binding_offset;
            let dst = backing.chunks[current]
                .buffer
                .mapped_mut_ptr(dst_offset, descriptor_size)?;
            let dst = unsafe { std::slice::from_raw_parts_mut(dst, descriptor_size as usize) };
            device.write_storage_buffer_descriptor(dst, address + *offset, *range);
        }
        backing.offset = start + set_size;
        return Ok(DescriptorSetRef::Buffer {
            address,
            offset: start,
        });
    }
}

fn create_classic_pool(backing: &mut ClassicDescriptorBacking) -> Result<(), VulkanKernelError> {
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(CLASSIC_POOL_STORAGE_BUFFERS)];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(CLASSIC_POOL_MAX_SETS)
        .pool_sizes(&sizes);
    let pool = vk_ok(unsafe { backing.device.create_descriptor_pool(&info, None) })?;
    backing.pools.push(pool);
    backing.pools_created = backing.pools_created.saturating_add(1);
    Ok(())
}

fn allocate_classic_descriptor_set(
    backing: &mut ClassicDescriptorBacking,
    layout: vk::DescriptorSetLayout,
    buffers: &[DescriptorBinding<'_>],
) -> Result<DescriptorSetRef, VulkanKernelError> {
    let layouts = [layout];
    loop {
        let pool = match backing.pools.last().copied() {
            Some(pool) => pool,
            None => {
                create_classic_pool(backing)?;
                backing.pools[0]
            }
        };
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        match unsafe { backing.device.allocate_descriptor_sets(&info) } {
            Ok(sets) => {
                let set = sets[0];
                write_buffer_descriptors(&backing.device, set, buffers)?;
                return Ok(DescriptorSetRef::Classic(set));
            }
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY) | Err(vk::Result::ERROR_FRAGMENTED_POOL) => {
                create_classic_pool(backing)?;
            }
            Err(e) => {
                return Err(VulkanKernelError::Runtime(format!(
                    "graph classic descriptor set allocation: {e:?}"
                )))
            }
        }
    }
}

enum SlotSync {
    Fence {
        fence: vk::Fence,
    },
    Timeline {
        semaphore: vk::Semaphore,
        value: u64,
    },
}

unsafe fn destroy_slot_sync(device: &ash::Device, sync: &SlotSync) {
    match sync {
        SlotSync::Fence { fence } if *fence != vk::Fence::null() => {
            device.destroy_fence(*fence, None);
        }
        SlotSync::Timeline { semaphore, .. } if *semaphore != vk::Semaphore::null() => {
            device.destroy_semaphore(*semaphore, None);
        }
        _ => {}
    }
}

struct GraphSlot {
    device: ash::Device,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    activations: GraphArenaRegion,
    descriptors: Arc<GraphDescriptorRegion>,
    params: Arc<GpuBuffer>,
    keepalive: Vec<Arc<GpuBuffer>>,
    sync: SlotSync,
    generation: u64,
    in_flight: bool,
    record_stats: RecordStats,
}

impl Drop for GraphSlot {
    fn drop(&mut self) {
        unsafe {
            if self.command_pool != vk::CommandPool::null() {
                self.device.destroy_command_pool(self.command_pool, None);
                self.command_pool = vk::CommandPool::null();
            }
            destroy_slot_sync(&self.device, &self.sync);
        }
    }
}

impl GraphSlot {
    fn create(
        context: &VulkanContext,
        allocator: Arc<GpuAllocator>,
        arena: &GraphArena,
        config: &GraphConfig,
        sync_mode: GraphSyncMode,
    ) -> Result<Self, VulkanKernelError> {
        let region = arena.allocate(config.slot_region_bytes, GRAPH_REGION_ALIGNMENT)?;
        let activations = GraphArenaRegion::new(region);
        let params = Arc::new(GpuBuffer::new(
            allocator.clone(),
            config.param_block_bytes,
            buffer_usage(),
            MemoryLocation::CpuToGpu,
            "graph-params",
        )?);
        params.write_mapped(0, &[0u8; GraphParams::SIZE])?;
        params.flush_mapped_range(0, GraphParams::SIZE_U64)?;
        let descriptors = Arc::new(GraphDescriptorRegion::new(
            &context.device,
            context.descriptor_buffer_device().cloned(),
            allocator,
        ));
        let sync = match sync_mode {
            GraphSyncMode::Fences => {
                let fence = vk_ok(unsafe {
                    context
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                })?;
                SlotSync::Fence { fence }
            }
            GraphSyncMode::Timeline => {
                let type_info = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                let info = vk::SemaphoreCreateInfo {
                    p_next: (&type_info as *const vk::SemaphoreTypeCreateInfo<'_>).cast(),
                    ..Default::default()
                };
                let semaphore = vk_ok(unsafe { context.device.create_semaphore(&info, None) })?;
                SlotSync::Timeline {
                    semaphore,
                    value: 0,
                }
            }
            GraphSyncMode::Auto => unreachable!("sync mode is resolved before slot creation"),
        };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(context.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = match unsafe { context.device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(e) => {
                unsafe { destroy_slot_sync(&context.device, &sync) };
                return Err(VulkanKernelError::Runtime(format!(
                    "graph command pool: {e:?}"
                )));
            }
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = match unsafe { context.device.allocate_command_buffers(&alloc_info) } {
            Ok(command_buffers) => command_buffers[0],
            Err(e) => {
                unsafe {
                    context.device.destroy_command_pool(command_pool, None);
                    destroy_slot_sync(&context.device, &sync);
                }
                return Err(VulkanKernelError::Runtime(format!(
                    "graph command buffer: {e:?}"
                )));
            }
        };
        Ok(Self {
            device: context.device.clone(),
            command_pool,
            command_buffer,
            activations,
            descriptors,
            params,
            keepalive: Vec::new(),
            sync,
            generation: 0,
            in_flight: false,
            record_stats: RecordStats::default(),
        })
    }
}

/// Capture-time context passed to the recording closure. Provides access to
/// the slot's activation region, mapped parameter block, and capture-mode
/// [`CommandRecorder`]. The recorder routes descriptor-set allocation into
/// the slot's persistent descriptor region, and rejects host-data
/// `update_buffer` commands (dynamic data belongs in `GraphParams` or a
/// buffer written around replay).
pub struct GraphCaptureContext<'a> {
    slot: usize,
    params: Arc<GpuBuffer>,
    arena: &'a mut GraphArenaRegion,
    recorder: CommandRecorder<'a>,
}

impl<'a> GraphCaptureContext<'a> {
    /// Slot index being recorded.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// The capture-mode command recorder to pass to kernel dispatch helpers.
    pub fn recorder(&mut self) -> &mut CommandRecorder<'a> {
        &mut self.recorder
    }

    /// The slot's recorded command buffer handle.
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.recorder.command_buffer()
    }

    /// Allocates a stable slice of `size` bytes aligned to `alignment` from
    /// this slot's activation region.
    pub fn alloc_bytes(
        &mut self,
        size: u64,
        alignment: u64,
    ) -> Result<GraphBuffer, VulkanKernelError> {
        self.arena.allocate(size, alignment)
    }

    /// Allocates a typed activation view of `len` elements from this slot's
    /// activation region.
    pub fn alloc<T>(&mut self, len: usize) -> Result<BufferView<T>, VulkanKernelError> {
        if len == 0 {
            return Err(VulkanKernelError::Runtime(
                "graph activation allocation must be non-empty".into(),
            ));
        }
        let elem_size = std::mem::size_of::<T>() as u64;
        let bytes = (len as u64).checked_mul(elem_size).ok_or_else(|| {
            VulkanKernelError::Runtime("graph activation allocation overflow".into())
        })?;
        let alignment = std::mem::align_of::<T>() as u64;
        let slice = self.arena.allocate(bytes, alignment)?;
        Ok(BufferView::new(slice.buffer().clone(), slice.offset(), len))
    }

    /// The slot's host-visible parameter buffer.
    pub fn params_buffer(&self) -> Arc<GpuBuffer> {
        self.params.clone()
    }

    /// Total byte capacity of the slot's parameter buffer.
    pub fn params_block_bytes(&self) -> u64 {
        self.params.size()
    }

    /// Build a typed view into the slot's parameter buffer at `byte_offset`
    /// for `len` elements (for example binding `GraphParams` fields to a
    /// kernel that reads the parameter block at execution time).
    pub fn params_view<T>(
        &self,
        byte_offset: u64,
        len: usize,
    ) -> Result<BufferView<T>, VulkanKernelError> {
        let elem_size = std::mem::size_of::<T>() as u64;
        let align = std::mem::align_of::<T>() as u64;
        if len == 0 || elem_size == 0 {
            return Err(VulkanKernelError::Runtime(
                "graph parameter view must be non-empty".into(),
            ));
        }
        if !byte_offset.is_multiple_of(align) {
            return Err(VulkanKernelError::Runtime(format!(
                "graph parameter view offset {byte_offset} is not aligned for {}",
                std::any::type_name::<T>()
            )));
        }
        let bytes = (len as u64)
            .checked_mul(elem_size)
            .ok_or_else(|| VulkanKernelError::Runtime("graph parameter view overflow".into()))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| VulkanKernelError::Runtime("graph parameter view overflow".into()))?;
        if end > self.params.size() {
            return Err(VulkanKernelError::Runtime(format!(
                "graph parameter view (offset {byte_offset}, {bytes} bytes) exceeds parameter buffer size {}",
                self.params.size()
            )));
        }
        Ok(BufferView::new(self.params.clone(), byte_offset, len))
    }

    /// Retains an external buffer for the lifetime of the graph so captured
    /// descriptors stay valid even if the caller drops its own handle.
    pub fn retain_buffer(&mut self, buffer: Arc<GpuBuffer>) {
        self.recorder.retain_buffer(buffer);
    }

    /// Bytes consumed so far in this slot's activation region.
    pub fn activation_used_bytes(&self) -> u64 {
        self.arena.used_bytes()
    }

    /// Capacity of this slot's activation region.
    pub fn activation_capacity_bytes(&self) -> u64 {
        self.arena.capacity_bytes()
    }

    fn finish(self) -> Result<(Vec<Arc<GpuBuffer>>, RecordStats), VulkanKernelError> {
        let Self { mut recorder, .. } = self;
        let retained = recorder.take_retained();
        let stats = recorder.stats();
        recorder.finish()?;
        Ok((retained, stats))
    }
}

/// A captured, replayable graph with a ring of pre-recorded command buffers.
pub struct Graph {
    slots: Vec<Mutex<GraphSlot>>,
    next_slot: AtomicUsize,
    arena: GraphArena,
    sync_mode: GraphSyncMode,
    uses_descriptor_buffer: bool,
    config: GraphConfig,
    replay_count: AtomicU64,
    invalidated: AtomicBool,
    /// Dropped last so the device outlives all slot/descriptor/arena objects.
    context: Arc<VulkanContext>,
}

impl Graph {
    /// Captures a graph. `record` is invoked once per slot with that slot's
    /// [`GraphCaptureContext`]; it must record the same kernel sequence for
    /// every slot (using the slot's arena/parameter/descriptor storage) so
    /// each slot's command buffer is replayable. Push constants are baked
    /// into the recorded command buffer and must not vary across replays;
    /// per-replay values belong in `GraphParams` or in buffers the host
    /// updates before replay.
    pub fn capture<F>(
        context: Arc<VulkanContext>,
        allocator: Arc<GpuAllocator>,
        config: GraphConfig,
        mut record: F,
    ) -> Result<Self, VulkanKernelError>
    where
        F: FnMut(&mut GraphCaptureContext<'_>) -> Result<(), VulkanKernelError>,
    {
        config.validate()?;
        let sync_mode = resolve_sync_mode(config.sync_mode, &context)?;
        let arena = GraphArena::new(
            allocator.clone(),
            config.arena_chunk_bytes,
            config.arena_location,
        )?;
        let uses_descriptor_buffer = context.descriptor_buffer_device().is_some();
        let mut slots = Vec::with_capacity(config.slots);
        for slot_index in 0..config.slots {
            let mut slot =
                GraphSlot::create(&context, allocator.clone(), &arena, &config, sync_mode)?;
            let begin = vk::CommandBufferBeginInfo::default();
            vk_ok(unsafe {
                context
                    .device
                    .begin_command_buffer(slot.command_buffer, &begin)
            })?;
            let recorder = CommandRecorder::new_capture(
                &context.device,
                slot.command_buffer,
                context.descriptor_buffer_device().cloned(),
                slot.descriptors.clone(),
            );
            let mut capture = GraphCaptureContext {
                slot: slot_index,
                params: slot.params.clone(),
                arena: &mut slot.activations,
                recorder,
            };
            // Host writes to the slot's parameter buffer (and any other
            // host-visible input) are made visible before the first kernel
            // reads them on every replay.
            capture.recorder().host_write_barrier();
            let record_result = {
                let guard = ActiveCaptureGuard::install(&mut capture);
                let result = record(&mut capture);
                drop(guard);
                result
            };
            let finish_result = capture.finish();
            match record_result {
                Ok(()) => {
                    let (keepalive, stats) = finish_result?;
                    slot.keepalive = keepalive;
                    slot.record_stats = stats;
                }
                Err(e) => {
                    let _ = finish_result;
                    return Err(e);
                }
            }
            slots.push(Mutex::new(slot));
        }
        Ok(Self {
            slots,
            next_slot: AtomicUsize::new(0),
            arena,
            sync_mode,
            uses_descriptor_buffer,
            config,
            replay_count: AtomicU64::new(0),
            invalidated: AtomicBool::new(false),
            context,
        })
    }

    /// Number of slots in the ring.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Resolved synchronization mode (never `Auto`).
    pub fn sync_mode(&self) -> GraphSyncMode {
        self.sync_mode
    }

    /// Whether captured descriptors live in `VK_EXT_descriptor_buffer`
    /// memory (false means classic descriptor pools).
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.uses_descriptor_buffer
    }

    /// The configuration this graph was captured with.
    pub fn config(&self) -> &GraphConfig {
        &self.config
    }

    /// Number of successful replays submitted.
    pub fn replay_count(&self) -> u64 {
        self.replay_count.load(Ordering::Relaxed)
    }

    /// Index of the slot the next [`Graph::replay`] will use.
    pub fn next_slot_index(&self) -> usize {
        self.next_slot.load(Ordering::Relaxed) % self.slots.len()
    }

    /// Waits for a specific replay generation on `slot`.
    pub fn wait_slot(&self, slot: usize, generation: u64) -> Result<(), VulkanKernelError> {
        self.wait_generation(slot, generation)
    }

    /// Marks the graph invalid. Subsequent replays fail until a new graph is
    /// captured; outstanding submissions can still be waited on.
    pub fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
    }

    /// Whether [`Graph::invalidate`] has been called.
    pub fn is_invalidated(&self) -> bool {
        self.invalidated.load(Ordering::Acquire)
    }

    fn lock_slot(
        &self,
        index: usize,
    ) -> Result<std::sync::MutexGuard<'_, GraphSlot>, VulkanKernelError> {
        self.slots
            .get(index)
            .ok_or_else(|| VulkanKernelError::Runtime("graph slot index out of range".into()))?
            .lock()
            .map_err(|e| VulkanKernelError::Runtime(format!("graph slot lock: {e}")))
    }

    /// Submits the next slot's recorded command buffer with `params`,
    /// returning a handle that can wait for this replay. If the chosen slot
    /// still has an in-flight replay from an earlier call, this waits for
    /// that earlier replay before overwriting the slot's parameter buffer
    /// and submitting (slot ring pipelining).
    pub fn replay(&self, params: &GraphParams) -> Result<GraphReplay<'_>, VulkanKernelError> {
        if self.invalidated.load(Ordering::Acquire) {
            return Err(VulkanKernelError::Runtime(
                "graph is invalidated; capture a new graph before replay".into(),
            ));
        }
        let index = self.next_slot.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        let mut slot = self.lock_slot(index)?;
        if slot.in_flight {
            self.wait_slot_state(&mut slot, GRAPH_WAIT_TIMEOUT_NS)?;
            slot.in_flight = false;
        }
        slot.params.write_mapped(0, params.as_bytes())?;
        slot.params
            .flush_mapped_range(0, params.as_bytes().len() as u64)?;
        self.submit_slot(&mut slot)?;
        slot.generation = slot.generation.wrapping_add(1);
        slot.in_flight = true;
        let generation = slot.generation;
        drop(slot);
        self.replay_count.fetch_add(1, Ordering::Relaxed);
        Ok(GraphReplay {
            graph: self,
            slot: index,
            generation,
        })
    }

    /// Replays and waits for completion synchronously.
    pub fn replay_sync(&self, params: &GraphParams) -> Result<(), VulkanKernelError> {
        self.replay(params)?.wait()
    }

    /// Waits for all in-flight slot submissions to complete.
    pub fn wait_all(&self) -> Result<(), VulkanKernelError> {
        for index in 0..self.slots.len() {
            let mut slot = self.lock_slot(index)?;
            if slot.in_flight {
                self.wait_slot_state(&mut slot, GRAPH_WAIT_TIMEOUT_NS)?;
                slot.in_flight = false;
            }
        }
        Ok(())
    }

    /// Number of backing arena chunks allocated during capture.
    pub fn arena_chunk_count(&self) -> usize {
        self.arena.chunk_count()
    }

    /// Total bytes allocated in arena chunks.
    pub fn arena_capacity_bytes(&self) -> u64 {
        self.arena.capacity_bytes()
    }

    /// Recording counters accumulated while capturing `slot`.
    pub fn record_stats(&self, slot: usize) -> Result<RecordStats, VulkanKernelError> {
        Ok(self.lock_slot(slot)?.record_stats)
    }

    /// Persistent descriptor-region statistics for `slot`.
    pub fn descriptor_stats(&self, slot: usize) -> Result<GraphDescriptorStats, VulkanKernelError> {
        self.lock_slot(slot)?.descriptors.stats()
    }

    fn wait_slot_state(
        &self,
        slot: &mut GraphSlot,
        timeout_ns: u64,
    ) -> Result<(), VulkanKernelError> {
        match &slot.sync {
            SlotSync::Fence { fence } => {
                let fences = [*fence];
                match unsafe {
                    self.context
                        .device
                        .wait_for_fences(&fences, true, timeout_ns)
                } {
                    Ok(()) => Ok(()),
                    Err(vk::Result::TIMEOUT) => Err(VulkanKernelError::Fence(
                        "timed out waiting for graph slot fence".into(),
                    )),
                    Err(e) => Err(VulkanKernelError::Fence(format!(
                        "wait graph slot fence: {e:?}"
                    ))),
                }
            }
            SlotSync::Timeline { semaphore, value } => {
                if *value == 0 {
                    return Ok(());
                }
                let semaphores = [*semaphore];
                let values = [*value];
                let info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&semaphores)
                    .values(&values);
                match unsafe { self.context.device.wait_semaphores(&info, timeout_ns) } {
                    Ok(()) => Ok(()),
                    Err(vk::Result::TIMEOUT) => Err(VulkanKernelError::Fence(
                        "timed out waiting for graph slot timeline semaphore".into(),
                    )),
                    Err(e) => Err(VulkanKernelError::Fence(format!(
                        "wait graph slot timeline semaphore: {e:?}"
                    ))),
                }
            }
        }
    }

    fn submit_slot(&self, slot: &mut GraphSlot) -> Result<(), VulkanKernelError> {
        let command_buffers = [slot.command_buffer];
        match &mut slot.sync {
            SlotSync::Fence { fence } => {
                let fence = *fence;
                vk_ok(unsafe { self.context.device.reset_fences(&[fence]) })?;
                let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
                // VkQueue external synchronization: serialize submissions
                // through the context queue mutex (same lock the batching
                // path uses in candle-core).
                let queue = self
                    .context
                    .queue
                    .lock()
                    .map_err(|e| VulkanKernelError::Execute(e.to_string()))?;
                let result = unsafe { self.context.device.queue_submit(*queue, &[submit], fence) };
                drop(queue);
                vk_ok(result)
            }
            SlotSync::Timeline { semaphore, value } => {
                let new_value = value.checked_add(1).ok_or_else(|| {
                    VulkanKernelError::Execute("graph timeline semaphore value overflow".into())
                })?;
                let semaphore = *semaphore;
                let signal_semaphores = [semaphore];
                let signal_values = [new_value];
                let timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                    .signal_semaphore_values(&signal_values);
                let mut submit = vk::SubmitInfo::default()
                    .command_buffers(&command_buffers)
                    .signal_semaphores(&signal_semaphores);
                submit.p_next =
                    (&timeline_info as *const vk::TimelineSemaphoreSubmitInfo<'_>).cast::<c_void>();
                let queue = self
                    .context
                    .queue
                    .lock()
                    .map_err(|e| VulkanKernelError::Execute(e.to_string()))?;
                let result = unsafe {
                    self.context
                        .device
                        .queue_submit(*queue, &[submit], vk::Fence::null())
                };
                drop(queue);
                vk_ok(result)?;
                *value = new_value;
                Ok(())
            }
        }
    }

    fn wait_generation(&self, index: usize, generation: u64) -> Result<(), VulkanKernelError> {
        let mut slot = self.lock_slot(index)?;
        if slot.in_flight && slot.generation == generation {
            self.wait_slot_state(&mut slot, GRAPH_WAIT_TIMEOUT_NS)?;
            slot.in_flight = false;
        }
        // If the slot already moved on to a newer generation, reuse waited
        // for this earlier submission before submitting the newer one.
        Ok(())
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("slots", &self.slots.len())
            .field("sync_mode", &self.sync_mode)
            .field("uses_descriptor_buffer", &self.uses_descriptor_buffer)
            .field("arena_chunks", &self.arena.chunk_count())
            .field("replay_count", &self.replay_count())
            .field("invalidated", &self.is_invalidated())
            .finish()
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        self.invalidated.store(true, Ordering::Release);
        for slot in &self.slots {
            let mut guard = match slot.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.in_flight {
                if let Err(e) = self.wait_slot_state(&mut guard, u64::MAX) {
                    eprintln!("vulkan graph drop: failed waiting for slot: {e}");
                }
                guard.in_flight = false;
            }
        }
    }
}

/// Handle to one in-flight replay. Dropping it without calling [`wait`]
/// leaves the submission in flight; slot reuse and graph drop still wait
/// for it.
///
/// [`wait`]: GraphReplay::wait
pub struct GraphReplay<'a> {
    graph: &'a Graph,
    slot: usize,
    generation: u64,
}

impl std::fmt::Debug for GraphReplay<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphReplay")
            .field("slot", &self.slot)
            .field("generation", &self.generation)
            .finish()
    }
}

impl GraphReplay<'_> {
    /// Slot used for this replay.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Per-slot generation of this replay.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Waits for this replay's submission to complete.
    pub fn wait(self) -> Result<(), VulkanKernelError> {
        self.graph.wait_generation(self.slot, self.generation)
    }
}

fn resolve_sync_mode(
    requested: GraphSyncMode,
    context: &VulkanContext,
) -> Result<GraphSyncMode, VulkanKernelError> {
    match requested {
        GraphSyncMode::Auto => {
            if context.capabilities.timeline_semaphore {
                Ok(GraphSyncMode::Timeline)
            } else {
                Ok(GraphSyncMode::Fences)
            }
        }
        GraphSyncMode::Timeline => {
            if context.capabilities.timeline_semaphore {
                Ok(GraphSyncMode::Timeline)
            } else {
                Err(VulkanKernelError::Runtime(
                    "graph timeline semaphore requested but device does not support VK_KHR_timeline_semaphore"
                        .into(),
                ))
            }
        }
        GraphSyncMode::Fences => Ok(GraphSyncMode::Fences),
    }
}
