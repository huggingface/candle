use crate::metal::{
    BlitCommandEncoder, Buffer, CommandBuffer, ComputeCommandEncoder, ComputePipeline, Device,
    Fence, PrevCeOutputs, ResidencySet,
};
use crate::MetalKernelError;
use block2::RcBlock;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};
use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

// Use Retained when appropriate. Gives us a more elegant way of handling memory (peaks) than autoreleasepool.
// https://docs.rs/objc2/latest/objc2/rc/struct.Retained.html
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

const DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER: usize = 50;

fn create_command_buffer(command_queue: &CommandQueue) -> Result<CommandBuffer, MetalKernelError> {
    command_queue.commandBuffer().map(CommandBuffer::new).ok_or(
        MetalKernelError::FailedToCreateResource("CommandBuffer".to_string()),
    )
}

/// RAII guard for compute command encoder operations.
pub struct CommandsGuard<'a> {
    guard: MutexGuard<'a, EntryState>,
}

impl AsRef<ComputeCommandEncoder> for CommandsGuard<'_> {
    fn as_ref(&self) -> &ComputeCommandEncoder {
        self.guard.current_encoder.as_ref().unwrap()
    }
}

impl CommandsGuard<'_> {
    pub fn set_label(&self, label: &str) {
        self.as_ref().set_label(label);
    }

    pub fn set_compute_pipeline_state(&self, pipeline: &ComputePipeline) {
        self.as_ref().set_compute_pipeline_state(pipeline);
    }

    #[cfg(feature = "debug-labels")]
    #[must_use = "the debug group is popped when the returned guard is dropped"]
    pub fn debug_group(&self, label: &str) -> crate::metal::DebugGroupGuard<'_> {
        self.as_ref().debug_group(label)
    }
}

/// RAII guard for blit command encoder operations.
pub struct BlitCommandsGuard<'a> {
    _guard: MutexGuard<'a, EntryState>,
    state: BlitCommandEncoder,
}

impl<'a> AsRef<BlitCommandEncoder> for BlitCommandsGuard<'a> {
    fn as_ref(&self) -> &BlitCommandEncoder {
        &self.state
    }
}

impl<'a> AsMut<BlitCommandEncoder> for BlitCommandsGuard<'a> {
    fn as_mut(&mut self) -> &mut BlitCommandEncoder {
        &mut self.state
    }
}

impl BlitCommandsGuard<'_> {
    pub fn set_label(&self, label: &str) {
        self.as_ref().set_label(label);
    }

    pub fn copy_from_buffer(
        &mut self,
        src_buffer: &Buffer,
        src_offset: usize,
        dst_buffer: &Buffer,
        dst_offset: usize,
        size: usize,
    ) {
        self.as_mut()
            .copy_from_buffer(src_buffer, src_offset, dst_buffer, dst_offset, size)
    }

    pub fn fill_buffer(&mut self, buffer: &Buffer, range: (usize, usize), value: u8) {
        self.as_mut().fill_buffer(buffer, range, value);
    }
}

impl Drop for BlitCommandsGuard<'_> {
    fn drop(&mut self) {
        self.as_ref().end_encoding();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommandBufferStatus {
    NotCommitted,
    Pending,
    Completed,
    Error,
}

trait TrackedCommandBuffer: Clone {
    fn status(&self) -> CommandBufferStatus;
    fn commit(&self);
    fn wait_until_completed(&self);
    fn error_message(&self) -> String;
}

impl TrackedCommandBuffer for CommandBuffer {
    fn status(&self) -> CommandBufferStatus {
        match CommandBuffer::status(self) {
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued => {
                CommandBufferStatus::NotCommitted
            }
            MTLCommandBufferStatus::Committed | MTLCommandBufferStatus::Scheduled => {
                CommandBufferStatus::Pending
            }
            MTLCommandBufferStatus::Completed => CommandBufferStatus::Completed,
            MTLCommandBufferStatus::Error => CommandBufferStatus::Error,
            _ => CommandBufferStatus::Pending,
        }
    }

    fn commit(&self) {
        CommandBuffer::commit(self);
    }

    fn wait_until_completed(&self) {
        CommandBuffer::wait_until_completed(self);
    }

    fn error_message(&self) -> String {
        self.error()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "unknown error".to_string())
    }
}

struct InFlightEntry<B> {
    seq: u64,
    cb: B,
}

struct InFlightQueue<B> {
    entries: VecDeque<InFlightEntry<B>>,
    next_seq: u64,
    latched_error: Option<String>,
}

impl<B: TrackedCommandBuffer> InFlightQueue<B> {
    fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            next_seq: 0,
            latched_error: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn push(&mut self, cb: B) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.push_back(InFlightEntry { seq, cb });
    }

    fn snapshot(&self) -> Vec<(u64, B)> {
        self.entries
            .iter()
            .map(|entry| (entry.seq, entry.cb.clone()))
            .collect()
    }

    fn latch_error(&mut self, cb: &B) {
        if self.latched_error.is_none() {
            self.latched_error = Some(cb.error_message());
        }
    }

    fn take_error_result(&mut self) -> Result<(), MetalKernelError> {
        if let Some(msg) = self.latched_error.take() {
            return Err(MetalKernelError::CommandBufferError(msg));
        }
        Ok(())
    }

    fn wait_until_terminal(cb: &B) {
        match cb.status() {
            CommandBufferStatus::NotCommitted => {
                cb.commit();
                cb.wait_until_completed();
            }
            CommandBufferStatus::Pending => {
                cb.wait_until_completed();
            }
            CommandBufferStatus::Completed | CommandBufferStatus::Error => {}
        }
    }

    /// Wait on the tail buffer first (Metal executes command buffers in FIFO order, so
    /// earlier buffers are normally already terminal once the tail completes, avoiding
    /// N x OS notification latency). Still ensure every earlier buffer has reached a
    /// terminal status even if the tail errored.
    fn wait_snapshot(snapshot: &[(u64, B)]) {
        if let Some((_, last)) = snapshot.last() {
            Self::wait_until_terminal(last);
        }
        for (_, cb) in &snapshot[..snapshot.len().saturating_sub(1)] {
            Self::wait_until_terminal(cb);
        }
    }

    fn complete_snapshot(&mut self, snapshot: &[(u64, B)]) -> Result<(), MetalKernelError> {
        let Some(&(target_seq, _)) = snapshot.last() else {
            return self.take_error_result();
        };

        // Retire entries in FIFO order up to `target_seq`. Stop immediately if any
        // buffer has not reached a terminal status so unresolved work remains tracked.
        let mut non_terminal = false;
        while let Some(front) = self.entries.front() {
            if front.seq > target_seq {
                break;
            }
            match front.cb.status() {
                CommandBufferStatus::Completed => {
                    self.entries.pop_front();
                }
                CommandBufferStatus::Error => {
                    let cb = self.entries.pop_front().unwrap().cb;
                    self.latch_error(&cb);
                }
                CommandBufferStatus::NotCommitted | CommandBufferStatus::Pending => {
                    non_terminal = true;
                    break;
                }
            }
        }

        if non_terminal {
            return Err(MetalKernelError::CommandBufferError(
                "command buffer did not reach a terminal status after waiting".to_string(),
            ));
        }

        // Also inspect our own snapshot in case a concurrent waiter already retired an
        // errored buffer (and consumed its latched error) before we re-acquired the lock.
        let mut snapshot_error = None;
        for (_, cb) in snapshot {
            match cb.status() {
                CommandBufferStatus::Completed => {}
                CommandBufferStatus::Error => {
                    if snapshot_error.is_none() {
                        snapshot_error = Some(cb.error_message());
                    }
                }
                CommandBufferStatus::NotCommitted | CommandBufferStatus::Pending => {
                    return Err(MetalKernelError::CommandBufferError(
                        "command buffer did not reach a terminal status after waiting".to_string(),
                    ));
                }
            }
        }

        if let Some(msg) = self.latched_error.take().or(snapshot_error) {
            return Err(MetalKernelError::CommandBufferError(msg));
        }

        Ok(())
    }
}

struct EntryState {
    current: CommandBuffer,
    in_flight: InFlightQueue<CommandBuffer>,
    current_encoder: Option<ComputeCommandEncoder>,
}

impl EntryState {
    pub fn new(cb: CommandBuffer) -> EntryState {
        EntryState {
            current: cb,
            in_flight: InFlightQueue::new(),
            current_encoder: None,
        }
    }
}

pub struct Commands {
    state: Mutex<EntryState>,
    compute_count: AtomicUsize,
    command_queue: CommandQueue,
    /// The maximum amount of [compute command encoder](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder?language=objc)
    /// per [command buffer](https://developer.apple.com/documentation/metal/mtlcommandbuffer?language=objc)
    compute_per_buffer: usize,
    device: Device,
    /// Global cross-encoder output map. Maps buffer pointer to the fence of the last encoder
    /// that wrote it, enabling cross-command-buffer ordering for HazardTrackingModeUntracked.
    prev_ce_outputs: PrevCeOutputs,
}

unsafe impl Send for Commands {}
unsafe impl Sync for Commands {}

impl Commands {
    pub fn new(
        command_queue: CommandQueue,
        residency_set: &ResidencySet,
    ) -> Result<Self, MetalKernelError> {
        let compute_per_buffer = match std::env::var("CANDLE_METAL_COMPUTE_PER_BUFFER") {
            Ok(val) => val
                .parse()
                .unwrap_or(DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER),
            _ => DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER,
        };

        if let Some(raw) = residency_set.raw() {
            command_queue.addResidencySet(raw);
        }

        let device = Device::new(command_queue.device());
        let cb = create_command_buffer(&command_queue)?;

        Ok(Self {
            state: Mutex::new(EntryState::new(cb)),
            compute_count: AtomicUsize::new(0),
            command_queue,
            compute_per_buffer,
            device,
            prev_ce_outputs: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn command_encoder(&self) -> Result<CommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        let count = self.compute_count.fetch_add(1, Ordering::Relaxed);
        let flush = count >= self.compute_per_buffer;

        if flush {
            self.commit_swap_locked(&mut state_guard, 1)?;
        }

        if state_guard.current_encoder.is_none() {
            let fence = Arc::new(Fence::new(&self.device));
            let enc = state_guard.current.compute_command_encoder(&fence);
            // Wait for all prior encoder fences before the first dispatch.
            // Using HazardTrackingModeUntracked implies that Metal does not automatically flush GPU caches
            // at encoder or command buffer boundaries.
            {
                use std::collections::HashSet;
                let map = self.prev_ce_outputs.lock().unwrap();
                let mut seen = HashSet::new();
                for f in map.values() {
                    let ptr = Arc::as_ptr(f) as usize;
                    if seen.insert(ptr) {
                        enc.wait_for_fence(f);
                    }
                }
            }
            state_guard.current_encoder = Some(enc);
        }

        Ok(CommandsGuard { guard: state_guard })
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        let count = self.compute_count.fetch_add(1, Ordering::Relaxed);
        let flush = count >= self.compute_per_buffer;

        if flush {
            self.commit_swap_locked(&mut state_guard, 1)?;
        }

        // End compute encoder before starting blit.
        if let Some(enc) = state_guard.current_encoder.take() {
            self.end_encoding(enc);
        }

        let fence = Arc::new(Fence::new(&self.device));
        let encoder = state_guard
            .current
            .blit_command_encoder(&fence, &self.prev_ce_outputs);

        // Wait for all prior encoder fences before any blit commands execute.
        // Required for HazardTrackingModeUntracked: GPU caches are not auto-flushed.
        {
            use std::collections::HashSet;
            let map = self.prev_ce_outputs.lock().unwrap();
            let mut seen = HashSet::new();
            for f in map.values() {
                let ptr = Arc::as_ptr(f) as usize;
                if seen.insert(ptr) {
                    encoder.wait_for_fence(f);
                }
            }
        }

        Ok(BlitCommandsGuard {
            _guard: state_guard,
            state: encoder,
        })
    }

    pub fn wait_until_completed(&self) -> Result<(), MetalKernelError> {
        self.flush_and_wait()
    }

    pub fn flush_and_wait(&self) -> Result<(), MetalKernelError> {
        self.wait_in_flight(false, true)
    }

    /// Commit the current command buffer and wait until it (and all earlier in-flight
    /// command buffers) have reached a terminal status, for CPU readbacks.
    /// Unlike [`Self::flush_and_wait`], this always commits the current buffer so the caller
    /// waits on a FIFO barrier even if another thread concurrently flushed prior work.
    pub fn flush_and_wait_current(&self) -> Result<(), MetalKernelError> {
        self.wait_in_flight(true, false)
    }

    fn wait_in_flight(
        &self,
        always_commit: bool,
        clear_prev_outputs: bool,
    ) -> Result<(), MetalKernelError> {
        let to_wait = {
            let mut state = self.state.lock()?;
            if always_commit || self.compute_count.load(Ordering::Acquire) > 0 {
                self.commit_swap_locked(&mut state, 0)?;
            }
            if state.in_flight.is_empty() {
                let res = state.in_flight.take_error_result();
                drop(state);
                if res.is_ok() && clear_prev_outputs {
                    self.prev_ce_outputs.lock()?.clear();
                }
                return res;
            }
            state.in_flight.snapshot()
        };

        InFlightQueue::wait_snapshot(&to_wait);

        let result = {
            let mut state = self.state.lock()?;
            state.in_flight.complete_snapshot(&to_wait)
        };

        if result.is_ok() && clear_prev_outputs {
            self.prev_ce_outputs.lock()?.clear();
        }

        result
    }

    pub fn flush(&self) -> Result<(), MetalKernelError> {
        let mut state = self.state.lock()?;
        if self.compute_count.load(Ordering::Acquire) > 0 {
            self.commit_swap_locked(&mut state, 0)?;
        }
        Ok(())
    }

    fn commit_swap_locked(
        &self,
        state: &mut EntryState,
        reset_to: usize,
    ) -> Result<(), MetalKernelError> {
        let new_cb = create_command_buffer(&self.command_queue)?;
        if let Some(enc) = state.current_encoder.take() {
            self.end_encoding(enc);
        }

        match state.current.status() {
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued => {
                state.current.commit();
            }
            _ => {}
        }
        let old_cb = std::mem::replace(&mut state.current, new_cb);
        state.in_flight.push(old_cb);
        self.compute_count.store(reset_to, Ordering::Release);

        Ok(())
    }

    fn end_encoding(&self, encoder: ComputeCommandEncoder) {
        use objc2_metal::MTLCommandEncoder as _;
        use objc2_metal::MTLComputeCommandEncoder as _;

        let all_outputs = {
            let s = encoder.state.lock().unwrap();
            s.all_outputs.clone()
        };

        {
            let mut prev_ce_outputs = self.prev_ce_outputs.lock().unwrap();
            // Register our outputs so subsequent encoders can wait for us.
            for output in all_outputs.iter() {
                let _ = prev_ce_outputs.insert(*output, encoder.fence.clone());
            }
        }

        // Signal this encoder's completion fence and end encoding.
        encoder.raw.updateFence(encoder.fence.raw());

        // Schedule cleanup of our output entries once the GPU completes.
        if !all_outputs.is_empty() {
            let fence_for_cleanup = Arc::clone(&encoder.fence);
            let map_for_cleanup = Arc::clone(&self.prev_ce_outputs);
            let block = RcBlock::new(move |_cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let mut map = map_for_cleanup.lock().unwrap();
                for &buf in &all_outputs {
                    if let Some(f) = map.get(&buf) {
                        if Arc::ptr_eq(f, &fence_for_cleanup) {
                            map.remove(&buf);
                        }
                    }
                }
            });
            unsafe {
                encoder
                    .command_buffer
                    .addCompletedHandler(RcBlock::as_ptr(&block))
            };
        }

        encoder.raw.endEncoding();
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockState {
        status: CommandBufferStatus,
        after_wait: CommandBufferStatus,
        error: Option<String>,
        commits: usize,
        waits: usize,
        on_wait: Option<Box<dyn FnMut() + Send>>,
    }

    #[derive(Clone)]
    struct MockCommandBuffer {
        state: Arc<Mutex<MockState>>,
    }

    impl MockCommandBuffer {
        fn new(
            initial: CommandBufferStatus,
            after_wait: CommandBufferStatus,
            error: Option<&str>,
        ) -> Self {
            Self {
                state: Arc::new(Mutex::new(MockState {
                    status: initial,
                    after_wait,
                    error: error.map(str::to_string),
                    commits: 0,
                    waits: 0,
                    on_wait: None,
                })),
            }
        }

        fn with_on_wait(self, on_wait: impl FnMut() + Send + 'static) -> Self {
            self.state.lock().unwrap().on_wait = Some(Box::new(on_wait));
            self
        }

        fn set_status(&self, status: CommandBufferStatus) {
            self.state.lock().unwrap().status = status;
        }

        fn commits(&self) -> usize {
            self.state.lock().unwrap().commits
        }

        fn waits(&self) -> usize {
            self.state.lock().unwrap().waits
        }
    }

    impl TrackedCommandBuffer for MockCommandBuffer {
        fn status(&self) -> CommandBufferStatus {
            self.state.lock().unwrap().status
        }

        fn commit(&self) {
            self.state.lock().unwrap().commits += 1;
        }

        fn wait_until_completed(&self) {
            let mut on_wait = {
                let mut state = self.state.lock().unwrap();
                state.waits += 1;
                state.status = state.after_wait;
                state.on_wait.take()
            };
            if let Some(ref mut f) = on_wait {
                f();
            }
            self.state.lock().unwrap().on_wait = on_wait;
        }

        fn error_message(&self) -> String {
            self.state
                .lock()
                .unwrap()
                .error
                .clone()
                .unwrap_or_else(|| "unknown error".to_string())
        }
    }

    fn sync_queue(queue: &mut InFlightQueue<MockCommandBuffer>) -> Result<(), MetalKernelError> {
        let snapshot = queue.snapshot();
        InFlightQueue::wait_snapshot(&snapshot);
        queue.complete_snapshot(&snapshot)
    }

    #[test]
    fn reports_earlier_cb_error_even_when_tail_completes() {
        let mut queue = InFlightQueue::new();
        let earlier = MockCommandBuffer::new(
            CommandBufferStatus::Error,
            CommandBufferStatus::Error,
            Some("gpu fault in earlier cb"),
        );
        let tail = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        );
        queue.push(earlier);
        queue.push(tail.clone());

        let err = sync_queue(&mut queue).unwrap_err();
        assert!(
            matches!(err, MetalKernelError::CommandBufferError(ref msg) if msg == "gpu fault in earlier cb"),
            "unexpected error: {err:?}"
        );
        assert_eq!(tail.waits(), 1);
        assert!(queue.is_empty());

        // Subsequent healthy work succeeds because the errored buffer was retired.
        queue.push(MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        ));
        sync_queue(&mut queue).unwrap();
        assert!(queue.is_empty());
    }

    #[test]
    fn fifo_fast_path_only_waits_on_tail_buffer() {
        let mut queue = InFlightQueue::new();
        let cb1 = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        );
        let cb2 = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        );
        let cb1_clone = cb1.clone();
        let cb2_clone = cb2.clone();
        let cb3 = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        )
        .with_on_wait(move || {
            cb1_clone.set_status(CommandBufferStatus::Completed);
            cb2_clone.set_status(CommandBufferStatus::Completed);
        });

        queue.push(cb1.clone());
        queue.push(cb2.clone());
        queue.push(cb3.clone());

        sync_queue(&mut queue).unwrap();
        assert_eq!(cb3.waits(), 1);
        assert_eq!(cb1.waits(), 0);
        assert_eq!(cb2.waits(), 0);
        assert!(queue.is_empty());
    }

    #[test]
    fn waits_earlier_pending_buffers_even_when_tail_errors() {
        let mut queue = InFlightQueue::new();
        let earlier = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        );
        let tail = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Error,
            Some("tail failed"),
        );
        queue.push(earlier.clone());
        queue.push(tail.clone());

        let err = sync_queue(&mut queue).unwrap_err();
        assert!(
            matches!(err, MetalKernelError::CommandBufferError(ref msg) if msg == "tail failed"),
            "unexpected error: {err:?}"
        );
        assert_eq!(tail.waits(), 1);
        assert_eq!(earlier.waits(), 1);
        assert_eq!(earlier.status(), CommandBufferStatus::Completed);
        assert!(queue.is_empty());
    }

    #[test]
    fn reports_earliest_error_when_multiple_buffers_fail() {
        let mut queue = InFlightQueue::new();
        let first = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Error,
            Some("first error"),
        );
        let second = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Error,
            Some("second error"),
        );
        queue.push(first.clone());
        queue.push(second.clone());

        let err = sync_queue(&mut queue).unwrap_err();
        assert!(
            matches!(err, MetalKernelError::CommandBufferError(ref msg) if msg == "first error"),
            "unexpected error: {err:?}"
        );
        assert_eq!(first.waits(), 1);
        assert_eq!(second.waits(), 1);
        assert!(queue.is_empty());
    }

    #[test]
    fn commits_uncommitted_buffer_before_waiting() {
        let mut queue = InFlightQueue::new();
        let cb = MockCommandBuffer::new(
            CommandBufferStatus::NotCommitted,
            CommandBufferStatus::Completed,
            None,
        );
        queue.push(cb.clone());

        sync_queue(&mut queue).unwrap();
        assert_eq!(cb.commits(), 1);
        assert_eq!(cb.waits(), 1);
        assert!(queue.is_empty());
    }

    #[test]
    fn keeps_unresolved_non_terminal_buffers_until_terminal() {
        let mut queue = InFlightQueue::new();
        let head = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Pending,
            Some("delayed fault"),
        );
        let tail = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        );
        queue.push(head.clone());
        queue.push(tail.clone());

        assert!(sync_queue(&mut queue).is_err());
        assert_eq!(queue.len(), 2);

        head.set_status(CommandBufferStatus::Error);
        let err = sync_queue(&mut queue).unwrap_err();
        assert!(
            matches!(err, MetalKernelError::CommandBufferError(ref msg) if msg == "delayed fault"),
            "unexpected error: {err:?}"
        );
        assert!(queue.is_empty());

        sync_queue(&mut queue).unwrap();
    }

    #[test]
    fn preserves_latched_error_when_later_buffer_stays_non_terminal() {
        let mut queue = InFlightQueue::new();
        let head = MockCommandBuffer::new(
            CommandBufferStatus::Error,
            CommandBufferStatus::Error,
            Some("root cause"),
        );
        let tail = MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Pending,
            None,
        );
        queue.push(head);
        queue.push(tail.clone());

        assert!(sync_queue(&mut queue).is_err());
        assert_eq!(queue.len(), 1);

        tail.set_status(CommandBufferStatus::Completed);
        let err = sync_queue(&mut queue).unwrap_err();
        assert!(
            matches!(err, MetalKernelError::CommandBufferError(ref msg) if msg == "root cause"),
            "unexpected error: {err:?}"
        );
        assert!(queue.is_empty());

        sync_queue(&mut queue).unwrap();
    }

    #[test]
    fn concurrent_overlapping_snapshots_both_observe_error_and_preserve_newer_work() {
        let mut queue = InFlightQueue::new();
        let cb1 = MockCommandBuffer::new(
            CommandBufferStatus::Completed,
            CommandBufferStatus::Completed,
            None,
        );
        let cb2 = MockCommandBuffer::new(
            CommandBufferStatus::Error,
            CommandBufferStatus::Error,
            Some("shared fault"),
        );
        let cb3 = MockCommandBuffer::new(
            CommandBufferStatus::Completed,
            CommandBufferStatus::Completed,
            None,
        );
        queue.push(cb1);
        queue.push(cb2);
        queue.push(cb3);

        // Waiter A snapshots [cb1, cb2, cb3]
        let snap_a = queue.snapshot();

        // Waiter B pushes cb4 and snapshots [cb1, cb2, cb3, cb4]
        queue.push(MockCommandBuffer::new(
            CommandBufferStatus::Completed,
            CommandBufferStatus::Completed,
            None,
        ));
        let snap_b = queue.snapshot();

        // A newer submission cb5 arrives while A and B are waiting.
        queue.push(MockCommandBuffer::new(
            CommandBufferStatus::Pending,
            CommandBufferStatus::Completed,
            None,
        ));

        InFlightQueue::wait_snapshot(&snap_b);
        InFlightQueue::wait_snapshot(&snap_a);

        // Waiter B completes first, retiring cb1..=cb4 and leaving cb5 tracked.
        let err_b = queue.complete_snapshot(&snap_b).unwrap_err();
        assert!(
            matches!(err_b, MetalKernelError::CommandBufferError(ref msg) if msg == "shared fault"),
            "unexpected error: {err_b:?}"
        );
        assert_eq!(queue.len(), 1);

        // Waiter A completes second and still sees the shared error from its snapshot.
        let err_a = queue.complete_snapshot(&snap_a).unwrap_err();
        assert!(
            matches!(err_a, MetalKernelError::CommandBufferError(ref msg) if msg == "shared fault"),
            "unexpected error: {err_a:?}"
        );
        assert_eq!(queue.len(), 1);

        // Waiter C on cb5 succeeds cleanly.
        sync_queue(&mut queue).unwrap();
        assert!(queue.is_empty());
    }
}
