use super::{Buffer, Device};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLAllocation, MTLDevice as _, MTLResidencySet, MTLResidencySetDescriptor};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Keeps Metal buffers resident in GPU memory, removing the need for `useResource` calls.
///
/// Add the set to the command queue once via `MTLCommandQueue::addResidencySet`. Then
/// register every buffer at allocation time and unregister at free time.
pub struct ResidencySet {
    raw: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// Serializes the updates of the set (adding or removing allocations, and the commit that
    /// goes with them): they come from every thread that allocates or frees a buffer, and an
    /// `MTLResidencySet` does not support concurrent write operations.
    update: Mutex<()>,
}

unsafe impl Send for ResidencySet {}
unsafe impl Sync for ResidencySet {}

impl ResidencySet {
    pub fn new(device: &Device) -> Self {
        let descriptor = MTLResidencySetDescriptor::new();
        let raw = device
            .as_ref()
            .newResidencySetWithDescriptor_error(&descriptor)
            .ok()
            .inspect(|set| set.requestResidency());
        ResidencySet {
            raw,
            update: Mutex::new(()),
        }
    }

    /// The mutex guards no data, so a panic while it was held leaves nothing inconsistent.
    fn lock_update(&self) -> MutexGuard<'_, ()> {
        self.update.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn raw(&self) -> Option<&ProtocolObject<dyn MTLResidencySet>> {
        self.raw.as_deref()
    }

    pub fn insert(&self, buf: &Buffer) {
        if let Some(set) = &self.raw {
            let _update = self.lock_update();
            set.addAllocation(as_allocation(buf));
            set.commit();
        }
    }

    /// Adds multiple buffers in a single commit.
    pub fn insert_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if let Some(set) = &self.raw {
            // `bufs` is caller code: run it before taking the lock.
            let bufs: Vec<&Buffer> = bufs.into_iter().collect();
            if bufs.is_empty() {
                return;
            }
            let _update = self.lock_update();
            for buf in bufs {
                set.addAllocation(as_allocation(buf));
            }
            set.commit();
        }
    }

    /// Removes multiple buffers in a single commit.
    pub fn remove_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if let Some(set) = &self.raw {
            // `bufs` is caller code: run it before taking the lock.
            let bufs: Vec<&Buffer> = bufs.into_iter().collect();
            if bufs.is_empty() {
                return;
            }
            let _update = self.lock_update();
            for buf in bufs {
                set.removeAllocation(as_allocation(buf));
            }
            set.commit();
        }
    }

    pub fn remove(&self, buf: &Buffer) {
        if let Some(set) = &self.raw {
            let _update = self.lock_update();
            set.removeAllocation(as_allocation(buf));
            set.commit();
        }
    }
}

/// Cast a `&Buffer` to `&ProtocolObject<dyn MTLAllocation>`.
///
/// Safe because `MTLBuffer: MTLResource: MTLAllocation`. All `ProtocolObject<P>` are
/// `repr(C)` thin ObjC pointers — the cast only changes the static protocol marker,
/// not the pointer value or runtime dispatch.
fn as_allocation(buf: &Buffer) -> &ProtocolObject<dyn MTLAllocation> {
    unsafe {
        &*(buf.as_ref() as *const ProtocolObject<dyn objc2_metal::MTLBuffer>
            as *const ProtocolObject<dyn MTLAllocation>)
    }
}
