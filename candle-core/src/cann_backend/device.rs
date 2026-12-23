use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use velta_cann::{CannRuntime, DeviceBuffer, WorkspaceArena};

use super::storage::CannStorage;
use super::utils::{checked_byte_len, cpu_storage_to_bytes};
use super::map_err;
use crate::backend::BackendDevice;
use crate::{CpuStorage, DType, DeviceLocation, Layout, Result, Shape, WithDType};

const DEFAULT_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_RNG_SEED: u64 = 299_792_458;
const INFLIGHT_RECLAIM_COUNT: usize = 256;
const INFLIGHT_RECLAIM_BYTES: usize = 512 * 1024 * 1024;

static NEXT_DEVICE_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static BOUND_CANN_DEVICE: std::cell::Cell<Option<DeviceId>> = const { std::cell::Cell::new(None) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    fn next() -> Self {
        Self(NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug)]
struct RngState {
    seed: u64,
    offset: u64,
}

#[derive(Debug, Default)]
struct InflightPool {
    bufs: Vec<DeviceBuffer>,
    total_bytes: usize,
}

#[derive(Clone)]
pub struct CannDevice {
    id: DeviceId,
    ordinal: usize,
    rt: Arc<CannRuntime>,
    ws: Arc<Mutex<WorkspaceArena>>,
    rng: Arc<Mutex<RngState>>,
    inflight: Arc<Mutex<InflightPool>>,
}

impl std::fmt::Debug for CannDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CannDevice")
            .field("id", &self.id)
            .field("ordinal", &self.ordinal)
            .finish()
    }
}

impl CannDevice {
    pub fn runtime(&self) -> &CannRuntime {
        &self.rt
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub fn bind_thread(&self) -> Result<()> {
        let already = BOUND_CANN_DEVICE.with(|cell| cell.get() == Some(self.id));
        if !already {
            self.rt.bind_current_thread().map_err(map_err)?;
            BOUND_CANN_DEVICE.with(|cell| cell.set(Some(self.id)));
        }
        Ok(())
    }

    pub fn with_workspace<T>(
        &self,
        f: impl FnOnce(&mut WorkspaceArena) -> velta_cann::CannResult<T>,
    ) -> Result<T> {
        self.with_ws(f)
    }

    pub fn alloc_uninit_storage(&self, count: usize, dtype: DType) -> Result<CannStorage> {
        self.alloc_storage(count, dtype)
    }

    pub fn workspace_bytes(&self) -> usize {
        self.ws
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .capacity_bytes()
    }

    pub fn inflight_stats(&self) -> (usize, usize) {
        let pool = self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (pool.bufs.len(), pool.total_bytes)
    }

    pub(super) fn with_ws<T>(
        &self,
        f: impl FnOnce(&mut WorkspaceArena) -> velta_cann::CannResult<T>,
    ) -> Result<T> {
        self.bind_thread()?;
        let mut ws = self
            .ws
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f(&mut ws).map_err(map_err)
    }

    fn next_rng_pair(&self, advance: usize) -> (u64, u64) {
        let mut rng = self
            .rng
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let seed = rng.seed;
        let offset = rng.offset;
        rng.offset = rng.offset.wrapping_add(advance as u64);
        (seed, offset)
    }

    pub(super) fn defer_free(&self, buf: DeviceBuffer) {
        if buf.is_empty() || !buf.is_unique() {
            return;
        }
        let byte_len = buf.byte_len();
        let mut pool = self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.total_bytes = pool.total_bytes.saturating_add(byte_len);
        pool.bufs.push(buf);
    }

    fn take_inflight(&self) -> Vec<DeviceBuffer> {
        let mut pool = self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.total_bytes = 0;
        std::mem::take(&mut pool.bufs)
    }

    fn restore_inflight(&self, pending: Vec<DeviceBuffer>) {
        if pending.is_empty() {
            return;
        }
        let added: usize = pending.iter().map(DeviceBuffer::byte_len).sum();
        let mut pool = self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.total_bytes = pool.total_bytes.saturating_add(added);
        pool.bufs.extend(pending);
    }

    fn needs_reclaim(&self) -> bool {
        let pool = self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.bufs.len() >= INFLIGHT_RECLAIM_COUNT || pool.total_bytes >= INFLIGHT_RECLAIM_BYTES
    }

    pub(super) fn alloc_storage(&self, count: usize, dtype: DType) -> Result<CannStorage> {
        self.bind_thread()?;
        let byte_len = checked_byte_len(count, dtype)?;
        let buf = if byte_len == 0 {
            None
        } else {
            if self.needs_reclaim() {
                self.synchronize()?;
            }
            Some(self.rt.alloc_device(byte_len).map_err(map_err)?)
        };
        Ok(CannStorage::new(buf, self.clone(), count, dtype))
    }

    pub(crate) fn storage_from_raw_bytes(
        &self,
        bytes: &[u8],
        count: usize,
        dtype: DType,
    ) -> Result<CannStorage> {
        self.bind_thread()?;
        let buf = if bytes.is_empty() {
            None
        } else {
            let dev_buf = self.rt.alloc_device(bytes.len()).map_err(map_err)?;
            self.rt.h2d(&dev_buf, bytes).map_err(map_err)?;
            Some(dev_buf)
        };
        Ok(CannStorage::new(buf, self.clone(), count, dtype))
    }
}

impl BackendDevice for CannDevice {
    type Storage = CannStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let rt = Arc::new(CannRuntime::init(ordinal as i32).map_err(map_err)?);
        let ws = Arc::new(Mutex::new(
            WorkspaceArena::new(&rt, DEFAULT_WORKSPACE_BYTES).map_err(map_err)?,
        ));
        Ok(Self {
            id: DeviceId::next(),
            ordinal,
            rt,
            ws,
            rng: Arc::new(Mutex::new(RngState {
                seed: DEFAULT_RNG_SEED,
                offset: 0,
            })),
            inflight: Arc::new(Mutex::new(InflightPool::default())),
        })
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Cann {
            npu_id: self.ordinal,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        self.bind_thread()?;
        let count = shape.elem_count();
        let storage = self.alloc_storage(count, dtype)?;
        if let Some(buf) = storage.buffer() {
            self.rt
                .memset_zero_async(buf, self.rt.default_stream())
                .map_err(map_err)?;
        }
        Ok(storage)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        self.alloc_storage(shape.elem_count(), dtype)
    }

    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage> {
        let cpu = T::to_cpu_storage(data);
        self.storage_from_cpu_storage_owned(cpu)
    }

    fn storage_from_cpu_storage(&self, src: &CpuStorage) -> Result<Self::Storage> {
        let (bytes, count, dtype) = cpu_storage_to_bytes(src)?;
        self.storage_from_raw_bytes(&bytes, count, dtype)
    }

    fn storage_from_cpu_storage_owned(&self, src: CpuStorage) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&src)
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<Self::Storage> {
        let n = shape.elem_count();
        if n == 0 {
            return self.alloc_storage(0, dtype);
        }
        let (seed, offset) = self.next_rng_pair(n);
        let f32_st = self.alloc_storage(n, DType::F32)?;
        let view = f32_st.contiguous_view(shape.dims(), "rand_uniform")?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .inplace_uniform(&view, lo, up, seed, offset, ws, self.rt.default_stream())
        })?;
        if dtype == DType::F32 {
            Ok(f32_st)
        } else {
            use crate::backend::BackendStorage;
            f32_st.to_dtype(&Layout::contiguous(shape), dtype)
        }
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<Self::Storage> {
        let n = shape.elem_count();
        if n == 0 {
            return self.alloc_storage(0, dtype);
        }
        let (seed, offset) = self.next_rng_pair(n);
        let f32_st = self.alloc_storage(n, DType::F32)?;
        let view = f32_st.contiguous_view(shape.dims(), "rand_normal")?;
        self.with_ws(|ws| {
            self.rt.ops().inplace_normal(
                &view,
                mean as f32,
                std as f32,
                seed as i64,
                offset as i64,
                ws,
                self.rt.default_stream(),
            )
        })?;
        if dtype == DType::F32 {
            Ok(f32_st)
        } else {
            use crate::backend::BackendStorage;
            f32_st.to_dtype(&Layout::contiguous(shape), dtype)
        }
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        let mut rng = self
            .rng
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        rng.seed = seed;
        rng.offset = 0;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        let rng = self
            .rng
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Ok(rng.seed)
    }

    fn synchronize(&self) -> Result<()> {
        self.bind_thread()?;
        let pending = self.take_inflight();
        let res = self.rt.default_stream().synchronize().map_err(map_err);
        if res.is_err() {
            self.restore_inflight(pending);
            return res;
        }
        drop(pending);
        Ok(())
    }
}
