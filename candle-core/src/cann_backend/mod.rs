//! Thin Huawei Ascend CANN backend backed by `velta-cann` (zero compile-time SDK dependency).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use float8::F8E4M3 as f8e4m3;
use half::{bf16, f16};
use velta_cann::{
    CannRuntime, DType as CannDType, DeviceBuffer, Scalar as CannScalar, TensorView, WorkspaceArena,
};

use crate::backend::{BackendDevice, BackendStorage};
use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::scalar::Scalar;
use crate::{CpuStorage, DType, DeviceLocation, Error, Layout, Result, Shape, WithDType};

const DEFAULT_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_RNG_SEED: u64 = 299_792_458;
const INFLIGHT_RECLAIM_COUNT: usize = 256;
const INFLIGHT_RECLAIM_BYTES: usize = 512 * 1024 * 1024;

static NEXT_DEVICE_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static BOUND_CANN_DEVICE: std::cell::Cell<Option<DeviceId>> = const { std::cell::Cell::new(None) };
}

#[derive(thiserror::Error, Debug)]
pub enum CannError {
    #[error("{0}")]
    Runtime(#[from] velta_cann::CannError),
    #[error("{0}")]
    Message(String),
}

impl From<String> for CannError {
    fn from(msg: String) -> Self {
        Self::Message(msg)
    }
}

fn map_err(err: velta_cann::CannError) -> Error {
    Error::Cann(CannError::Runtime(err))
}

fn cann_msg(msg: impl Into<String>) -> Error {
    Error::Cann(CannError::Message(msg.into()))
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

    fn with_ws<T>(&self, f: impl FnOnce(&mut WorkspaceArena) -> velta_cann::CannResult<T>) -> Result<T> {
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

    fn defer_free(&self, buf: DeviceBuffer) {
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

    fn alloc_storage(&self, count: usize, dtype: DType) -> Result<CannStorage> {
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
        Ok(CannStorage {
            buf,
            device: self.clone(),
            count,
            dtype,
        })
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
        Ok(CannStorage {
            buf,
            device: self.clone(),
            count,
            dtype,
        })
    }
}

#[derive(Debug)]
pub struct CannStorage {
    buf: Option<DeviceBuffer>,
    device: CannDevice,
    count: usize,
    dtype: DType,
}

impl Drop for CannStorage {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.device.defer_free(buf);
        }
    }
}

impl CannStorage {
    pub fn new(buf: Option<DeviceBuffer>, device: CannDevice, count: usize, dtype: DType) -> Self {
        Self {
            buf,
            device,
            count,
            dtype,
        }
    }

    pub fn buffer(&self) -> Option<&DeviceBuffer> {
        self.buf.as_ref()
    }

    pub fn elem_count(&self) -> usize {
        self.count
    }

    fn require_buf(&self, op: &'static str) -> Result<&DeviceBuffer> {
        self.buf
            .as_ref()
            .ok_or_else(|| cann_msg(format!("{op}: unexpectedly empty CannStorage")))
    }

    fn contiguous_view(&self, shape: &[usize], op: &'static str) -> Result<TensorView> {
        let dt = to_cann_dtype(self.dtype, op)?;
        let dims = dims_to_i64(shape);
        let buf = self.require_buf(op)?.clone();
        TensorView::contiguous(buf, dims, dt).map_err(map_err)
    }

    fn view_from_layout(&self, layout: &Layout, op: &'static str) -> Result<TensorView> {
        let dt = to_cann_dtype(self.dtype, op)?;
        let elem_bytes = elem_byte_size(self.dtype, op)?;
        let dims = layout.dims();
        let (shape, strides) = if dims.is_empty() {
            (vec![1i64], vec![1i64])
        } else {
            let sh: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
            let st: Vec<i64> = layout.stride().iter().map(|&s| s as i64).collect();
            (sh, st)
        };
        let req_elems = required_storage_elems(&shape, &strides);
        let start_byte = layout
            .start_offset()
            .checked_mul(elem_bytes)
            .ok_or_else(|| cann_msg(format!("{op}: start_offset byte overflow")))?;
        let needed_bytes = req_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| cann_msg(format!("{op}: buffer byte length overflow")))?;
        let sub = self
            .require_buf(op)?
            .subslice(start_byte, needed_bytes)
            .map_err(map_err)?;
        TensorView::with_strides(sub, shape, strides, dt).map_err(map_err)
    }

    fn contiguous_storage(&self, layout: &Layout) -> Result<Self> {
        let n = layout.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        if layout.is_contiguous() && layout.start_offset() == 0 && self.count == n {
            return Ok(Self {
                buf: self.buf.clone(),
                device: self.device.clone(),
                count: n,
                dtype: self.dtype,
            });
        }
        let mut dst = self.device.alloc_storage(n, self.dtype)?;
        self.copy_strided_src(&mut dst, 0, layout)?;
        Ok(dst)
    }

    fn ensure_i64_index(&self, layout: &Layout, op: &'static str) -> Result<Self> {
        let contig = self.contiguous_storage(layout)?;
        if contig.dtype == DType::I64 {
            Ok(contig)
        } else {
            let cl = Layout::contiguous(layout.shape());
            contig.to_dtype(&cl, DType::I64).map_err(|e| {
                cann_msg(format!("{op}: failed converting indices {:?} -> I64: {e}", contig.dtype))
            })
        }
    }

    fn ensure_bool_tensor(&self, layout: &Layout, op: &'static str) -> Result<(CannStorage, Vec<i64>)> {
        let contig = self.contiguous_storage(layout)?;
        let n = layout.shape().elem_count();
        let dims = dims_to_i64(layout.dims());
        let src_view = contig.contiguous_view(layout.dims(), op)?;
        let bool_storage = self.device.alloc_storage(n, DType::U8)?;
        let bool_buf = bool_storage.require_buf(op)?.clone();
        let bool_view = TensorView::contiguous(bool_buf, dims.clone(), CannDType::Bool)
            .map_err(map_err)?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .cast(&src_view, CannDType::Bool, &bool_view, ws, self.device.rt.default_stream())
        })?;
        Ok((bool_storage, dims))
    }

    fn run_unary_simple(
        &self,
        layout: &Layout,
        op_name: &'static str,
        call: impl FnOnce(
            &velta_cann::AclnnOps<'_>,
            &TensorView,
            &TensorView,
            &mut WorkspaceArena,
            &velta_cann::Stream,
        ) -> velta_cann::CannResult<()>,
    ) -> Result<Self> {
        let n = layout.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(n, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), op_name)?;
        let ov = out.contiguous_view(layout.dims(), op_name)?;
        self.device
            .with_ws(|ws| call(&self.device.rt.ops(), &xv, &ov, ws, self.device.rt.default_stream()))?;
        Ok(out)
    }

    fn run_binary_simple(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
        op_name: &'static str,
        call: impl FnOnce(
            &velta_cann::AclnnOps<'_>,
            &TensorView,
            &TensorView,
            &TensorView,
            &mut WorkspaceArena,
            &velta_cann::Stream,
        ) -> velta_cann::CannResult<()>,
    ) -> Result<Self> {
        let n = lhs_l.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        if self.dtype == DType::U32 {
            // CANN 9.2.1 binary ops lack DT_UINT32 kernels; widen losslessly to I64.
            let lhs_i64 = self.to_dtype(lhs_l, DType::I64)?;
            let rhs_i64 = rhs.to_dtype(rhs_l, DType::I64)?;
            let cl_l = Layout::contiguous(lhs_l.shape());
            let cl_r = Layout::contiguous(rhs_l.shape());
            let res_i64 = lhs_i64.run_binary_simple(&rhs_i64, &cl_l, &cl_r, op_name, call)?;
            return res_i64.to_dtype(&cl_l, DType::U32);
        }
        let out = self.device.alloc_storage(n, self.dtype)?;
        let lv = self.view_from_layout(lhs_l, op_name)?;
        let rv = rhs.view_from_layout(rhs_l, op_name)?;
        let ov = out.contiguous_view(lhs_l.dims(), op_name)?;
        self.device.with_ws(|ws| {
            call(&self.device.rt.ops(), &lv, &rv, &ov, ws, self.device.rt.default_stream())
        })?;
        Ok(out)
    }
}

fn elem_byte_size(dtype: DType, op: &'static str) -> Result<usize> {
    match dtype {
        DType::U8 | DType::F8E4M3 => Ok(1),
        DType::I16 | DType::BF16 | DType::F16 => Ok(2),
        DType::U32 | DType::I32 | DType::F32 => Ok(4),
        DType::I64 | DType::F64 => Ok(8),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
            Err(Error::UnsupportedDTypeForOp(dtype, op))
        }
    }
}

fn checked_byte_len(count: usize, dtype: DType) -> Result<usize> {
    let bytes_per = match dtype {
        DType::U8 | DType::F8E4M3 | DType::F8E8M0 | DType::F6E2M3 | DType::F6E3M2 => 1,
        DType::I16 | DType::BF16 | DType::F16 => 2,
        DType::U32 | DType::I32 | DType::F32 => 4,
        DType::I64 | DType::F64 => 8,
        DType::F4 => count.div_ceil(2),
    };
    if dtype == DType::F4 {
        return Ok(bytes_per);
    }
    count
        .checked_mul(bytes_per)
        .ok_or_else(|| cann_msg(format!("byte length overflow for {count} x {dtype:?}")))
}

fn to_cann_dtype(dtype: DType, op: &'static str) -> Result<CannDType> {
    match dtype {
        DType::U8 => Ok(CannDType::U8),
        DType::U32 => Ok(CannDType::U32),
        DType::I16 => Ok(CannDType::I16),
        DType::I32 => Ok(CannDType::I32),
        DType::I64 => Ok(CannDType::I64),
        DType::BF16 => Ok(CannDType::BF16),
        DType::F16 => Ok(CannDType::F16),
        DType::F32 => Ok(CannDType::F32),
        DType::F64 => Ok(CannDType::F64),
        DType::F8E4M3 => Ok(CannDType::F8E4M3FN),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
            Err(Error::UnsupportedDTypeForOp(dtype, op))
        }
    }
}

fn candle_scalar_to_cann(val: Scalar) -> Result<CannScalar> {
    Ok(match val {
        Scalar::U8(v) => CannScalar::U8(v),
        Scalar::U32(v) => CannScalar::U32(v),
        Scalar::I16(v) => CannScalar::I16(v),
        Scalar::I32(v) => CannScalar::I32(v),
        Scalar::I64(v) => CannScalar::I64(v),
        Scalar::BF16(v) => CannScalar::BF16Bits(v.to_bits()),
        Scalar::F16(v) => CannScalar::F16Bits(v.to_bits()),
        Scalar::F32(v) => CannScalar::F32(v),
        Scalar::F64(v) => CannScalar::F64(v),
        Scalar::F8E4M3(_) => return Err(Error::UnsupportedDTypeForOp(DType::F8E4M3, "scalar")),
    })
}

fn float_scalar_for_dtype(dtype: DType, val: f64) -> CannScalar {
    match dtype {
        DType::F64 => CannScalar::F64(val),
        DType::F16 => CannScalar::F16Bits(f16::from_f64(val).to_bits()),
        DType::BF16 => CannScalar::BF16Bits(bf16::from_f64(val).to_bits()),
        DType::I64 => CannScalar::I64(val as i64),
        DType::I32 => CannScalar::I32(val as i32),
        DType::I16 => CannScalar::I16(val as i16),
        DType::U32 => CannScalar::U32(val as u32),
        DType::U8 => CannScalar::U8(val as u8),
        _ => CannScalar::F32(val as f32),
    }
}

fn dims_to_i64(dims: &[usize]) -> Vec<i64> {
    if dims.is_empty() {
        vec![1]
    } else {
        dims.iter().map(|&d| d as i64).collect()
    }
}

fn required_storage_elems(shape: &[i64], strides: &[i64]) -> usize {
    let mut max_idx = 0usize;
    for (&d, &s) in shape.iter().zip(strides.iter()) {
        if d > 0 && s > 0 {
            max_idx = max_idx.saturating_add(((d - 1) as usize).saturating_mul(s as usize));
        }
    }
    max_idx.saturating_add(1)
}

fn cpu_storage_to_bytes(src: &CpuStorage) -> Result<(Vec<u8>, usize, DType)> {
    Ok(match src {
        CpuStorage::U8(v) => (v.clone(), v.len(), DType::U8),
        CpuStorage::U32(v) => {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::U32)
        }
        CpuStorage::I16(v) => {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::I16)
        }
        CpuStorage::I32(v) => {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::I32)
        }
        CpuStorage::I64(v) => {
            let mut b = Vec::with_capacity(v.len() * 8);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::I64)
        }
        CpuStorage::BF16(v) => {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::BF16)
        }
        CpuStorage::F16(v) => {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::F16)
        }
        CpuStorage::F32(v) => {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::F32)
        }
        CpuStorage::F64(v) => {
            let mut b = Vec::with_capacity(v.len() * 8);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::F64)
        }
        CpuStorage::F8E4M3(v) => (v.iter().map(|x| x.to_bits()).collect(), v.len(), DType::F8E4M3),
        CpuStorage::F6E2M3(v) => (v.clone(), v.len(), DType::F6E2M3),
        CpuStorage::F6E3M2(v) => (v.clone(), v.len(), DType::F6E3M2),
        CpuStorage::F4(v) => (v.clone(), v.len(), DType::F4),
        CpuStorage::F8E8M0(v) => (v.clone(), v.len(), DType::F8E8M0),
    })
}

fn bytes_to_cpu_storage(bytes: Vec<u8>, dtype: DType) -> CpuStorage {
    match dtype {
        DType::U8 => CpuStorage::U8(bytes),
        DType::U32 => CpuStorage::U32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect(),
        ),
        DType::I16 => CpuStorage::I16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect(),
        ),
        DType::I32 => CpuStorage::I32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect(),
        ),
        DType::I64 => CpuStorage::I64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect(),
        ),
        DType::BF16 => CpuStorage::BF16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c))
                .collect(),
        ),
        DType::F16 => CpuStorage::F16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect(),
        ),
        DType::F32 => CpuStorage::F32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
        ),
        DType::F64 => CpuStorage::F64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect(),
        ),
        DType::F8E4M3 => CpuStorage::F8E4M3(bytes.into_iter().map(f8e4m3::from_bits).collect()),
        DType::F6E2M3 => CpuStorage::F6E2M3(bytes),
        DType::F6E3M2 => CpuStorage::F6E3M2(bytes),
        DType::F4 => CpuStorage::F4(bytes),
        DType::F8E8M0 => CpuStorage::F8E8M0(bytes),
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
        if let Some(ref buf) = storage.buf {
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

impl BackendStorage for CannStorage {
    type Device = CannDevice;

    fn try_clone(&self, _layout: &Layout) -> Result<Self> {
        self.device.bind_thread()?;
        let dst = self.device.alloc_storage(self.count, self.dtype)?;
        if let (Some(src_buf), Some(dst_buf)) = (&self.buf, &dst.buf) {
            self.device
                .rt
                .d2d_async(dst_buf, src_buf, self.device.rt.default_stream())
                .map_err(map_err)?;
        }
        Ok(dst)
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        self.device.bind_thread()?;
        let byte_len = checked_byte_len(self.count, self.dtype)?;
        if byte_len == 0 {
            return Ok(bytes_to_cpu_storage(Vec::new(), self.dtype));
        }
        self.device.synchronize()?;
        let mut bytes = vec![0u8; byte_len];
        let buf = self.require_buf("to_cpu_storage")?;
        self.device.rt.d2h(&mut bytes, buf).map_err(map_err)?;
        Ok(bytes_to_cpu_storage(bytes, self.dtype))
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let n = layout.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(layout)?;
        let scaled = self.device.alloc_storage(n, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "affine")?;
        let sv = scaled.contiguous_view(layout.dims(), "affine")?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .muls(&xv, mul as f32, &sv, ws, self.device.rt.default_stream())
        })?;
        if add == 0.0 {
            return Ok(scaled);
        }
        let out = self.device.alloc_storage(n, self.dtype)?;
        let ov = out.contiguous_view(layout.dims(), "affine")?;
        let add_sc = float_scalar_for_dtype(self.dtype, add);
        let alpha_sc = float_scalar_for_dtype(self.dtype, 1.0);
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .adds(&sv, add_sc, alpha_sc, &ov, ws, self.device.rt.default_stream())
        })?;
        Ok(out)
    }

    fn powf(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let n = layout.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(n, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "powf")?;
        let ov = out.contiguous_view(layout.dims(), "powf")?;
        let exp_sc = float_scalar_for_dtype(self.dtype, alpha);
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .pow_tensor_scalar(&xv, exp_sc, &ov, ws, self.device.rt.default_stream())
        })?;
        Ok(out)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let n = layout.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(n, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "elu")?;
        let ov = out.contiguous_view(layout.dims(), "elu")?;
        let a_sc = float_scalar_for_dtype(self.dtype, alpha);
        let one_sc = float_scalar_for_dtype(self.dtype, 1.0);
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .elu(&xv, a_sc, one_sc, one_sc, &ov, ws, self.device.rt.default_stream())
        })?;
        Ok(out)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, dims: &[usize]) -> Result<Self> {
        let src_dims = layout.dims();
        let mut dst_dims = src_dims.to_vec();
        for &d in dims {
            if d < dst_dims.len() {
                dst_dims[d] = 1;
            }
        }
        let dst_elems: usize = dst_dims.iter().product::<usize>().max(1);
        if layout.shape().elem_count() == 0 {
            let out_dt = match op {
                ReduceOp::ArgMin | ReduceOp::ArgMax => DType::U32,
                _ => self.dtype,
            };
            return self.device.zeros_impl(&Shape::from(dst_dims), out_dt);
        }
        let x = self.contiguous_storage(layout)?;
        let xv = x.contiguous_view(src_dims, op.name())?;
        let dims_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
        let cann_dt = to_cann_dtype(self.dtype, op.name())?;

        match op {
            ReduceOp::Sum => {
                let out = self.device.alloc_storage(dst_elems, self.dtype)?;
                let ov = out.contiguous_view(&dst_dims, "sum")?;
                self.device.with_ws(|ws| {
                    self.device.rt.ops().reduce_sum(
                        &xv,
                        &dims_i64,
                        true,
                        cann_dt,
                        &ov,
                        ws,
                        self.device.rt.default_stream(),
                    )
                })?;
                Ok(out)
            }
            ReduceOp::Min => {
                let out = self.device.alloc_storage(dst_elems, self.dtype)?;
                let ov = out.contiguous_view(&dst_dims, "min")?;
                self.device.with_ws(|ws| {
                    self.device.rt.ops().amin(
                        &xv,
                        &dims_i64,
                        true,
                        &ov,
                        ws,
                        self.device.rt.default_stream(),
                    )
                })?;
                Ok(out)
            }
            ReduceOp::Max => {
                let out = self.device.alloc_storage(dst_elems, self.dtype)?;
                let ov = out.contiguous_view(&dst_dims, "max")?;
                self.device.with_ws(|ws| {
                    self.device.rt.ops().amax(
                        &xv,
                        &dims_i64,
                        true,
                        &ov,
                        ws,
                        self.device.rt.default_stream(),
                    )
                })?;
                Ok(out)
            }
            ReduceOp::ArgMin | ReduceOp::ArgMax => {
                if dims.len() != 1 {
                    return Err(Error::OnlySingleDimension {
                        op: op.name(),
                        dims: dims.to_vec(),
                    });
                }
                let dim = dims[0] as i64;
                let tmp_i64 = self.device.alloc_storage(dst_elems, DType::I64)?;
                let tv = tmp_i64.contiguous_view(&dst_dims, op.name())?;
                self.device.with_ws(|ws| match op {
                    ReduceOp::ArgMin => self.device.rt.ops().argmin(
                        &xv,
                        dim,
                        true,
                        &tv,
                        ws,
                        self.device.rt.default_stream(),
                    ),
                    ReduceOp::ArgMax => self.device.rt.ops().argmax(
                        &xv,
                        dim,
                        true,
                        &tv,
                        ws,
                        self.device.rt.default_stream(),
                    ),
                    _ => unreachable!(),
                })?;
                let out = self.device.alloc_storage(dst_elems, DType::U32)?;
                let ov = out.contiguous_view(&dst_dims, op.name())?;
                self.device.with_ws(|ws| {
                    self.device.rt.ops().cast(
                        &tv,
                        CannDType::U32,
                        &ov,
                        ws,
                        self.device.rt.default_stream(),
                    )
                })?;
                Ok(out)
            }
        }
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        let n = lhs_l.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, DType::U8);
        }
        if self.dtype == DType::U32 {
            // CANN 9.2.1 comparison ops omit DT_UINT32; widen losslessly to I64.
            let lhs_i64 = self.to_dtype(lhs_l, DType::I64)?;
            let rhs_i64 = rhs.to_dtype(rhs_l, DType::I64)?;
            let cl_l = Layout::contiguous(lhs_l.shape());
            let cl_r = Layout::contiguous(rhs_l.shape());
            return lhs_i64.cmp(op, &rhs_i64, &cl_l, &cl_r);
        }
        let dims = dims_to_i64(lhs_l.dims());
        let lv = self.view_from_layout(lhs_l, "cmp")?;
        let rv = rhs.view_from_layout(rhs_l, "cmp")?;
        let tmp_bool = self.device.alloc_storage(n, DType::U8)?;
        let bv = TensorView::contiguous(
            tmp_bool.require_buf("cmp")?.clone(),
            dims.clone(),
            CannDType::Bool,
        )
        .map_err(map_err)?;
        let out = self.device.alloc_storage(n, DType::U8)?;
        let ov = out.contiguous_view(lhs_l.dims(), "cmp")?;
        self.device.with_ws(|ws| {
            let ops = self.device.rt.ops();
            let s = self.device.rt.default_stream();
            match op {
                CmpOp::Eq => ops.eq_tensor(&lv, &rv, &bv, ws, s)?,
                CmpOp::Ne => ops.ne_tensor(&lv, &rv, &bv, ws, s)?,
                CmpOp::Le => ops.le_tensor(&lv, &rv, &bv, ws, s)?,
                CmpOp::Ge => ops.ge_tensor(&lv, &rv, &bv, ws, s)?,
                CmpOp::Lt => ops.lt_tensor(&lv, &rv, &bv, ws, s)?,
                CmpOp::Gt => ops.gt_tensor(&lv, &rv, &bv, ws, s)?,
            }
            ops.cast(&bv, CannDType::U8, &ov, ws, s)
        })?;
        Ok(out)
    }

    fn to_dtype(&self, layout: &Layout, dst: DType) -> Result<Self> {
        let n = layout.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, dst);
        }
        if self.dtype == dst && layout.is_contiguous() && layout.start_offset() == 0 {
            return self.try_clone(layout);
        }
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(n, dst)?;
        let xv = x.contiguous_view(layout.dims(), "to_dtype")?;
        let ov = out.contiguous_view(layout.dims(), "to_dtype")?;
        let dst_dt = to_cann_dtype(dst, "to_dtype")?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .cast(&xv, dst_dt, &ov, ws, self.device.rt.default_stream())
        })?;
        Ok(out)
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        match B::NAME {
            "exp" => self.run_unary_simple(layout, "exp", |o, x, y, w, s| o.exp(x, y, w, s)),
            "log" => self.run_unary_simple(layout, "log", |o, x, y, w, s| o.log(x, y, w, s)),
            "sin" => self.run_unary_simple(layout, "sin", |o, x, y, w, s| o.sin(x, y, w, s)),
            "cos" => self.run_unary_simple(layout, "cos", |o, x, y, w, s| o.cos(x, y, w, s)),
            "abs" => self.run_unary_simple(layout, "abs", |o, x, y, w, s| o.abs(x, y, w, s)),
            "neg" => self.run_unary_simple(layout, "neg", |o, x, y, w, s| o.neg(x, y, w, s)),
            "recip" => {
                self.run_unary_simple(layout, "recip", |o, x, y, w, s| o.reciprocal(x, y, w, s))
            }
            "sqr" => self.run_unary_simple(layout, "sqr", |o, x, y, w, s| o.mul(x, x, y, w, s)),
            "sqrt" => self.run_unary_simple(layout, "sqrt", |o, x, y, w, s| o.sqrt(x, y, w, s)),
            "gelu" => self.run_unary_simple(layout, "gelu", |o, x, y, w, s| o.gelu(x, y, w, s)),
            "erf" => self.run_unary_simple(layout, "erf", |o, x, y, w, s| o.erf(x, y, w, s)),
            "relu" => self.run_unary_simple(layout, "relu", |o, x, y, w, s| o.relu(x, y, w, s)),
            "silu" => self.run_unary_simple(layout, "silu", |o, x, y, w, s| o.silu(x, y, w, s)),
            "tanh" => self.run_unary_simple(layout, "tanh", |o, x, y, w, s| o.tanh(x, y, w, s)),
            "floor" => self.run_unary_simple(layout, "floor", |o, x, y, w, s| o.floor(x, y, w, s)),
            "ceil" => self.run_unary_simple(layout, "ceil", |o, x, y, w, s| o.ceil(x, y, w, s)),
            "round" => {
                // Match Candle CPU (`f32::round`) / CUDA (`roundf`) half-away-from-zero semantics:
                // `sign(x) * floor(abs(x) + 0.5)` (aclnnRound uses IEEE-754 round-half-to-even).
                let n = layout.shape().elem_count();
                if n == 0 {
                    return self.device.alloc_storage(0, self.dtype);
                }
                let x = self.contiguous_storage(layout)?;
                let tmp1 = self.device.alloc_storage(n, self.dtype)?;
                let tmp2 = self.device.alloc_storage(n, self.dtype)?;
                let out = self.device.alloc_storage(n, self.dtype)?;
                let xv = x.contiguous_view(layout.dims(), "round")?;
                let t1v = tmp1.contiguous_view(layout.dims(), "round")?;
                let t2v = tmp2.contiguous_view(layout.dims(), "round")?;
                let ov = out.contiguous_view(layout.dims(), "round")?;
                let half_sc = float_scalar_for_dtype(self.dtype, 0.5);
                let one_sc = float_scalar_for_dtype(self.dtype, 1.0);
                self.device.with_ws(|ws| {
                    let ops = self.device.rt.ops();
                    let s = self.device.rt.default_stream();
                    ops.abs(&xv, &t1v, ws, s)?;
                    ops.adds(&t1v, half_sc, one_sc, &t2v, ws, s)?;
                    ops.floor(&t2v, &t1v, ws, s)?;
                    ops.sign(&xv, &t2v, ws, s)?;
                    ops.mul(&t2v, &t1v, &ov, ws, s)
                })?;
                Ok(out)
            }
            "sign" => self.run_unary_simple(layout, "sign", |o, x, y, w, s| o.sign(x, y, w, s)),
            "gelu_erf" => {
                // Exact erf GELU: 0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))
                let n = layout.shape().elem_count();
                if n == 0 {
                    return self.device.alloc_storage(0, self.dtype);
                }
                let x = self.contiguous_storage(layout)?;
                let tmp1 = self.device.alloc_storage(n, self.dtype)?;
                let tmp2 = self.device.alloc_storage(n, self.dtype)?;
                let out = self.device.alloc_storage(n, self.dtype)?;
                let xv = x.contiguous_view(layout.dims(), "gelu_erf")?;
                let t1v = tmp1.contiguous_view(layout.dims(), "gelu_erf")?;
                let t2v = tmp2.contiguous_view(layout.dims(), "gelu_erf")?;
                let ov = out.contiguous_view(layout.dims(), "gelu_erf")?;
                let one_sc = float_scalar_for_dtype(self.dtype, 1.0);
                self.device.with_ws(|ws| {
                    let ops = self.device.rt.ops();
                    let s = self.device.rt.default_stream();
                    ops.muls(&xv, std::f32::consts::FRAC_1_SQRT_2, &t1v, ws, s)?;
                    ops.erf(&t1v, &t2v, ws, s)?;
                    ops.adds(&t2v, one_sc, one_sc, &t1v, ws, s)?;
                    ops.mul(&xv, &t1v, &t2v, ws, s)?;
                    ops.muls(&t2v, 0.5, &ov, ws, s)
                })?;
                Ok(out)
            }
            other => Err(cann_msg(format!("unsupported unary op '{other}'"))),
        }
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        match B::NAME {
            "add" => self.run_binary_simple(rhs, lhs_l, rhs_l, "add", |o, l, r, y, w, s| {
                o.add(l, r, 1.0, y, w, s)
            }),
            "sub" => self.run_binary_simple(rhs, lhs_l, rhs_l, "sub", |o, l, r, y, w, s| {
                o.sub(l, r, 1.0, y, w, s)
            }),
            "mul" => self.run_binary_simple(rhs, lhs_l, rhs_l, "mul", |o, l, r, y, w, s| {
                o.mul(l, r, y, w, s)
            }),
            "div" => self.run_binary_simple(rhs, lhs_l, rhs_l, "div", |o, l, r, y, w, s| {
                o.div(l, r, y, w, s)
            }),
            "maximum" => {
                self.run_binary_simple(rhs, lhs_l, rhs_l, "maximum", |o, l, r, y, w, s| {
                    o.maximum(l, r, y, w, s)
                })
            }
            "minimum" => {
                self.run_binary_simple(rhs, lhs_l, rhs_l, "minimum", |o, l, r, y, w, s| {
                    o.minimum(l, r, y, w, s)
                })
            }
            other => Err(cann_msg(format!("unsupported binary op '{other}'"))),
        }
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        let n = t_l.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, t.dtype);
        }
        if t.dtype == DType::U32 {
            // CANN 9.2.1 aclnnSWhere may omit DT_UINT32; widen losslessly to I64.
            let t_i64 = t.to_dtype(t_l, DType::I64)?;
            let f_i64 = f.to_dtype(f_l, DType::I64)?;
            let cl_t = Layout::contiguous(t_l.shape());
            let cl_f = Layout::contiguous(f_l.shape());
            let res_i64 = self.where_cond(layout, &t_i64, &cl_t, &f_i64, &cl_f)?;
            return res_i64.to_dtype(&cl_t, DType::U32);
        }
        let (cond_storage, cond_dims) = self.ensure_bool_tensor(layout, "where_cond")?;
        let cv = TensorView::contiguous(
            cond_storage.require_buf("where_cond")?.clone(),
            cond_dims,
            CannDType::Bool,
        )
        .map_err(map_err)?;
        let tv = t.view_from_layout(t_l, "where_cond")?;
        let fv = f.view_from_layout(f_l, "where_cond")?;
        let out = self.device.alloc_storage(n, t.dtype)?;
        let ov = out.contiguous_view(t_l.dims(), "where_cond")?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .s_where(&cv, &tv, &fv, &ov, ws, self.device.rt.default_stream())
        })?;
        Ok(out)
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv1D,
    ) -> Result<Self> {
        let out_dims = params.out_dims();
        let out_elems: usize = out_dims.iter().product();
        if out_elems == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let k = kernel.contiguous_storage(kernel_l)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "conv1d")?;
        let kv = k.contiguous_view(kernel_l.dims(), "conv1d")?;
        let ov = out.contiguous_view(&out_dims, "conv1d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().convolution(
                &xv,
                &kv,
                None,
                &[params.stride as i64],
                &[params.padding as i64],
                &[params.dilation as i64],
                false,
                &[0],
                1,
                &ov,
                0,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose1D,
    ) -> Result<Self> {
        let out_dims = params.out_dims();
        let out_elems: usize = out_dims.iter().product();
        if out_elems == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let k = kernel.contiguous_storage(kernel_l)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "conv_transpose1d")?;
        let kv = k.contiguous_view(kernel_l.dims(), "conv_transpose1d")?;
        let ov = out.contiguous_view(&out_dims, "conv_transpose1d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().convolution(
                &xv,
                &kv,
                None,
                &[params.stride as i64],
                &[params.padding as i64],
                &[params.dilation as i64],
                true,
                &[params.output_padding as i64],
                1,
                &ov,
                0,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv2D,
    ) -> Result<Self> {
        let out_dims = params.out_dims();
        let out_elems: usize = out_dims.iter().product();
        if out_elems == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let k = kernel.contiguous_storage(kernel_l)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "conv2d")?;
        let kv = k.contiguous_view(kernel_l.dims(), "conv2d")?;
        let ov = out.contiguous_view(&out_dims, "conv2d")?;
        let stride = [params.stride as i64, params.stride as i64];
        let pad = [params.padding as i64, params.padding as i64];
        let dil = [params.dilation as i64, params.dilation as i64];
        self.device.with_ws(|ws| {
            self.device.rt.ops().convolution(
                &xv,
                &kv,
                None,
                &stride,
                &pad,
                &dil,
                false,
                &[0, 0],
                1,
                &ov,
                0,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose2D,
    ) -> Result<Self> {
        let out_dims = params.out_dims();
        let out_elems: usize = out_dims.iter().product();
        if out_elems == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let k = kernel.contiguous_storage(kernel_l)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "conv_transpose2d")?;
        let kv = k.contiguous_view(kernel_l.dims(), "conv_transpose2d")?;
        let ov = out.contiguous_view(&out_dims, "conv_transpose2d")?;
        let stride = [params.stride as i64, params.stride as i64];
        let pad = [params.padding as i64, params.padding as i64];
        let dil = [params.dilation as i64, params.dilation as i64];
        let opad = [params.output_padding as i64, params.output_padding as i64];
        self.device.with_ws(|ws| {
            self.device.rt.ops().convolution(
                &xv,
                &kv,
                None,
                &stride,
                &pad,
                &dil,
                true,
                &opad,
                1,
                &ov,
                0,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn avg_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_h = (h - kernel_size.0) / stride.0 + 1;
        let out_w = (w - kernel_size.1) / stride.1 + 1;
        let out_dims = [b, c, out_h, out_w];
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(b * c * out_h * out_w, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "avg_pool2d")?;
        let ov = out.contiguous_view(&out_dims, "avg_pool2d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().avg_pool2d(
                &xv,
                &[kernel_size.0 as i64, kernel_size.1 as i64],
                &[stride.0 as i64, stride.1 as i64],
                &[0, 0],
                false,
                true,
                0,
                0,
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn max_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_h = (h - kernel_size.0) / stride.0 + 1;
        let out_w = (w - kernel_size.1) / stride.1 + 1;
        let out_dims = [b, c, out_h, out_w];
        let out_elems = b * c * out_h * out_w;
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let idx = self.device.alloc_storage(out_elems, DType::I32)?;
        let xv = x.contiguous_view(layout.dims(), "max_pool2d")?;
        let ov = out.contiguous_view(&out_dims, "max_pool2d")?;
        let iv = idx.contiguous_view(&out_dims, "max_pool2d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().max_pool2d_with_indices(
                &xv,
                &[kernel_size.0 as i64, kernel_size.1 as i64],
                &[stride.0 as i64, stride.1 as i64],
                &[0, 0],
                &[1, 1],
                false,
                &ov,
                &iv,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn upsample_nearest1d(&self, layout: &Layout, sz: usize) -> Result<Self> {
        let (b, c, _l) = layout.shape().dims3()?;
        let out_dims = [b, c, sz];
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(b * c * sz, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "upsample_nearest1d")?;
        let ov = out.contiguous_view(&out_dims, "upsample_nearest1d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().upsample_nearest_1d(
                &xv,
                &[sz as i64],
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn upsample_nearest2d(&self, layout: &Layout, h: usize, w: usize) -> Result<Self> {
        let (b, c, _ih, _iw) = layout.shape().dims4()?;
        let out_dims = [b, c, h, w];
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(b * c * h * w, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "upsample_nearest2d")?;
        let ov = out.contiguous_view(&out_dims, "upsample_nearest2d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().upsample_nearest_2d(
                &xv,
                &[h as i64, w as i64],
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn upsample_bilinear2d(
        &self,
        layout: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let (b, c, _ih, _iw) = layout.shape().dims4()?;
        let out_dims = [b, c, h, w];
        let x = self.contiguous_storage(layout)?;
        let out = self.device.alloc_storage(b * c * h * w, self.dtype)?;
        let xv = x.contiguous_view(layout.dims(), "upsample_bilinear2d")?;
        let ov = out.contiguous_view(&out_dims, "upsample_bilinear2d")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().upsample_bilinear_2d(
                &xv,
                &[h as i64, w as i64],
                align_corners,
                scale_h.unwrap_or(0.0),
                scale_w.unwrap_or(0.0),
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        let n = ids_l.shape().elem_count();
        if n == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let idx = ids.ensure_i64_index(ids_l, "gather")?;
        let out = self.device.alloc_storage(n, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "gather")?;
        let iv = idx.contiguous_view(ids_l.dims(), "gather")?;
        let ov = out.contiguous_view(ids_l.dims(), "gather")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().gather(
                &xv,
                dim as i64,
                &iv,
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if ids_l.shape().elem_count() == 0 {
            return Ok(());
        }
        let idx = ids.ensure_i64_index(ids_l, "scatter_set")?;
        let src_c = src.contiguous_storage(src_l)?;
        let dv = self.view_from_layout(l, "scatter_set")?;
        let iv = idx.contiguous_view(ids_l.dims(), "scatter_set")?;
        let sv = src_c.contiguous_view(src_l.dims(), "scatter_set")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().inplace_scatter(
                &dv,
                dim as i64,
                &iv,
                &sv,
                0,
                ws,
                self.device.rt.default_stream(),
            )
        })
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        if ids_l.shape().elem_count() == 0 {
            return Ok(());
        }
        let idx = ids.ensure_i64_index(ids_l, "scatter_add_set")?;
        let src_c = src.contiguous_storage(src_l)?;
        let dst_elems = l.shape().elem_count();
        let tmp = self.device.alloc_storage(dst_elems, self.dtype)?;
        let dv = self.view_from_layout(l, "scatter_add_set")?;
        let iv = idx.contiguous_view(ids_l.dims(), "scatter_add_set")?;
        let sv = src_c.contiguous_view(src_l.dims(), "scatter_add_set")?;
        let tv = tmp.contiguous_view(l.dims(), "scatter_add_set")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().scatter_add(
                &dv,
                dim as i64,
                &iv,
                &sv,
                &tv,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().inplace_copy(
                &dv,
                &tv,
                ws,
                self.device.rt.default_stream(),
            )
        })
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        let mut out_dims = l.dims().to_vec();
        let id_len = ids_l.shape().elem_count();
        out_dims[dim] = id_len;
        let out_elems: usize = out_dims.iter().product();
        if out_elems == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let idx = ids.ensure_i64_index(ids_l, "index_select")?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "index_select")?;
        let iv = idx.contiguous_view(&[id_len], "index_select")?;
        let ov = out.contiguous_view(&out_dims, "index_select")?;
        self.device.with_ws(|ws| {
            self.device.rt.ops().index_select(
                &xv,
                dim as i64,
                &iv,
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let out_elems = l.shape().elem_count();
        if out_elems == 0 {
            return self.device.alloc_storage(0, self.dtype);
        }
        let x = self.contiguous_storage(l)?;
        let idx = ids.ensure_i64_index(ids_l, "index_add")?;
        let src_c = src.contiguous_storage(src_l)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        let xv = x.contiguous_view(l.dims(), "index_add")?;
        let iv = idx.contiguous_view(&[ids_l.shape().elem_count()], "index_add")?;
        let sv = src_c.contiguous_view(src_l.dims(), "index_add")?;
        let ov = out.contiguous_view(l.dims(), "index_add")?;
        let alpha = float_scalar_for_dtype(self.dtype, 1.0);
        self.device.with_ws(|ws| {
            self.device.rt.ops().index_add(
                &xv,
                dim as i64,
                &iv,
                &sv,
                alpha,
                &ov,
                ws,
                self.device.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn matmul(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let out_elems = b * m * n;
        if out_elems == 0 || k == 0 {
            return self.device.zeros_impl(&Shape::from((b, m, n)), self.dtype);
        }
        let lhs_c = self.contiguous_storage(lhs_l)?;
        let rhs_c = rhs.contiguous_storage(rhs_l)?;
        let out = self.device.alloc_storage(out_elems, self.dtype)?;
        if b == 1 {
            let av = lhs_c.contiguous_view(&[m, k], "matmul")?;
            let bv = rhs_c.contiguous_view(&[k, n], "matmul")?;
            let ov = out.contiguous_view(&[m, n], "matmul")?;
            self.device.with_ws(|ws| {
                self.device
                    .rt
                    .ops()
                    .mm(&av, &bv, &ov, 0, ws, self.device.rt.default_stream())
            })?;
        } else {
            let av = lhs_c.contiguous_view(&[b, m, k], "matmul")?;
            let bv = rhs_c.contiguous_view(&[b, k, n], "matmul")?;
            let ov = out.contiguous_view(&[b, m, n], "matmul")?;
            self.device.with_ws(|ws| {
                self.device
                    .rt
                    .ops()
                    .bmm(&av, &bv, &ov, 0, ws, self.device.rt.default_stream())
            })?;
        }
        Ok(out)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        let n = src_l.shape().elem_count();
        if n == 0 {
            return Ok(());
        }
        let elem_bytes = elem_byte_size(self.dtype, "copy_strided_src")?;
        let dt = to_cann_dtype(self.dtype, "copy_strided_src")?;
        let dst_sub = dst
            .require_buf("copy_strided_src")?
            .subslice(dst_offset * elem_bytes, n * elem_bytes)
            .map_err(map_err)?;
        let dv = TensorView::contiguous(dst_sub, dims_to_i64(src_l.dims()), dt).map_err(map_err)?;
        let sv = self.view_from_layout(src_l, "copy_strided_src")?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .inplace_copy(&dv, &sv, ws, self.device.rt.default_stream())
        })
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        self.device.bind_thread()?;
        if d1 == 0 || d2 == 0 {
            return Ok(());
        }
        let elem_bytes = elem_byte_size(self.dtype, "copy2d")?;
        if d1 == 1 || (src_s == d2 && dst_s == d2) {
            let copy_bytes = d1 * d2 * elem_bytes;
            let src_sub = self
                .require_buf("copy2d")?
                .subslice(src_o * elem_bytes, copy_bytes)
                .map_err(map_err)?;
            let dst_sub = dst
                .require_buf("copy2d")?
                .subslice(dst_o * elem_bytes, copy_bytes)
                .map_err(map_err)?;
            return self
                .device
                .rt
                .d2d_async(&dst_sub, &src_sub, self.device.rt.default_stream())
                .map_err(map_err);
        }
        let dt = to_cann_dtype(self.dtype, "copy2d")?;
        let src_span = (d1 - 1) * src_s + d2;
        let dst_span = (d1 - 1) * dst_s + d2;
        let src_sub = self
            .require_buf("copy2d")?
            .subslice(src_o * elem_bytes, src_span * elem_bytes)
            .map_err(map_err)?;
        let dst_sub = dst
            .require_buf("copy2d")?
            .subslice(dst_o * elem_bytes, dst_span * elem_bytes)
            .map_err(map_err)?;
        let sv = TensorView::with_strides(
            src_sub,
            vec![d1 as i64, d2 as i64],
            vec![src_s as i64, 1],
            dt,
        )
        .map_err(map_err)?;
        let dv = TensorView::with_strides(
            dst_sub,
            vec![d1 as i64, d2 as i64],
            vec![dst_s as i64, 1],
            dt,
        )
        .map_err(map_err)?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .inplace_copy(&dv, &sv, ws, self.device.rt.default_stream())
        })
    }

    fn const_set(&mut self, val: Scalar, l: &Layout) -> Result<()> {
        if l.shape().elem_count() == 0 {
            return Ok(());
        }
        let dv = self.view_from_layout(l, "const_set")?;
        let sc = candle_scalar_to_cann(val)?;
        self.device.with_ws(|ws| {
            self.device
                .rt
                .ops()
                .inplace_fill_scalar(&dv, sc, ws, self.device.rt.default_stream())
        })
    }
}
