use velta_cann::{DType as CannDType, DeviceBuffer, TensorView, WorkspaceArena};

use super::device::CannDevice;
use super::utils::{
    bytes_to_cpu_storage, checked_byte_len, dims_to_i64, elem_byte_size,
    required_storage_elems, to_cann_dtype,
};
use super::{cann_msg, map_err, ops, spatial};
use crate::backend::{BackendDevice, BackendStorage};
use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::scalar::Scalar;
use crate::{CpuStorage, DType, Layout, Result};

#[derive(Debug)]
pub struct CannStorage {
    buf: Option<DeviceBuffer>,
    pub(super) device: CannDevice,
    pub(super) count: usize,
    pub(super) dtype: DType,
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

    pub(super) fn require_buf(&self, op: &'static str) -> Result<&DeviceBuffer> {
        self.buf
            .as_ref()
            .ok_or_else(|| cann_msg(format!("{op}: unexpectedly empty CannStorage")))
    }

    pub(super) fn contiguous_view(&self, shape: &[usize], op: &'static str) -> Result<TensorView> {
        let dt = to_cann_dtype(self.dtype, op)?;
        let dims = dims_to_i64(shape);
        let buf = self.require_buf(op)?.clone();
        TensorView::contiguous(buf, dims, dt).map_err(map_err)
    }

    pub(super) fn view_from_layout(&self, layout: &Layout, op: &'static str) -> Result<TensorView> {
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

    pub(super) fn contiguous_storage(&self, layout: &Layout) -> Result<Self> {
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

    pub(super) fn ensure_i64_index(&self, layout: &Layout, op: &'static str) -> Result<Self> {
        let contig = self.contiguous_storage(layout)?;
        if contig.dtype == DType::I64 {
            Ok(contig)
        } else {
            let cl = Layout::contiguous(layout.shape());
            contig.to_dtype(&cl, DType::I64).map_err(|e| {
                cann_msg(format!(
                    "{op}: failed converting indices {:?} -> I64: {e}",
                    contig.dtype
                ))
            })
        }
    }

    pub(super) fn ensure_bool_tensor(
        &self,
        layout: &Layout,
        op: &'static str,
    ) -> Result<(CannStorage, Vec<i64>)> {
        let contig = self.contiguous_storage(layout)?;
        let n = layout.shape().elem_count();
        let dims = dims_to_i64(layout.dims());
        let src_view = contig.contiguous_view(layout.dims(), op)?;
        let bool_storage = self.device.alloc_storage(n, DType::U8)?;
        let bool_buf = bool_storage.require_buf(op)?.clone();
        let bool_view = TensorView::contiguous(bool_buf, dims.clone(), CannDType::Bool)
            .map_err(map_err)?;
        let rt = self.device.runtime();
        self.device
            .with_ws(|ws| rt.ops().cast(&src_view, CannDType::Bool, &bool_view, ws, rt.default_stream()))?;
        Ok((bool_storage, dims))
    }

    pub(super) fn run_unary_simple(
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
        let rt = self.device.runtime();
        self.device
            .with_ws(|ws| call(&rt.ops(), &xv, &ov, ws, rt.default_stream()))?;
        Ok(out)
    }

    pub(super) fn run_binary_simple(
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
        let rt = self.device.runtime();
        self.device
            .with_ws(|ws| call(&rt.ops(), &lv, &rv, &ov, ws, rt.default_stream()))?;
        Ok(out)
    }
}

impl BackendStorage for CannStorage {
    type Device = CannDevice;

    fn try_clone(&self, _layout: &Layout) -> Result<Self> {
        self.device.bind_thread()?;
        let dst = self.device.alloc_storage(self.count, self.dtype)?;
        let rt = self.device.runtime();
        if let (Some(src_buf), Some(dst_buf)) = (&self.buf, &dst.buf) {
            rt.d2d_async(dst_buf, src_buf, rt.default_stream())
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
        self.device.runtime().d2h(&mut bytes, buf).map_err(map_err)?;
        Ok(bytes_to_cpu_storage(bytes, self.dtype))
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        ops::affine(self, layout, mul, add)
    }

    fn powf(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        ops::powf(self, layout, alpha)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        ops::elu(self, layout, alpha)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, dims: &[usize]) -> Result<Self> {
        ops::reduce_op(self, op, layout, dims)
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        ops::cmp(self, op, rhs, lhs_l, rhs_l)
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
        let rt = self.device.runtime();
        self.device
            .with_ws(|ws| rt.ops().cast(&xv, dst_dt, &ov, ws, rt.default_stream()))?;
        Ok(out)
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        ops::unary_impl::<B>(self, layout)
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        ops::binary_impl::<B>(self, rhs, lhs_l, rhs_l)
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        ops::where_cond(self, layout, t, t_l, f, f_l)
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv1D,
    ) -> Result<Self> {
        spatial::conv1d(self, l, kernel, kernel_l, params)
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose1D,
    ) -> Result<Self> {
        spatial::conv_transpose1d(self, l, kernel, kernel_l, params)
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConv2D,
    ) -> Result<Self> {
        spatial::conv2d(self, l, kernel, kernel_l, params)
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &ParamsConvTranspose2D,
    ) -> Result<Self> {
        spatial::conv_transpose2d(self, l, kernel, kernel_l, params)
    }

    fn avg_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        spatial::avg_pool2d(self, layout, kernel_size, stride)
    }

    fn max_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        spatial::max_pool2d(self, layout, kernel_size, stride)
    }

    fn upsample_nearest1d(&self, layout: &Layout, sz: usize) -> Result<Self> {
        spatial::upsample_nearest1d(self, layout, sz)
    }

    fn upsample_nearest2d(&self, layout: &Layout, h: usize, w: usize) -> Result<Self> {
        spatial::upsample_nearest2d(self, layout, h, w)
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
        spatial::upsample_bilinear2d(self, layout, h, w, align_corners, scale_h, scale_w)
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        spatial::gather(self, l, ids, ids_l, dim)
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
        spatial::scatter_set(self, l, ids, ids_l, src, src_l, dim)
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
        spatial::scatter_add_set(self, l, ids, ids_l, src, src_l, dim)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        spatial::index_select(self, ids, l, ids_l, dim)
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
        spatial::index_add(self, l, ids, ids_l, src, src_l, dim)
    }

    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        ops::matmul(self, rhs, bmnk, lhs_l, rhs_l)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        ops::copy_strided_src(self, dst, dst_offset, src_l)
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
        ops::copy2d(self, dst, d1, d2, src_s, dst_s, src_o, dst_o)
    }

    fn const_set(&mut self, val: Scalar, l: &Layout) -> Result<()> {
        ops::const_set(self, val, l)
    }
}
