use velta_cann::{DType as CannDType, TensorView};

use super::storage::CannStorage;
use super::utils::{candle_scalar_to_cann, dims_to_i64, elem_byte_size, float_scalar_for_dtype, to_cann_dtype};
use super::{cann_msg, map_err};
use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::scalar::Scalar;
use crate::{DType, Error, Layout, Result, Shape};

pub(super) fn reduce_op(
    storage: &CannStorage,
    op: ReduceOp,
    layout: &Layout,
    dims: &[usize],
) -> Result<CannStorage> {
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
            _ => storage.dtype,
        };
        return storage.device.zeros_impl(&Shape::from(dst_dims), out_dt);
    }
    let x = storage.contiguous_storage(layout)?;
    let xv = x.contiguous_view(src_dims, op.name())?;
    let dims_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
    let cann_dt = to_cann_dtype(storage.dtype, op.name())?;
    let rt = storage.device.runtime();

    match op {
        ReduceOp::Sum => {
            let out = storage.device.alloc_storage(dst_elems, storage.dtype)?;
            let ov = out.contiguous_view(&dst_dims, "sum")?;
            storage.device.with_ws(|ws| {
                rt.ops()
                    .reduce_sum(&xv, &dims_i64, true, cann_dt, &ov, ws, rt.default_stream())
            })?;
            Ok(out)
        }
        ReduceOp::Min => {
            let out = storage.device.alloc_storage(dst_elems, storage.dtype)?;
            let ov = out.contiguous_view(&dst_dims, "min")?;
            storage
                .device
                .with_ws(|ws| rt.ops().amin(&xv, &dims_i64, true, &ov, ws, rt.default_stream()))?;
            Ok(out)
        }
        ReduceOp::Max => {
            let out = storage.device.alloc_storage(dst_elems, storage.dtype)?;
            let ov = out.contiguous_view(&dst_dims, "max")?;
            storage
                .device
                .with_ws(|ws| rt.ops().amax(&xv, &dims_i64, true, &ov, ws, rt.default_stream()))?;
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
            let tmp_i64 = storage.device.alloc_storage(dst_elems, DType::I64)?;
            let tv = tmp_i64.contiguous_view(&dst_dims, op.name())?;
            storage.device.with_ws(|ws| match op {
                ReduceOp::ArgMin => rt.ops().argmin(&xv, dim, true, &tv, ws, rt.default_stream()),
                ReduceOp::ArgMax => rt.ops().argmax(&xv, dim, true, &tv, ws, rt.default_stream()),
                _ => unreachable!(),
            })?;
            let out = storage.device.alloc_storage(dst_elems, DType::U32)?;
            let ov = out.contiguous_view(&dst_dims, op.name())?;
            storage.device.with_ws(|ws| {
                rt.ops()
                    .cast(&tv, CannDType::U32, &ov, ws, rt.default_stream())
            })?;
            Ok(out)
        }
    }
}

pub(super) fn cmp(
    lhs: &CannStorage,
    op: CmpOp,
    rhs: &CannStorage,
    lhs_l: &Layout,
    rhs_l: &Layout,
) -> Result<CannStorage> {
    let n = lhs_l.shape().elem_count();
    if n == 0 {
        return lhs.device.alloc_storage(0, DType::U8);
    }
    if lhs.dtype == DType::U32 {
        // CANN 9.2.1 comparison ops omit DT_UINT32; widen losslessly to I64.
        let lhs_i64 = lhs.to_dtype(lhs_l, DType::I64)?;
        let rhs_i64 = rhs.to_dtype(rhs_l, DType::I64)?;
        let cl_l = Layout::contiguous(lhs_l.shape());
        let cl_r = Layout::contiguous(rhs_l.shape());
        return cmp(&lhs_i64, op, &rhs_i64, &cl_l, &cl_r);
    }
    let dims = dims_to_i64(lhs_l.dims());
    let lv = lhs.view_from_layout(lhs_l, "cmp")?;
    let rv = rhs.view_from_layout(rhs_l, "cmp")?;
    let tmp_bool = lhs.device.alloc_storage(n, DType::U8)?;
    let bv = TensorView::contiguous(
        tmp_bool.require_buf("cmp")?.clone(),
        dims,
        CannDType::Bool,
    )
    .map_err(map_err)?;
    let out = lhs.device.alloc_storage(n, DType::U8)?;
    let ov = out.contiguous_view(lhs_l.dims(), "cmp")?;
    let rt = lhs.device.runtime();
    lhs.device.with_ws(|ws| {
        let ops = rt.ops();
        let s = rt.default_stream();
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

pub(super) fn unary_impl<B: UnaryOpT>(storage: &CannStorage, layout: &Layout) -> Result<CannStorage> {
    match B::NAME {
        "exp" => storage.run_unary_simple(layout, "exp", |o, x, y, w, s| o.exp(x, y, w, s)),
        "log" => storage.run_unary_simple(layout, "log", |o, x, y, w, s| o.log(x, y, w, s)),
        "sin" => storage.run_unary_simple(layout, "sin", |o, x, y, w, s| o.sin(x, y, w, s)),
        "cos" => storage.run_unary_simple(layout, "cos", |o, x, y, w, s| o.cos(x, y, w, s)),
        "abs" => storage.run_unary_simple(layout, "abs", |o, x, y, w, s| o.abs(x, y, w, s)),
        "neg" => storage.run_unary_simple(layout, "neg", |o, x, y, w, s| o.neg(x, y, w, s)),
        "recip" => {
            storage.run_unary_simple(layout, "recip", |o, x, y, w, s| o.reciprocal(x, y, w, s))
        }
        "sqr" => storage.run_unary_simple(layout, "sqr", |o, x, y, w, s| o.mul(x, x, y, w, s)),
        "sqrt" => storage.run_unary_simple(layout, "sqrt", |o, x, y, w, s| o.sqrt(x, y, w, s)),
        "gelu" => storage.run_unary_simple(layout, "gelu", |o, x, y, w, s| o.gelu(x, y, w, s)),
        "erf" => storage.run_unary_simple(layout, "erf", |o, x, y, w, s| o.erf(x, y, w, s)),
        "relu" => storage.run_unary_simple(layout, "relu", |o, x, y, w, s| o.relu(x, y, w, s)),
        "silu" => storage.run_unary_simple(layout, "silu", |o, x, y, w, s| o.silu(x, y, w, s)),
        "tanh" => storage.run_unary_simple(layout, "tanh", |o, x, y, w, s| o.tanh(x, y, w, s)),
        "floor" => storage.run_unary_simple(layout, "floor", |o, x, y, w, s| o.floor(x, y, w, s)),
        "ceil" => storage.run_unary_simple(layout, "ceil", |o, x, y, w, s| o.ceil(x, y, w, s)),
        "round" => {
            // Match Candle CPU (`f32::round`) / CUDA (`roundf`) half-away-from-zero semantics:
            // `sign(x) * floor(abs(x) + 0.5)` (aclnnRound uses IEEE-754 round-half-to-even).
            let n = layout.shape().elem_count();
            if n == 0 {
                return storage.device.alloc_storage(0, storage.dtype);
            }
            let x = storage.contiguous_storage(layout)?;
            let tmp1 = storage.device.alloc_storage(n, storage.dtype)?;
            let tmp2 = storage.device.alloc_storage(n, storage.dtype)?;
            let out = storage.device.alloc_storage(n, storage.dtype)?;
            let xv = x.contiguous_view(layout.dims(), "round")?;
            let t1v = tmp1.contiguous_view(layout.dims(), "round")?;
            let t2v = tmp2.contiguous_view(layout.dims(), "round")?;
            let ov = out.contiguous_view(layout.dims(), "round")?;
            let half_sc = float_scalar_for_dtype(storage.dtype, 0.5);
            let one_sc = float_scalar_for_dtype(storage.dtype, 1.0);
            let rt = storage.device.runtime();
            storage.device.with_ws(|ws| {
                let ops = rt.ops();
                let s = rt.default_stream();
                ops.abs(&xv, &t1v, ws, s)?;
                ops.adds(&t1v, half_sc, one_sc, &t2v, ws, s)?;
                ops.floor(&t2v, &t1v, ws, s)?;
                ops.sign(&xv, &t2v, ws, s)?;
                ops.mul(&t2v, &t1v, &ov, ws, s)
            })?;
            Ok(out)
        }
        "sign" => storage.run_unary_simple(layout, "sign", |o, x, y, w, s| o.sign(x, y, w, s)),
        "gelu_erf" => {
            // Exact erf GELU: 0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))
            let n = layout.shape().elem_count();
            if n == 0 {
                return storage.device.alloc_storage(0, storage.dtype);
            }
            let x = storage.contiguous_storage(layout)?;
            let tmp1 = storage.device.alloc_storage(n, storage.dtype)?;
            let tmp2 = storage.device.alloc_storage(n, storage.dtype)?;
            let out = storage.device.alloc_storage(n, storage.dtype)?;
            let xv = x.contiguous_view(layout.dims(), "gelu_erf")?;
            let t1v = tmp1.contiguous_view(layout.dims(), "gelu_erf")?;
            let t2v = tmp2.contiguous_view(layout.dims(), "gelu_erf")?;
            let ov = out.contiguous_view(layout.dims(), "gelu_erf")?;
            let one_sc = float_scalar_for_dtype(storage.dtype, 1.0);
            let rt = storage.device.runtime();
            storage.device.with_ws(|ws| {
                let ops = rt.ops();
                let s = rt.default_stream();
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

pub(super) fn binary_impl<B: BinaryOpT>(
    lhs: &CannStorage,
    rhs: &CannStorage,
    lhs_l: &Layout,
    rhs_l: &Layout,
) -> Result<CannStorage> {
    match B::NAME {
        "add" => lhs.run_binary_simple(rhs, lhs_l, rhs_l, "add", |o, l, r, y, w, s| {
            o.add(l, r, 1.0, y, w, s)
        }),
        "sub" => lhs.run_binary_simple(rhs, lhs_l, rhs_l, "sub", |o, l, r, y, w, s| {
            o.sub(l, r, 1.0, y, w, s)
        }),
        "mul" => lhs.run_binary_simple(rhs, lhs_l, rhs_l, "mul", |o, l, r, y, w, s| {
            o.mul(l, r, y, w, s)
        }),
        "div" => lhs.run_binary_simple(rhs, lhs_l, rhs_l, "div", |o, l, r, y, w, s| {
            o.div(l, r, y, w, s)
        }),
        "maximum" => lhs.run_binary_simple(rhs, lhs_l, rhs_l, "maximum", |o, l, r, y, w, s| {
            o.maximum(l, r, y, w, s)
        }),
        "minimum" => lhs.run_binary_simple(rhs, lhs_l, rhs_l, "minimum", |o, l, r, y, w, s| {
            o.minimum(l, r, y, w, s)
        }),
        other => Err(cann_msg(format!("unsupported binary op '{other}'"))),
    }
}

pub(super) fn where_cond(
    cond: &CannStorage,
    layout: &Layout,
    t: &CannStorage,
    t_l: &Layout,
    f: &CannStorage,
    f_l: &Layout,
) -> Result<CannStorage> {
    let n = t_l.shape().elem_count();
    if n == 0 {
        return cond.device.alloc_storage(0, t.dtype);
    }
    if t.dtype == DType::U32 {
        // CANN 9.2.1 aclnnSWhere may omit DT_UINT32; widen losslessly to I64.
        let t_i64 = t.to_dtype(t_l, DType::I64)?;
        let f_i64 = f.to_dtype(f_l, DType::I64)?;
        let cl_t = Layout::contiguous(t_l.shape());
        let cl_f = Layout::contiguous(f_l.shape());
        let res_i64 = where_cond(cond, layout, &t_i64, &cl_t, &f_i64, &cl_f)?;
        return res_i64.to_dtype(&cl_t, DType::U32);
    }
    let (cond_storage, cond_dims) = cond.ensure_bool_tensor(layout, "where_cond")?;
    let cv = TensorView::contiguous(
        cond_storage.require_buf("where_cond")?.clone(),
        cond_dims,
        CannDType::Bool,
    )
    .map_err(map_err)?;
    let tv = t.view_from_layout(t_l, "where_cond")?;
    let fv = f.view_from_layout(f_l, "where_cond")?;
    let out = cond.device.alloc_storage(n, t.dtype)?;
    let ov = out.contiguous_view(t_l.dims(), "where_cond")?;
    let rt = cond.device.runtime();
    cond.device
        .with_ws(|ws| rt.ops().s_where(&cv, &tv, &fv, &ov, ws, rt.default_stream()))?;
    Ok(out)
}

pub(super) fn affine(storage: &CannStorage, layout: &Layout, mul: f64, add: f64) -> Result<CannStorage> {
    let n = layout.shape().elem_count();
    if n == 0 {
        return storage.device.alloc_storage(0, storage.dtype);
    }
    let x = storage.contiguous_storage(layout)?;
    let scaled = storage.device.alloc_storage(n, storage.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "affine")?;
    let sv = scaled.contiguous_view(layout.dims(), "affine")?;
    let rt = storage.device.runtime();
    storage
        .device
        .with_ws(|ws| rt.ops().muls(&xv, mul as f32, &sv, ws, rt.default_stream()))?;
    if add == 0.0 {
        return Ok(scaled);
    }
    let out = storage.device.alloc_storage(n, storage.dtype)?;
    let ov = out.contiguous_view(layout.dims(), "affine")?;
    let add_sc = float_scalar_for_dtype(storage.dtype, add);
    let alpha_sc = float_scalar_for_dtype(storage.dtype, 1.0);
    storage.device.with_ws(|ws| {
        rt.ops()
            .adds(&sv, add_sc, alpha_sc, &ov, ws, rt.default_stream())
    })?;
    Ok(out)
}

pub(super) fn powf(storage: &CannStorage, layout: &Layout, alpha: f64) -> Result<CannStorage> {
    let n = layout.shape().elem_count();
    if n == 0 {
        return storage.device.alloc_storage(0, storage.dtype);
    }
    let x = storage.contiguous_storage(layout)?;
    let out = storage.device.alloc_storage(n, storage.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "powf")?;
    let ov = out.contiguous_view(layout.dims(), "powf")?;
    let exp_sc = float_scalar_for_dtype(storage.dtype, alpha);
    let rt = storage.device.runtime();
    storage.device.with_ws(|ws| {
        rt.ops()
            .pow_tensor_scalar(&xv, exp_sc, &ov, ws, rt.default_stream())
    })?;
    Ok(out)
}

pub(super) fn elu(storage: &CannStorage, layout: &Layout, alpha: f64) -> Result<CannStorage> {
    let n = layout.shape().elem_count();
    if n == 0 {
        return storage.device.alloc_storage(0, storage.dtype);
    }
    let x = storage.contiguous_storage(layout)?;
    let out = storage.device.alloc_storage(n, storage.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "elu")?;
    let ov = out.contiguous_view(layout.dims(), "elu")?;
    let a_sc = float_scalar_for_dtype(storage.dtype, alpha);
    let one_sc = float_scalar_for_dtype(storage.dtype, 1.0);
    let rt = storage.device.runtime();
    storage.device.with_ws(|ws| {
        rt.ops()
            .elu(&xv, a_sc, one_sc, one_sc, &ov, ws, rt.default_stream())
    })?;
    Ok(out)
}

pub(super) fn matmul(
    lhs: &CannStorage,
    rhs: &CannStorage,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs_l: &Layout,
    rhs_l: &Layout,
) -> Result<CannStorage> {
    let out_elems = b * m * n;
    if out_elems == 0 || k == 0 {
        return lhs.device.zeros_impl(&Shape::from((b, m, n)), lhs.dtype);
    }
    let lhs_c = lhs.contiguous_storage(lhs_l)?;
    let rhs_c = rhs.contiguous_storage(rhs_l)?;
    let out = lhs.device.alloc_storage(out_elems, lhs.dtype)?;
    let rt = lhs.device.runtime();
    if b == 1 {
        let av = lhs_c.contiguous_view(&[m, k], "matmul")?;
        let bv = rhs_c.contiguous_view(&[k, n], "matmul")?;
        let ov = out.contiguous_view(&[m, n], "matmul")?;
        lhs.device
            .with_ws(|ws| rt.ops().mm(&av, &bv, &ov, 0, ws, rt.default_stream()))?;
    } else {
        let av = lhs_c.contiguous_view(&[b, m, k], "matmul")?;
        let bv = rhs_c.contiguous_view(&[b, k, n], "matmul")?;
        let ov = out.contiguous_view(&[b, m, n], "matmul")?;
        lhs.device
            .with_ws(|ws| rt.ops().bmm(&av, &bv, &ov, 0, ws, rt.default_stream()))?;
    }
    Ok(out)
}

pub(super) fn copy_strided_src(
    src: &CannStorage,
    dst: &mut CannStorage,
    dst_offset: usize,
    src_l: &Layout,
) -> Result<()> {
    let n = src_l.shape().elem_count();
    if n == 0 {
        return Ok(());
    }
    let elem_bytes = elem_byte_size(src.dtype, "copy_strided_src")?;
    let dt = to_cann_dtype(src.dtype, "copy_strided_src")?;
    let dst_sub = dst
        .require_buf("copy_strided_src")?
        .subslice(dst_offset * elem_bytes, n * elem_bytes)
        .map_err(map_err)?;
    let dv = TensorView::contiguous(dst_sub, dims_to_i64(src_l.dims()), dt).map_err(map_err)?;
    let sv = src.view_from_layout(src_l, "copy_strided_src")?;
    let rt = src.device.runtime();
    src.device
        .with_ws(|ws| rt.ops().inplace_copy(&dv, &sv, ws, rt.default_stream()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn copy2d(
    src: &CannStorage,
    dst: &mut CannStorage,
    d1: usize,
    d2: usize,
    src_s: usize,
    dst_s: usize,
    src_o: usize,
    dst_o: usize,
) -> Result<()> {
    src.device.bind_thread()?;
    if d1 == 0 || d2 == 0 {
        return Ok(());
    }
    let elem_bytes = elem_byte_size(src.dtype, "copy2d")?;
    let rt = src.device.runtime();
    if d1 == 1 || (src_s == d2 && dst_s == d2) {
        let copy_bytes = d1 * d2 * elem_bytes;
        let src_sub = src
            .require_buf("copy2d")?
            .subslice(src_o * elem_bytes, copy_bytes)
            .map_err(map_err)?;
        let dst_sub = dst
            .require_buf("copy2d")?
            .subslice(dst_o * elem_bytes, copy_bytes)
            .map_err(map_err)?;
        return rt
            .d2d_async(&dst_sub, &src_sub, rt.default_stream())
            .map_err(map_err);
    }
    let dt = to_cann_dtype(src.dtype, "copy2d")?;
    let src_span = (d1 - 1) * src_s + d2;
    let dst_span = (d1 - 1) * dst_s + d2;
    let src_sub = src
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
    src.device
        .with_ws(|ws| rt.ops().inplace_copy(&dv, &sv, ws, rt.default_stream()))
}

pub(super) fn const_set(dst: &mut CannStorage, val: Scalar, l: &Layout) -> Result<()> {
    if l.shape().elem_count() == 0 {
        return Ok(());
    }
    let dv = dst.view_from_layout(l, "const_set")?;
    let sc = candle_scalar_to_cann(val)?;
    let rt = dst.device.runtime();
    dst.device
        .with_ws(|ws| rt.ops().inplace_fill_scalar(&dv, sc, ws, rt.default_stream()))
}
