use super::storage::CannStorage;
use super::utils::float_scalar_for_dtype;
use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use crate::{DType, Layout, Result};

pub(super) fn conv1d(
    input: &CannStorage,
    l: &Layout,
    kernel: &CannStorage,
    kernel_l: &Layout,
    params: &ParamsConv1D,
) -> Result<CannStorage> {
    let out_dims = params.out_dims();
    let out_elems: usize = out_dims.iter().product();
    if out_elems == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let k = kernel.contiguous_storage(kernel_l)?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "conv1d")?;
    let kv = k.contiguous_view(kernel_l.dims(), "conv1d")?;
    let ov = out.contiguous_view(&out_dims, "conv1d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().convolution(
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
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn conv_transpose1d(
    input: &CannStorage,
    l: &Layout,
    kernel: &CannStorage,
    kernel_l: &Layout,
    params: &ParamsConvTranspose1D,
) -> Result<CannStorage> {
    let out_dims = params.out_dims();
    let out_elems: usize = out_dims.iter().product();
    if out_elems == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let k = kernel.contiguous_storage(kernel_l)?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "conv_transpose1d")?;
    let kv = k.contiguous_view(kernel_l.dims(), "conv_transpose1d")?;
    let ov = out.contiguous_view(&out_dims, "conv_transpose1d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().convolution(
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
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn conv2d(
    input: &CannStorage,
    l: &Layout,
    kernel: &CannStorage,
    kernel_l: &Layout,
    params: &ParamsConv2D,
) -> Result<CannStorage> {
    let out_dims = params.out_dims();
    let out_elems: usize = out_dims.iter().product();
    if out_elems == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let k = kernel.contiguous_storage(kernel_l)?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "conv2d")?;
    let kv = k.contiguous_view(kernel_l.dims(), "conv2d")?;
    let ov = out.contiguous_view(&out_dims, "conv2d")?;
    let stride = [params.stride as i64, params.stride as i64];
    let pad = [params.padding as i64, params.padding as i64];
    let dil = [params.dilation as i64, params.dilation as i64];
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().convolution(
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
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn conv_transpose2d(
    input: &CannStorage,
    l: &Layout,
    kernel: &CannStorage,
    kernel_l: &Layout,
    params: &ParamsConvTranspose2D,
) -> Result<CannStorage> {
    let out_dims = params.out_dims();
    let out_elems: usize = out_dims.iter().product();
    if out_elems == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let k = kernel.contiguous_storage(kernel_l)?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "conv_transpose2d")?;
    let kv = k.contiguous_view(kernel_l.dims(), "conv_transpose2d")?;
    let ov = out.contiguous_view(&out_dims, "conv_transpose2d")?;
    let stride = [params.stride as i64, params.stride as i64];
    let pad = [params.padding as i64, params.padding as i64];
    let dil = [params.dilation as i64, params.dilation as i64];
    let opad = [params.output_padding as i64, params.output_padding as i64];
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().convolution(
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
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn avg_pool2d(
    input: &CannStorage,
    layout: &Layout,
    kernel_size: (usize, usize),
    stride: (usize, usize),
) -> Result<CannStorage> {
    let (b, c, h, w) = layout.shape().dims4()?;
    let out_h = (h - kernel_size.0) / stride.0 + 1;
    let out_w = (w - kernel_size.1) / stride.1 + 1;
    let out_dims = [b, c, out_h, out_w];
    let x = input.contiguous_storage(layout)?;
    let out = input.device.alloc_storage(b * c * out_h * out_w, input.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "avg_pool2d")?;
    let ov = out.contiguous_view(&out_dims, "avg_pool2d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().avg_pool2d(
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
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn max_pool2d(
    input: &CannStorage,
    layout: &Layout,
    kernel_size: (usize, usize),
    stride: (usize, usize),
) -> Result<CannStorage> {
    let (b, c, h, w) = layout.shape().dims4()?;
    let out_h = (h - kernel_size.0) / stride.0 + 1;
    let out_w = (w - kernel_size.1) / stride.1 + 1;
    let out_dims = [b, c, out_h, out_w];
    let out_elems = b * c * out_h * out_w;
    let x = input.contiguous_storage(layout)?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let idx = input.device.alloc_storage(out_elems, DType::I32)?;
    let xv = x.contiguous_view(layout.dims(), "max_pool2d")?;
    let ov = out.contiguous_view(&out_dims, "max_pool2d")?;
    let iv = idx.contiguous_view(&out_dims, "max_pool2d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().max_pool2d_with_indices(
            &xv,
            &[kernel_size.0 as i64, kernel_size.1 as i64],
            &[stride.0 as i64, stride.1 as i64],
            &[0, 0],
            &[1, 1],
            false,
            &ov,
            &iv,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn upsample_nearest1d(input: &CannStorage, layout: &Layout, sz: usize) -> Result<CannStorage> {
    let (b, c, _l) = layout.shape().dims3()?;
    let out_dims = [b, c, sz];
    let x = input.contiguous_storage(layout)?;
    let out = input.device.alloc_storage(b * c * sz, input.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "upsample_nearest1d")?;
    let ov = out.contiguous_view(&out_dims, "upsample_nearest1d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops()
            .upsample_nearest_1d(&xv, &[sz as i64], &ov, ws, rt.default_stream())
    })?;
    Ok(out)
}

pub(super) fn upsample_nearest2d(
    input: &CannStorage,
    layout: &Layout,
    h: usize,
    w: usize,
) -> Result<CannStorage> {
    let (b, c, _ih, _iw) = layout.shape().dims4()?;
    let out_dims = [b, c, h, w];
    let x = input.contiguous_storage(layout)?;
    let out = input.device.alloc_storage(b * c * h * w, input.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "upsample_nearest2d")?;
    let ov = out.contiguous_view(&out_dims, "upsample_nearest2d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops()
            .upsample_nearest_2d(&xv, &[h as i64, w as i64], &ov, ws, rt.default_stream())
    })?;
    Ok(out)
}

pub(super) fn upsample_bilinear2d(
    input: &CannStorage,
    layout: &Layout,
    h: usize,
    w: usize,
    align_corners: bool,
    scale_h: Option<f64>,
    scale_w: Option<f64>,
) -> Result<CannStorage> {
    let (b, c, _ih, _iw) = layout.shape().dims4()?;
    let out_dims = [b, c, h, w];
    let x = input.contiguous_storage(layout)?;
    let out = input.device.alloc_storage(b * c * h * w, input.dtype)?;
    let xv = x.contiguous_view(layout.dims(), "upsample_bilinear2d")?;
    let ov = out.contiguous_view(&out_dims, "upsample_bilinear2d")?;
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops().upsample_bilinear_2d(
            &xv,
            &[h as i64, w as i64],
            align_corners,
            scale_h.unwrap_or(0.0),
            scale_w.unwrap_or(0.0),
            &ov,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

pub(super) fn gather(
    input: &CannStorage,
    l: &Layout,
    ids: &CannStorage,
    ids_l: &Layout,
    dim: usize,
) -> Result<CannStorage> {
    let n = ids_l.shape().elem_count();
    if n == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let idx = ids.ensure_i64_index(ids_l, "gather")?;
    let out = input.device.alloc_storage(n, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "gather")?;
    let iv = idx.contiguous_view(ids_l.dims(), "gather")?;
    let ov = out.contiguous_view(ids_l.dims(), "gather")?;
    let rt = input.device.runtime();
    input
        .device
        .with_ws(|ws| rt.ops().gather(&xv, dim as i64, &iv, &ov, ws, rt.default_stream()))?;
    Ok(out)
}

pub(super) fn scatter_set(
    dst: &mut CannStorage,
    l: &Layout,
    ids: &CannStorage,
    ids_l: &Layout,
    src: &CannStorage,
    src_l: &Layout,
    dim: usize,
) -> Result<()> {
    if ids_l.shape().elem_count() == 0 {
        return Ok(());
    }
    let idx = ids.ensure_i64_index(ids_l, "scatter_set")?;
    let src_c = src.contiguous_storage(src_l)?;
    let dv = dst.view_from_layout(l, "scatter_set")?;
    let iv = idx.contiguous_view(ids_l.dims(), "scatter_set")?;
    let sv = src_c.contiguous_view(src_l.dims(), "scatter_set")?;
    let rt = dst.device.runtime();
    dst.device.with_ws(|ws| {
        rt.ops()
            .inplace_scatter(&dv, dim as i64, &iv, &sv, 0, ws, rt.default_stream())
    })
}

pub(super) fn scatter_add_set(
    dst: &mut CannStorage,
    l: &Layout,
    ids: &CannStorage,
    ids_l: &Layout,
    src: &CannStorage,
    src_l: &Layout,
    dim: usize,
) -> Result<()> {
    if ids_l.shape().elem_count() == 0 {
        return Ok(());
    }
    let idx = ids.ensure_i64_index(ids_l, "scatter_add_set")?;
    let src_c = src.contiguous_storage(src_l)?;
    let dst_elems = l.shape().elem_count();
    let tmp = dst.device.alloc_storage(dst_elems, dst.dtype)?;
    let dv = dst.view_from_layout(l, "scatter_add_set")?;
    let iv = idx.contiguous_view(ids_l.dims(), "scatter_add_set")?;
    let sv = src_c.contiguous_view(src_l.dims(), "scatter_add_set")?;
    let tv = tmp.contiguous_view(l.dims(), "scatter_add_set")?;
    let rt = dst.device.runtime();
    dst.device.with_ws(|ws| {
        rt.ops()
            .scatter_add(&dv, dim as i64, &iv, &sv, &tv, ws, rt.default_stream())
    })?;
    dst.device
        .with_ws(|ws| rt.ops().inplace_copy(&dv, &tv, ws, rt.default_stream()))
}

pub(super) fn index_select(
    input: &CannStorage,
    ids: &CannStorage,
    l: &Layout,
    ids_l: &Layout,
    dim: usize,
) -> Result<CannStorage> {
    let mut out_dims = l.dims().to_vec();
    let id_len = ids_l.shape().elem_count();
    out_dims[dim] = id_len;
    let out_elems: usize = out_dims.iter().product();
    if out_elems == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let idx = ids.ensure_i64_index(ids_l, "index_select")?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "index_select")?;
    let iv = idx.contiguous_view(&[id_len], "index_select")?;
    let ov = out.contiguous_view(&out_dims, "index_select")?;
    let rt = input.device.runtime();
    input
        .device
        .with_ws(|ws| rt.ops().index_select(&xv, dim as i64, &iv, &ov, ws, rt.default_stream()))?;
    Ok(out)
}

pub(super) fn index_add(
    input: &CannStorage,
    l: &Layout,
    ids: &CannStorage,
    ids_l: &Layout,
    src: &CannStorage,
    src_l: &Layout,
    dim: usize,
) -> Result<CannStorage> {
    let out_elems = l.shape().elem_count();
    if out_elems == 0 {
        return input.device.alloc_storage(0, input.dtype);
    }
    let x = input.contiguous_storage(l)?;
    let idx = ids.ensure_i64_index(ids_l, "index_add")?;
    let src_c = src.contiguous_storage(src_l)?;
    let out = input.device.alloc_storage(out_elems, input.dtype)?;
    let xv = x.contiguous_view(l.dims(), "index_add")?;
    let iv = idx.contiguous_view(&[ids_l.shape().elem_count()], "index_add")?;
    let sv = src_c.contiguous_view(src_l.dims(), "index_add")?;
    let ov = out.contiguous_view(l.dims(), "index_add")?;
    let alpha = float_scalar_for_dtype(input.dtype, 1.0);
    let rt = input.device.runtime();
    input.device.with_ws(|ws| {
        rt.ops()
            .index_add(&xv, dim as i64, &iv, &sv, alpha, &ov, ws, rt.default_stream())
    })?;
    Ok(out)
}
