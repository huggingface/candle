//! ONNX pooling with arbitrary spatial rank.
use super::{get_attr, get_attr_opt};
use crate::onnx::NodeProto;
use candle::{bail, DType, Error, Result, Tensor};

/// Window positions in padded coordinates along one spatial axis.
struct Axis {
    kernel: usize,
    stride: usize,
    dilation: usize,
    left: usize,
    right: usize,
    output: usize,
}

impl Axis {
    fn windows(
        &self,
        input: &Tensor,
        dim: usize,
        max: bool,
        include_pad: bool,
        indices: &mut Option<Tensor>,
    ) -> Result<Tensor> {
        let size = input.dim(dim)?;
        let mut offsets = Vec::new();
        let mut counts = Vec::new();
        let mut padded = false;
        let width = self
            .output
            .checked_mul(self.kernel)
            .ok_or_else(|| Error::Msg("pooling window size overflow".into()))?;
        offsets.try_reserve_exact(width).map_err(Error::wrap)?;
        for i in 0..self.output {
            let start = i * self.stride;
            // Only taps in [first, end) refer to the unpadded input.
            let first = self.left.saturating_sub(start).div_ceil(self.dilation);
            let remaining = self.left + size - start;
            let end = remaining.div_ceil(self.dilation).min(self.kernel);
            if first >= end {
                bail!("pooling window contains no input values along axis {dim}")
            }
            // A ceil-mode window may extend past the declared right pad.
            // Positions added only by rounding never count toward the mean.
            let count = if include_pad {
                remaining
                    .saturating_add(self.right)
                    .div_ceil(self.dilation)
                    .min(self.kernel)
            } else {
                end - first
            };
            counts.push(count as i64);
            for tap in 0..self.kernel {
                if !max && !(first..end).contains(&tap) {
                    // AveragePool shares one zero slice between all padded taps.
                    offsets.push(size as i64);
                    padded = true;
                } else {
                    // For MaxPool repeat the nearest valid tap. This preserves
                    // original indices even on ties at the dtype minimum.
                    let k = tap.clamp(first, end - 1);
                    offsets.push((start + k * self.dilation - self.left) as i64);
                }
            }
        }

        let offsets = Tensor::from_vec(offsets, width, input.device())?;
        let mut shape = input.dims().to_vec();
        shape[dim] = self.output;
        shape.insert(dim + 1, self.kernel);
        let select = |t: &Tensor| {
            t.contiguous()?
                .index_select(&offsets, dim)?
                .reshape(shape.as_slice())
        };
        let values = if padded {
            select(&input.pad_with_zeros(dim, 0, 1)?)?
        } else {
            select(input)?
        };
        let taps = dim + 1;
        if max {
            if let Some(ids) = indices {
                let winners = values.argmax_keepdim(taps)?;
                *ids = select(ids)?.gather(&winners, taps)?.squeeze(taps)?;
                values.gather(&winners, taps)?.squeeze(taps)
            } else {
                values.max(taps)
            }
        } else if !padded || counts.iter().all(|&count| count as usize == self.kernel) {
            values.mean(taps)
        } else {
            let mut shape = vec![1; input.rank()];
            shape[dim] = self.output;
            let counts =
                Tensor::from_vec(counts, shape, input.device())?.to_dtype(input.dtype())?;
            values.sum(taps)?.broadcast_div(&counts)
        }
    }
}

fn pool_axes(node: &NodeProto, input: &Tensor) -> Result<Vec<Axis>> {
    let kernel = get_attr::<[i64]>(node, "kernel_shape")?;
    let n = kernel.len();
    if n == 0 || input.rank() != n + 2 {
        bail!(
            "pooling kernel {kernel:?} incompatible with input shape {:?}",
            input.shape()
        )
    }
    let strides = get_attr_opt::<[i64]>(node, "strides")?;
    let dilations = get_attr_opt::<[i64]>(node, "dilations")?;
    let pads = get_attr_opt::<[i64]>(node, "pads")?;
    let auto_pad = get_attr_opt::<str>(node, "auto_pad")?.unwrap_or("NOTSET");
    let ceil = get_attr_opt::<i64>(node, "ceil_mode")?.copied() == Some(1);
    if pads.is_some() && auto_pad != "NOTSET" {
        bail!("pooling cannot specify both pads and auto_pad")
    }
    for (name, attr, len, min) in [
        ("kernel_shape", Some(kernel), n, 1),
        ("strides", strides, n, 1),
        ("dilations", dilations, n, 1),
        ("pads", pads, 2 * n, 0),
    ] {
        if let Some(v) = attr {
            if v.len() != len || v.iter().any(|&x| x < min || usize::try_from(x).is_err()) {
                bail!("invalid pooling {name}: {v:?}")
            }
        }
    }

    let overflow = || Error::Msg("pooling dimensions overflow".into());
    let mut axes = Vec::with_capacity(n);
    for (i, &k) in kernel.iter().enumerate() {
        let size = input.dim(i + 2)?;
        let kernel = k as usize;
        let stride = strides.map_or(1, |v| v[i] as usize);
        let dilation = dilations.map_or(1, |v| v[i] as usize);
        let extent = (kernel - 1)
            .checked_mul(dilation)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(overflow)?;
        if size == 0 {
            bail!("empty pooling input on spatial axis {i}")
        }
        let (left, right, output) = match auto_pad {
            "SAME_UPPER" | "SAME_LOWER" => {
                let output = size.div_ceil(stride);
                let remaining = size - (output - 1) * stride;
                let total = extent.saturating_sub(remaining);
                let left = if auto_pad == "SAME_UPPER" {
                    total / 2
                } else {
                    total.div_ceil(2)
                };
                (left, total - left, output)
            }
            "VALID" | "NOTSET" => {
                let (left, right) = pads.map_or((0, 0), |v| (v[i] as usize, v[i + n] as usize));
                let end = size.checked_add(left).ok_or_else(overflow)?;
                let round = if ceil && auto_pad == "NOTSET" {
                    stride - 1
                } else {
                    0
                };
                let padded = end
                    .checked_add(right)
                    .and_then(|n| n.checked_add(round))
                    .ok_or_else(overflow)?;
                if extent > padded {
                    bail!("pooling kernel exceeds padded input on spatial axis {i}")
                }
                // A ceil-mode window cannot start entirely in the right pad.
                let output = ((padded - extent) / stride + 1).min(end.div_ceil(stride));
                (left, right, output)
            }
            other => bail!("unsupported pooling auto_pad {other}"),
        };
        axes.push(Axis {
            kernel,
            stride,
            dilation,
            left,
            right,
            output,
        });
    }
    Ok(axes)
}

pub(super) fn pool(
    node: &NodeProto,
    input: &Tensor,
    with_indices: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let max = node.op_type == "MaxPool";
    let axes = pool_axes(node, input)?;
    let include_pad = get_attr_opt::<i64>(node, "count_include_pad")?.copied() == Some(1);

    if let [h, w] = axes.as_slice() {
        let valid = |a: &Axis, size: usize| {
            a.dilation == 1
                && a.left == 0
                && size >= a.kernel
                && (size - a.kernel) / a.stride + 1 == a.output
        };
        if !with_indices && valid(h, input.dim(2)?) && valid(w, input.dim(3)?) {
            let kernel = (h.kernel, w.kernel);
            let strides = (h.stride, w.stride);
            let pooled = if max {
                input.max_pool2d_with_stride(kernel, strides)?
            } else {
                input.avg_pool2d_with_stride(kernel, strides)?
            };
            return Ok((pooled, None));
        }
    }

    let mut indices = if with_indices {
        let ids = Tensor::arange(0i64, input.elem_count() as i64, input.device())?;
        let ids = match get_attr_opt::<i64>(node, "storage_order")?
            .copied()
            .unwrap_or(0)
        {
            0 => ids.reshape(input.dims())?,
            1 => {
                // Column-major order reverses spatial strides within each N,C pair.
                let mut shape = input.dims().to_vec();
                shape[2..].reverse();
                let axes = (0..2).chain((2..input.rank()).rev()).collect::<Vec<_>>();
                ids.reshape(shape)?.permute(axes)?
            }
            order => bail!("invalid MaxPool storage_order {order}"),
        };
        Some(ids)
    } else {
        None
    };
    let mut values = if !max && matches!(input.dtype(), DType::F16 | DType::BF16) {
        input.to_dtype(DType::F32)?
    } else {
        input.clone()
    };
    // Both reductions are separable. Processing the last axis first also
    // preserves row-major tie breaking without expanding a full N-D window.
    for (i, axis) in axes.iter().enumerate().rev() {
        values = axis.windows(&values, i + 2, max, include_pad, &mut indices)?;
    }
    Ok((values.to_dtype(input.dtype())?, indices))
}
