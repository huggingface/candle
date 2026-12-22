//! ONNX Resize. Sampling is separable, so each axis needs only a 1-D table
//! of input coordinates, indices and (for linear or cubic) interpolation weights.

use super::{get_attr_opt, onnx::NodeProto};
use candle::{bail, DType, Device, Result, Tensor};

fn checked_size(factors: impl IntoIterator<Item = usize>) -> Result<usize> {
    factors
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| candle::Error::Msg("Resize workspace size overflow".into()))
}

fn workspace<T>(len: usize) -> Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(candle::Error::wrap)?;
    Ok(buffer)
}

struct Axis {
    dim: usize,
    input: usize,
    output: usize,
    // A supplied scale must survive rounding of the output extent.
    scale: Option<f32>,
    roi: (f64, f64),
}

impl Axis {
    fn scale(&self) -> f64 {
        self.scale
            .map(f64::from)
            .unwrap_or_else(|| self.output as f64 / self.input as f64)
    }

    fn coordinates(&self, transform: &str) -> Result<Vec<f64>> {
        let before = self.input as f64;
        let after = self.output as f64;
        let (start, end) = self.roi;
        let project = |x: f64| match self.scale {
            Some(scale) => (x as f32 / scale) as f64,
            // Avoid rounding a computed scale at half-way ties.
            None => x * before / after,
        };
        let mut coords = workspace(self.output)?;
        for i in 0..self.output {
            let x = i as f64;
            let source = match transform {
                "half_pixel" => project(x + 0.5) - 0.5,
                "pytorch_half_pixel" if self.output == 1 => 0.,
                "pytorch_half_pixel" => project(x + 0.5) - 0.5,
                "half_pixel_symmetric" => {
                    // Keep the specified offset calculation in float32. Reassociating
                    // it can move the coordinate across an integer before floor/ceil.
                    let scale = self.scale() as f32;
                    let adjustment = after as f32 / (before as f32 * scale);
                    let offset = 0.5 * before as f32 * (1. - adjustment);
                    (offset as f64 + (x + 0.5) / scale as f64 - 0.5) as f32 as f64
                }
                "asymmetric" => project(x),
                "align_corners" if self.output == 1 => 0.,
                "align_corners" => x * (before - 1.) / (after - 1.),
                "tf_crop_and_resize" => {
                    let t = if self.output == 1 {
                        0.5
                    } else {
                        x / (after - 1.)
                    };
                    (start + t * (end - start)) * (before - 1.)
                }
                _ => bail!("Unsupported Resize coordinate_transformation_mode: {transform}"),
            };
            coords.push(source);
        }
        Ok(coords)
    }

    fn nearest(&self, x: &Tensor, coords: &[f64], rounding: &str) -> Result<Tensor> {
        let mut indices = workspace(self.output)?;
        for &pos in coords {
            let index = match rounding {
                "round_prefer_floor" => (pos - 0.5).ceil(),
                "round_prefer_ceil" => (pos + 0.5).floor(),
                "ceil" => pos.ceil(),
                "floor" => pos.floor(),
                _ => bail!("Unsupported Resize nearest_mode: {rounding}"),
            };
            indices.push(index.clamp(0., (self.input - 1) as f64) as i64);
        }
        let indices = Tensor::from_vec(indices, self.output, x.device())?;
        x.index_select(&indices, self.dim)
    }
}

struct Filter {
    // Linear interpolation has no cubic coefficient.
    cubic: Option<f64>,
    antialias: bool,
    exclude_outside: bool,
}

impl Filter {
    fn weight(&self, distance: f64) -> f64 {
        let t = distance.abs();
        match self.cubic {
            None => (1. - t).max(0.),
            Some(a) if t <= 1. => ((a + 2.) * t - (a + 3.)) * t * t + 1.,
            Some(a) if t < 2. => a * (((t - 5.) * t + 8.) * t - 4.),
            Some(_) => 0.,
        }
    }

    fn taps(&self, axis: &Axis) -> Result<(usize, f64)> {
        // Antialiasing stretches the filter when downsampling.
        let shrink = if self.antialias {
            axis.scale().min(1.)
        } else {
            1.
        };
        let support = if self.cubic.is_some() { 2. } else { 1. };
        let radius = (support / shrink).ceil() as usize;
        Ok((checked_size([2, radius])?, shrink))
    }

    fn apply(&self, x: &Tensor, axis: &Axis, coords: &[f64]) -> Result<Tensor> {
        let (width, shrink) = self.taps(axis)?;
        let radius = (width / 2) as i64;
        let len = checked_size([axis.output, width])?;
        let mut indices = workspace(len)?;
        let mut weights = workspace(len)?;
        for &pos in coords {
            let first = weights.len();
            let center = pos.floor() as i64;
            for j in center + 1 - radius..=center + radius {
                let index = j.clamp(0, axis.input as i64 - 1);
                let w = if self.exclude_outside && index != j {
                    0.
                } else {
                    self.weight((pos - j as f64) * shrink)
                };
                indices.push(index);
                weights.push(w);
            }
            let total: f64 = weights[first..].iter().sum();
            if total == 0. {
                bail!("Resize has no contributing pixels on axis {}", axis.dim)
            }
            for w in &mut weights[first..] {
                *w /= total;
            }
        }

        // Gather all samples for this axis, then reduce the new tap dimension.
        let dim = axis.dim;
        let indices = Tensor::from_vec(indices, len, x.device())?;
        let mut shape = x.dims().to_vec();
        shape[dim] = axis.output;
        shape.insert(dim + 1, width);
        let samples = x.index_select(&indices, dim)?.reshape(shape)?;
        let mut weight_shape = vec![1; x.rank() + 1];
        weight_shape[dim] = axis.output;
        weight_shape[dim + 1] = width;
        let weights = Tensor::from_vec(weights, weight_shape, &Device::Cpu)?
            .to_dtype(x.dtype())?
            .to_device(x.device())?;
        samples.broadcast_mul(&weights)?.sum(dim + 1)
    }
}

fn resize_axes(
    node: &NodeProto,
    input: &Tensor,
    roi: Option<&Tensor>,
    scales: Option<&Tensor>,
    sizes: Option<&Tensor>,
) -> Result<Vec<Axis>> {
    let axes = get_attr_opt::<[i64]>(node, "axes")?.unwrap_or(&[0, 1, 2, 3]);
    if axes.len() > input.rank() {
        bail!("Resize has more axes than input dimensions")
    }
    // An empty scales tensor is used as a placeholder for sizes in opset 11.
    enum Extent {
        Scale(f32),
        Size(i64),
    }
    let extents: Vec<_> = match (scales.filter(|s| s.elem_count() != 0), sizes) {
        (Some(v), None) => v.to_vec1::<f32>()?.into_iter().map(Extent::Scale).collect(),
        (None, Some(v)) => v.to_vec1::<i64>()?.into_iter().map(Extent::Size).collect(),
        _ => bail!("Resize expects exactly one of scales or sizes"),
    };
    if extents.len() != axes.len() {
        bail!(
            "Resize expected {} scales or sizes, got {}",
            axes.len(),
            extents.len()
        )
    }
    let roi = roi
        .map(|r| r.to_dtype(DType::F64)?.to_vec1::<f64>())
        .transpose()?;
    if let Some(roi) = &roi {
        if roi.len() != axes.len() * 2 || roi.iter().any(|v| !v.is_finite()) {
            bail!("Resize expects a pair of finite ROI coordinates per axis")
        }
    }
    let mut seen = [false; 4];
    let mut plan = Vec::with_capacity(axes.len());
    for (i, (&axis, extent)) in axes.iter().zip(extents).enumerate() {
        let dim = input.normalize_axis(axis)?;
        if seen[dim] {
            bail!("Duplicate Resize axis {dim}")
        }
        seen[dim] = true;
        let before = input.dim(dim)?;
        let (output, scale) = match extent {
            Extent::Size(size) => (usize::try_from(size).map_err(candle::Error::wrap)?, None),
            Extent::Scale(scale) => {
                if !scale.is_finite() || scale <= 0. {
                    bail!("Invalid Resize scale {scale}")
                }
                ((before as f32 * scale) as usize, Some(scale))
            }
        };
        if before == 0 && output != 0 {
            bail!("Cannot resize an empty axis to a non-empty axis")
        }
        plan.push(Axis {
            dim,
            input: before,
            output,
            scale,
            roi: roi.as_ref().map_or((0., 1.), |v| (v[i], v[i + axes.len()])),
        });
    }

    let policy = get_attr_opt::<str>(node, "keep_aspect_ratio_policy")?.unwrap_or("stretch");
    if policy != "stretch" {
        if sizes.is_none() || plan.iter().any(|axis| axis.input == 0) {
            bail!("Resize aspect ratio adjustment requires sizes and non-empty input axes")
        }
        let combine = match policy {
            "not_larger" => f64::min,
            "not_smaller" => f64::max,
            _ => bail!("Unsupported Resize keep_aspect_ratio_policy: {policy}"),
        };
        if let Some(scale) = plan.iter().map(Axis::scale).reduce(combine) {
            for axis in &mut plan {
                axis.output = (axis.input as f64 * scale).round() as usize;
                axis.scale = Some(scale as f32);
            }
        }
    }
    Ok(plan)
}

pub(super) fn eval(
    node: &NodeProto,
    input: &Tensor,
    roi: Option<&Tensor>,
    scales: Option<&Tensor>,
    sizes: Option<&Tensor>,
) -> Result<Tensor> {
    if input.rank() != 4 {
        bail!("Unsupported rank for Resize: {}", input.rank());
    }
    let transform =
        get_attr_opt::<str>(node, "coordinate_transformation_mode")?.unwrap_or("half_pixel");
    let mode = get_attr_opt::<str>(node, "mode")?.unwrap_or("nearest");
    let rounding = get_attr_opt::<str>(node, "nearest_mode")?.unwrap_or("round_prefer_floor");
    let filter = match mode {
        "nearest" => None,
        "linear" | "cubic" => Some(Filter {
            cubic: if mode == "cubic" {
                Some(
                    get_attr_opt::<f32>(node, "cubic_coeff_a")?
                        .copied()
                        .unwrap_or(-0.75) as f64,
                )
            } else {
                None
            },
            antialias: get_attr_opt::<i64>(node, "antialias")? == Some(&1),
            exclude_outside: get_attr_opt::<i64>(node, "exclude_outside")? == Some(&1),
        }),
        _ => bail!("Unsupported Resize mode: {mode}"),
    };
    let crop = transform == "tf_crop_and_resize";
    if crop && roi.is_none() {
        bail!("Resize tf_crop_and_resize requires a region of interest")
    }
    let axes = resize_axes(node, input, roi.filter(|_| crop), scales, sizes)?;
    let mut shape = input.dims().to_vec();
    for axis in &axes {
        shape[axis.dim] = axis.output;
    }
    if checked_size(shape.iter().copied())? == 0 {
        // Contiguous strides are computed from right to left even for an empty tensor.
        checked_size(shape.iter().rev().copied())?;
        return Tensor::zeros(shape, input.dtype(), input.device());
    }

    let dtype = match (filter.is_some(), input.dtype()) {
        (true, DType::F16) => DType::F32,
        (false, ty) | (true, ty @ (DType::F32 | DType::F64)) => ty,
        (_, ty) => bail!("Unsupported {mode} Resize dtype: {ty:?}"),
    };

    // A separable resize may grow one axis before shrinking another. Check
    // every intermediate tensor and its sampling tables before allocating.
    let mut elements = checked_size(input.dims().iter().copied())?;
    checked_size([elements, dtype.size_in_bytes()])?;
    for axis in &axes {
        if axis.scale() == 1. && !crop {
            continue;
        }
        let width = match &filter {
            Some(filter) => filter.taps(axis)?.0,
            None => 1,
        };
        elements = checked_size([elements / axis.input, axis.output])?;
        checked_size([elements, width, dtype.size_in_bytes()])?;
        checked_size([axis.output, width, std::mem::size_of::<f64>()])?;
    }

    let mut output = input.contiguous()?.to_dtype(dtype)?;
    for axis in axes {
        if axis.scale() == 1. && !crop {
            continue;
        }
        let mut coords = axis.coordinates(transform)?;
        let mut outside = workspace(if crop { axis.output } else { 0 })?;
        if crop {
            for pos in &mut coords {
                let extrapolate = *pos < 0. || *pos > (axis.input - 1) as f64;
                outside.push(u8::from(extrapolate));
                if extrapolate {
                    *pos = 0.;
                }
            }
        }
        output = match &filter {
            None => axis.nearest(&output, &coords, rounding)?,
            Some(filter) => filter.apply(&output, &axis, &coords)?,
        };
        if outside.contains(&1) {
            let mut shape = vec![1; input.rank()];
            shape[axis.dim] = axis.output;
            let mask =
                Tensor::from_vec(outside, shape, input.device())?.broadcast_as(output.shape())?;
            let fill = get_attr_opt::<f32>(node, "extrapolation_value")?
                .copied()
                .unwrap_or(0.);
            let fill = Tensor::new(fill, input.device())?
                .to_dtype(output.dtype())?
                .broadcast_as(output.shape())?;
            output = mask.where_cond(&fill, &output)?;
        }
    }
    output.to_dtype(input.dtype())
}
