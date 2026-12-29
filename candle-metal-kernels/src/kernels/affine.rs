use crate::utils::{BufferOffset, EncoderParam, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, DType, Device, Kernels,
    MetalKernelError, Output, Source,
};
use crate::{get_tile_size, linear_split};

fn affine_kernel_names(dtype: DType) -> (&'static str, &'static str) {
    match dtype {
        DType::U8 => ("affine_u8", "affine_u8_strided"),
        DType::U32 => ("affine_u32", "affine_u32_strided"),
        DType::I64 => ("affine_i64", "affine_i64_strided"),
        DType::F16 => ("affine_f16", "affine_f16_strided"),
        DType::BF16 => ("affine_bf16", "affine_bf16_strided"),
        DType::F32 => ("affine_f32", "affine_f32_strided"),
    }
}

struct AffineScalar {
    dtype: DType,
    value: f64,
}

impl EncoderParam for AffineScalar {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        match data.dtype {
            DType::U8 => EncoderParam::set_param(encoder, position, data.value as u8),
            DType::U32 => EncoderParam::set_param(encoder, position, data.value as u32),
            DType::I64 => EncoderParam::set_param(encoder, position, data.value as i64),
            DType::F16 | DType::BF16 | DType::F32 => {
                EncoderParam::set_param(encoder, position, data.value as f32)
            }
        }
    }
}

/// Apply an affine transform, casting scalars to the input type for integer
/// tensors and to f32 for floating-point tensors.
#[allow(clippy::too_many_arguments)]
pub fn call_affine(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    size: usize,
    input: BufferOffset,
    output: &Buffer,
    mul: f64,
    add: f64,
) -> Result<(), MetalKernelError> {
    let name = affine_kernel_names(dtype).0;
    let pipeline = kernels.load_pipeline(device, Source::Affine, name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "affine {name} elems={size}");

    set_params!(
        encoder,
        (
            size,
            AffineScalar { dtype, value: mul },
            AffineScalar { dtype, value: add },
            &input,
            Output::new(output)
        )
    );

    let tile_size = get_tile_size(dtype.size_in_bytes());
    let tiles = size.div_ceil(tile_size);
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, tiles);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// Apply the same transform as [`call_affine`] to a strided input.
#[allow(clippy::too_many_arguments)]
pub fn call_affine_strided(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    shape: &[usize],
    input: BufferOffset,
    input_stride: &[usize],
    output: &Buffer,
    mul: f64,
    add: f64,
) -> Result<(), MetalKernelError> {
    let name = affine_kernel_names(dtype).1;
    let pipeline = kernels.load_pipeline(device, Source::Affine, name)?;
    let size: usize = shape.iter().product();

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "affine_strided {name} elems={size}");

    set_params!(
        encoder,
        (
            size,
            shape.len(),
            shape,
            input_stride,
            AffineScalar { dtype, value: mul },
            AffineScalar { dtype, value: add },
            &input,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, size);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_powf(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    dtype_size: usize,
    size: usize,
    input: BufferOffset,
    output: &Buffer,
    mul: f32,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Affine, name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "powf {name} elems={size}");

    set_params!(encoder, (size, mul, &input, Output::new(output)));

    let tile_size = get_tile_size(dtype_size);
    let tiles = size.div_ceil(tile_size);
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, tiles);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_powf_strided(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    shape: &[usize],
    input: BufferOffset,
    input_stride: &[usize],
    output: &Buffer,
    mul: f32,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Affine, name)?;
    let size: usize = shape.iter().product();

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "powf_strided {name} elems={size}");

    set_params!(
        encoder,
        (
            size,
            shape.len(),
            shape,
            input_stride,
            mul,
            &input,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, size);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_elu(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    dtype_size: usize,
    size: usize,
    input: BufferOffset,
    output: &Buffer,
    mul: f32,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Affine, name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "elu {name} elems={size}");

    set_params!(encoder, (size, mul, &input, Output::new(output)));

    let tile_size = get_tile_size(dtype_size);
    let tiles = size.div_ceil(tile_size);
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, tiles);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_elu_strided(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    shape: &[usize],
    input: BufferOffset,
    input_stride: &[usize],
    output: &Buffer,
    mul: f32,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Affine, name)?;
    let size: usize = shape.iter().product();

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "elu_strided {name} elems={size}");

    set_params!(
        encoder,
        (
            size,
            shape.len(),
            shape,
            input_stride,
            mul,
            &input,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, size);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}
