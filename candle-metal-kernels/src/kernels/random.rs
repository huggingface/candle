use crate::linear_split;
use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError,
    Output, Source,
};

/// Samples using the native u64 in `seed`, then advances it once for nonempty output.
/// Both dispatches use the same encoder so sampling finishes before the update.
#[allow(clippy::too_many_arguments)]
pub fn call_random_uniform(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    min: f32,
    max: f32,
    length: usize,
    seed: &Buffer,
    buffer: &Buffer,
) -> Result<(), MetalKernelError> {
    if min >= max {
        return Err(MetalKernelError::LoadLibraryError(
            "min must be less than max".to_string(),
        ));
    }
    call_random(device, ep, kernels, name, min, max, length, seed, buffer)
}

/// Samples using the native u64 in `seed`, then advances it once for nonempty output.
/// Both dispatches use the same encoder so sampling finishes before the update.
#[allow(clippy::too_many_arguments)]
pub fn call_random_normal(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    mean: f32,
    stddev: f32,
    length: usize,
    seed: &Buffer,
    buffer: &Buffer,
) -> Result<(), MetalKernelError> {
    call_random(
        device, ep, kernels, name, mean, stddev, length, seed, buffer,
    )
}

#[allow(clippy::too_many_arguments)]
fn call_random(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    first_parameter: f32,
    second_parameter: f32,
    length: usize,
    seed: &Buffer,
    buffer: &Buffer,
) -> Result<(), MetalKernelError> {
    if length == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::Random, name)?;
    let advance_seed = kernels.load_pipeline(device, Source::Random, "advance_random_seed")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, length.div_ceil(2));

    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "random {name} elems={length}");

    set_params!(
        encoder,
        (
            length,
            first_parameter,
            second_parameter,
            seed,
            Output::new(buffer)
        )
    );

    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);

    // The seed is read-only while sampling. Tracking the later write inserts a
    // barrier after sampling and another before the next dispatch reads it.
    encoder.set_compute_pipeline_state(&advance_seed);
    set_params!(encoder, (Output::new(seed)));
    let (thread_group_count, thread_group_size) = linear_split(&advance_seed, 1);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}
