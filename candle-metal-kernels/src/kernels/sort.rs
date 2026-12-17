use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    debug_group, metal_label, set_params, DType, Kernels, MetalKernelError, Output, Source,
};
use crate::{Buffer, ComputeCommandEncoder, Device, MTLSize, RESOURCE_OPTIONS};

#[allow(clippy::too_many_arguments)]
pub fn call_arg_sort(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    nrows: usize,
    ncols: usize,
    ncols_pad: usize,
    src: BufferOffset,
    dst: &Buffer,
) -> Result<(), crate::MetalKernelError> {
    // Nothing to sort, and the validation layer of Metal does not accept a dispatch of no
    // threadgroup.
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::Sort, name)?;
    // One thread per (padded) column in a single threadgroup: Metal skips, without any error, a
    // dispatch that asks for more threads than a threadgroup can have and `dst` is not written.
    let max_threads = pipeline.max_total_threads_per_threadgroup();
    if ncols_pad > max_threads {
        return Err(MetalKernelError::InvalidInput(format!(
            "arg_sort of {ncols} columns needs {ncols_pad} threads in a threadgroup, \
             {name} has at most {max_threads}"
        )));
    }
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "arg_sort {name} nrows={nrows} ncols={ncols}");

    set_params!(
        encoder,
        (&src, Output::new(dst), ncols as i64, ncols_pad as i64)
    );

    let thread_group_count = MTLSize {
        width: 1,
        height: nrows,
        depth: 1,
    };
    let thread_group_size = MTLSize {
        width: ncols_pad,
        height: 1,
        depth: 1,
    };

    encoder.set_threadgroup_memory_length(0, (ncols_pad * 4).max(16));
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

fn mlx_dtype_str(dtype: DType) -> &'static str {
    match dtype {
        DType::U8 => "uint8",
        DType::U32 => "uint32",
        DType::I64 => "int64",
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F32 => "float32",
    }
}

fn mlx_order_str(ascending: bool) -> &'static str {
    if ascending {
        ""
    } else {
        "_desc"
    }
}

#[allow(clippy::too_many_arguments)]
fn multi_block_sort(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    ascending: bool,
    bn: usize,
    tn: usize,
    nblocks: usize,
    nrows: usize,
    ncols: usize,
    src: BufferOffset,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    let dtype_str = mlx_dtype_str(dtype);
    let order_str = mlx_order_str(ascending);
    // Do allocations
    let el_count = nrows * ncols;
    let bytes_len = el_count * dtype.size_in_bytes();
    let mut dev_vals_0 = device.new_buffer(bytes_len, RESOURCE_OPTIONS)?;
    metal_label!(dev_vals_0, "mlx_arg_sort dev_vals_0");
    let mut dev_vals_1 = device.new_buffer(bytes_len, RESOURCE_OPTIONS)?;
    metal_label!(dev_vals_1, "mlx_arg_sort dev_vals_1");
    let mut dev_idxs_0 = device.new_buffer(el_count * 4, RESOURCE_OPTIONS)?;
    metal_label!(dev_idxs_0, "mlx_arg_sort dev_idxs_0");
    let mut dev_idxs_1 = device.new_buffer(el_count * 4, RESOURCE_OPTIONS)?;
    metal_label!(dev_idxs_1, "mlx_arg_sort dev_idxs_1");
    let mut block_partitions = device.new_buffer((nrows * (nblocks + 1)) * 4, RESOURCE_OPTIONS)?;
    metal_label!(block_partitions, "mlx_arg_sort block_partitions");
    // Prepare command encoder
    let encoder_guard = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
    // Do blockwise sort
    {
        let name = format!("sort_mbsort{order_str}_{dtype_str}_uint32_bn{bn}_tn{tn}");
        let pipeline = kernels.load_pipeline(device, Source::MlxSort, name)?;
        encoder.set_compute_pipeline_state(&pipeline);
        debug_group!(
            encoder,
            "mlx_arg_sort multi_block block_sort {dtype_str} nrows={nrows} ncols={ncols} blocks={nblocks}"
        );
        set_params!(
            encoder,
            (
                &src,
                &mut dev_vals_0,
                &mut dev_idxs_0,
                /* size_sorted_axis */ ncols as i32,
                /* stride_sorted_axis */ 1i32,
                /* nc_dim */ 1i32,
                /* nc_shape */ nrows as i32,
                /* nc_str */ ncols as i64
            )
        );
        let thread_group_count = MTLSize {
            width: nblocks,
            height: nrows,
            depth: 1,
        };
        let thread_group_size = MTLSize {
            width: bn,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    }
    // Do merges
    let mut ping = false;
    let mut merge_tiles = 2;
    let n_thr_per_group = usize::min(nblocks + 1, 1024);
    let partition_name = format!("partition_mbsort{order_str}_{dtype_str}_uint32_bn{bn}_tn{tn}");
    let merge_name = format!("merge_mbsort{order_str}_{dtype_str}_uint32_bn{bn}_tn{tn}");
    while merge_tiles / 2 < nblocks {
        let (dev_vals_in, dev_vals_out) = if ping {
            (&mut dev_vals_1, &mut dev_vals_0)
        } else {
            (&mut dev_vals_0, &mut dev_vals_1)
        };
        let (dev_idxs_in, dev_idxs_out) = if ping {
            (&mut dev_idxs_1, &mut dev_idxs_0)
        } else {
            (&mut dev_idxs_0, &mut dev_idxs_1)
        };
        ping = !ping;
        // Do partition
        {
            let pipeline =
                kernels.load_pipeline(device, Source::MlxSort, partition_name.clone())?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "mlx_arg_sort multi_block partition {dtype_str} merge_tiles={merge_tiles} blocks={nblocks}"
            );
            set_params!(
                encoder,
                (
                    &mut block_partitions,
                    &*dev_vals_in,
                    &*dev_idxs_in,
                    /* size_sorted_axis */ ncols as i32,
                    /* merge_tiles */ merge_tiles as i32,
                    /* n_blocks */ nblocks as i32
                )
            );
            let thread_group_count = MTLSize {
                width: 1,
                height: nrows,
                depth: 1,
            };
            let thread_group_size = MTLSize {
                width: n_thr_per_group,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
        }
        // Do merge
        {
            let pipeline = kernels.load_pipeline(device, Source::MlxSort, merge_name.clone())?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "mlx_arg_sort multi_block merge {dtype_str} merge_tiles={merge_tiles} blocks={nblocks}"
            );
            set_params!(
                encoder,
                (
                    &block_partitions,
                    &*dev_vals_in,
                    &*dev_idxs_in,
                    Output::new(&*dev_vals_out),
                    Output::new(&*dev_idxs_out),
                    /* size_sorted_axis */ ncols as i32,
                    /* merge_tiles */ merge_tiles as i32,
                    /* n_blocks */ nblocks as i32
                )
            );
            let thread_group_count = MTLSize {
                width: nblocks,
                height: nrows,
                depth: 1,
            };
            let thread_group_size = MTLSize {
                width: bn,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
        }
        merge_tiles *= 2;
    }
    let dev_idxs_out = if ping {
        &mut dev_idxs_1
    } else {
        &mut dev_idxs_0
    };
    // Copy output with appropriate strides. These are indices, u32 whatever the type of the values.
    crate::call_copy2d(
        device,
        encoder,
        kernels,
        crate::copy2d::U32,
        dev_idxs_out,
        dst,
        /* d1 */ nrows,
        /* d2 */ ncols,
        /* src_s */ ncols,
        /* dst_s */ ncols,
        /* src_o_in_bytes */ 0,
        /*dst_o_in_bytes */ 0,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn block_sort(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    ascending: bool,
    bn: usize,
    tn: usize,
    nrows: usize,
    ncols: usize,
    src: BufferOffset,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    let dtype_str = mlx_dtype_str(dtype);
    let order_str = mlx_order_str(ascending);
    let name = format!("carg_block_sort{order_str}_{dtype_str}_uint32_bn{bn}_tn{tn}");
    #[cfg(feature = "debug-labels")]
    let name_for_label = name.clone();
    let pipeline = kernels.load_pipeline(device, Source::MlxSort, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "mlx_arg_sort block {name_for_label} nrows={nrows} ncols={ncols}"
    );
    set_params!(
        encoder,
        (
            &src,
            Output::new(dst),
            ncols as i32,
            1i32,
            1i32,
            ncols as i32,
            ncols as i32
        )
    );
    let thread_group_count = MTLSize {
        width: 1,
        height: nrows,
        depth: 1,
    };
    let thread_group_size = MTLSize {
        width: bn,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// Sorts in ascending order, see [`call_mlx_arg_sort_with_order`].
#[allow(clippy::too_many_arguments)]
pub fn call_mlx_arg_sort(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    nrows: usize,
    ncols: usize,
    src: BufferOffset,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_mlx_arg_sort_with_order(device, ep, kernels, dtype, true, nrows, ncols, src, dst)
}

/// Writes to `dst` the u32 indices that sort each of the `nrows` contiguous rows of `ncols`
/// values of `src`, in ascending order if `ascending` is true and in descending order otherwise.
/// The order of equal values is not specified.
#[allow(clippy::too_many_arguments)]
pub fn call_mlx_arg_sort_with_order(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    ascending: bool,
    nrows: usize,
    ncols: usize,
    src: BufferOffset,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    // Nothing to sort, and Metal cannot create the empty buffers of the sort of several blocks.
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let tn = 8;
    let bn = match ncols.div_ceil(tn) {
        257.. if dtype.size_in_bytes() <= 4 => 512,
        129.. => 256,
        0..129 => 128,
    };
    let n_per_block = bn * tn;
    let n_blocks = ncols.div_ceil(n_per_block);
    if n_blocks > 1 {
        multi_block_sort(
            device, ep, kernels, dtype, ascending, bn, tn, n_blocks, nrows, ncols, src, dst,
        )?
    } else {
        block_sort(
            device, ep, kernels, dtype, ascending, bn, tn, nrows, ncols, src, dst,
        )?
    }
    Ok(())
}
