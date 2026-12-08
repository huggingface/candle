use candle_core::{test_device, DType, Device, IndexOp, Result, Tensor};

fn matmul(device: &Device) -> Result<()> {
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let a = Tensor::from_slice(&data, (2, 2), device)?;
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = Tensor::from_slice(&data, (2, 2), device)?;

    let c = a.matmul(&b)?;
    assert_eq!(c.to_vec2::<f32>()?, &[[7.0f32, 10.0], [15.0, 22.0]]);

    let data = vec![1.0f32, 2.0];
    let a = Tensor::from_slice(&data, (2, 1), device)?;
    let data = vec![3.0f32, 4.0];
    let b = Tensor::from_slice(&data, (1, 2), device)?;
    let c = a.matmul(&b)?;
    assert_eq!(c.to_vec2::<f32>()?, &[&[3.0, 4.0], &[6.0, 8.0]]);

    let data: Vec<_> = (0..6).map(|i| i as f32).collect();
    let a = Tensor::from_slice(&data, (2, 3), device)?;
    let data: Vec<_> = (0..6).map(|i| (i + 2) as f32).collect();
    let b = Tensor::from_slice(&data, (3, 2), device)?;
    let c = a.matmul(&b)?;
    assert_eq!(c.to_vec2::<f32>()?, &[&[16., 19.], &[52., 64.]]);

    let data: Vec<_> = (0..12).map(|i| i as f32).collect();
    let a = Tensor::from_slice(&data, (2, 2, 3), device)?;
    let data: Vec<_> = (0..12).map(|i| (i + 2) as f32).collect();
    let b = Tensor::from_slice(&data, (2, 3, 2), device)?;
    let expected = [[[16., 19.], [52., 64.]], [[214., 235.], [304., 334.]]];

    let c = a.matmul(&b)?;
    assert_eq!(c.to_vec3::<f32>()?, &expected);

    // Also perform the matmul on contiguous transposed versions.
    let a_tt = a.t()?.contiguous()?.t()?;
    assert!(!a_tt.is_contiguous());
    assert_eq!(a.dims(), a_tt.dims());
    assert_eq!(a_tt.stride(), &[6, 1, 2]);

    let b_tt = b.t()?.contiguous()?.t()?;
    assert!(!b_tt.is_contiguous());
    assert_eq!(b.dims(), b_tt.dims());
    assert_eq!(b_tt.stride(), &[6, 1, 3]);

    assert_eq!(a_tt.matmul(&b)?.to_vec3::<f32>()?, &expected);
    assert_eq!(a.matmul(&b_tt)?.to_vec3::<f32>()?, &expected);
    assert_eq!(a_tt.matmul(&b_tt)?.to_vec3::<f32>()?, &expected);
    Ok(())
}

fn matmul_bf16(device: &Device) -> Result<()> {
    if !device.supports_bf16() {
        return Ok(());
    }
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let a = Tensor::from_slice(&data, (2, 2), device)?.to_dtype(DType::BF16)?;
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = Tensor::from_slice(&data, (2, 2), device)?.to_dtype(DType::BF16)?;

    let c = a.matmul(&b)?.to_dtype(DType::F32)?;
    assert_eq!(c.to_vec2::<f32>()?, &[[7.0f32, 10.0], [15.0, 22.0]]);
    Ok(())
}

fn broadcast_matmul(device: &Device) -> Result<()> {
    let lhs = Tensor::randn(0f32, 1f32, (3, 1, 4, 5), device)?;
    let rhs = Tensor::randn(0f32, 1f32, (6, 5, 2), device)?;
    let out = lhs.broadcast_matmul(&rhs)?;
    assert_eq!(out.dims(), &[3, 6, 4, 2]);
    for idx1 in 0..3 {
        for idx2 in 0..6 {
            let out = out.i((idx1, idx2))?;
            let lhs = lhs.i((idx1, 0))?;
            let rhs = rhs.i(idx2)?;
            let out2 = lhs.matmul(&rhs);
            let sum_diff2 = (out - out2)?.sqr()?.sum_all()?;
            // With cuda, we see errors of up to ~1e-12.
            assert!(sum_diff2.to_vec0::<f32>()? < 1e-6)
        }
    }
    Ok(())
}

// A stride-zero batch dim on the lhs, as produced by `broadcast_as`, must give the same
// result as materializing that batch. The batches of rhs cannot be folded into the columns
// of one matmul the way a batch-invariant rhs folds into the rows, so this exercises the
// per-batch loop.
fn broadcast_matmul_stride_zero_lhs(device: &Device) -> Result<()> {
    for (b, m, n, k) in [(32, 32, 32, 32), (3, 1, 2, 5), (4, 2, 3, 1), (2, 5, 1, 3)] {
        let lhs = Tensor::randn(0f32, 1f32, (1, m, k), device)?;
        let rhs = Tensor::randn(0f32, 1f32, (b, k, n), device)?;

        let out = lhs.broadcast_as((b, m, k))?.matmul(&rhs)?;
        assert_eq!(out.dims(), &[b, m, n]);

        // Every batch is the same lhs against that batch of rhs.
        let lhs = lhs.i(0)?;
        for idx in 0..b {
            let diff = (out.i(idx)? - lhs.matmul(&rhs.i(idx)?)?)?
                .sqr()?
                .sum_all()?;
            assert!(diff.to_vec0::<f32>()? < 1e-6, "batch {idx} differs");
        }
    }
    Ok(())
}

fn zero_matmul(device: &Device) -> Result<()> {
    let lhs = Tensor::zeros((2, 0), DType::F32, device)?;
    let rhs = Tensor::zeros((0, 3), DType::F32, device)?;
    let output = lhs.matmul(&rhs)?;
    assert_eq!(output.dims(), &[2, 3]);
    assert_eq!(output.to_vec2::<f32>()?, &[[0., 0., 0.], [0., 0., 0.]]);

    let lhs = Tensor::zeros((2, 3, 4), DType::F32, device)?
        .transpose(1, 2)?
        .narrow(1, 0, 0)?;
    let rhs = Tensor::zeros((2, 4, 3), DType::F32, device)?
        .transpose(1, 2)?
        .narrow(2, 0, 0)?;
    assert!(!lhs.is_contiguous());
    assert!(!rhs.is_contiguous());
    assert_eq!(lhs.dims(), &[2, 0, 3]);
    assert_eq!(rhs.dims(), &[2, 3, 0]);
    assert_eq!(lhs.matmul(&rhs)?.dims(), &[2, 0, 0]);
    Ok(())
}

fn assert_matmul_error(
    device: &Device,
    lhs: (&[usize], DType),
    rhs: (&[usize], DType),
    expected: &str,
) -> Result<()> {
    let lhs = Tensor::zeros(lhs.0, lhs.1, device)?;
    let rhs = Tensor::zeros(rhs.0, rhs.1, device)?;
    let err = lhs.matmul(&rhs).unwrap_err();
    assert!(
        err.to_string().starts_with(expected),
        "unexpected error: {err}"
    );
    Ok(())
}

fn zero_matmul_validation(device: &Device) -> Result<()> {
    use DType::{F16, F32};

    let shape_error = "shape mismatch in matmul";
    assert_matmul_error(device, (&[0, 2], F32), (&[3, 4], F16), shape_error)?;
    assert_matmul_error(device, (&[2, 3], F32), (&[4, 0], F32), shape_error)?;
    assert_matmul_error(device, (&[0, 2, 3], F32), (&[1, 3, 4], F32), shape_error)?;
    assert_matmul_error(
        device,
        (&[0, 2], F32),
        (&[2, 3], F16),
        "dtype mismatch in matmul",
    )?;
    Ok(())
}

fn zero_matmul_device_validation(device: &Device) -> Result<()> {
    if device.is_cpu() {
        return Ok(());
    }
    let lhs = Tensor::zeros((0, 2), DType::F32, &Device::Cpu)?;
    let rhs = Tensor::zeros((2, 3), DType::F16, device)?;
    let err = lhs.matmul(&rhs).unwrap_err();
    assert!(
        err.to_string().starts_with("device mismatch in matmul"),
        "unexpected error: {err}"
    );
    Ok(())
}

// A rank-2 rhs is broadcast over the batch dims only, which `broadcast_matmul` folds into a
// single 2D matmul instead of copying the rhs. Check the folded path against the per-batch
// products it stands for, contiguous lhs (folded) and non-contiguous lhs (fallback) alike.
fn broadcast_matmul_rank2_rhs(device: &Device) -> Result<()> {
    let rhs = Tensor::randn(0f32, 1f32, (5, 2), device)?;
    for lhs in [
        Tensor::randn(0f32, 1f32, (3, 4, 5), device)?,
        Tensor::randn(0f32, 1f32, (3, 6, 4, 5), device)?,
        Tensor::randn(0f32, 1f32, (1, 1, 5), device)?,
        Tensor::randn(0f32, 1f32, (3, 5, 4), device)?.transpose(1, 2)?,
    ] {
        let out = lhs.broadcast_matmul(&rhs)?;
        let mut dims = lhs.dims().to_vec();
        let n = dims.len();
        dims[n - 1] = 2;
        assert_eq!(out.dims(), dims.as_slice());
        // Same product, computed the way the doc comment describes it.
        let batch: usize = lhs.dims()[..n - 2].iter().product();
        let (m, k) = (lhs.dims()[n - 2], lhs.dims()[n - 1]);
        let flat = lhs.reshape((batch, m, k))?;
        let out = out.reshape((batch, m, 2))?;
        for b in 0..batch {
            let diff = (out.i(b)? - flat.i(b)?.matmul(&rhs)?)?.sqr()?.sum_all()?;
            assert!(diff.to_vec0::<f32>()? < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn tensor_dot() -> Result<()> {
    let lhs = Tensor::new(&[1., 2., 3.], &Device::Cpu)?;
    let rhs = Tensor::new(&[4., 5., 6.], &Device::Cpu)?;
    let expected = Tensor::new(32., &Device::Cpu)?;
    let dot_ret = lhs.dot(&rhs)?;
    candle_core::test_utils::assert_tensor_eq(&dot_ret, &expected)?;
    Ok(())
}

#[test]
fn tensor_mv() -> Result<()> {
    let mat = Tensor::new(&[[1., 2., 3.], [4., 5., 6.]], &Device::Cpu)?;
    let vec = Tensor::new(&[1., 1., 1.], &Device::Cpu)?;
    let expected = Tensor::new(&[6., 15.], &Device::Cpu)?;
    let mv_ret = mat.mv(&vec)?;
    candle_core::test_utils::assert_tensor_eq(&mv_ret, &expected)?;
    Ok(())
}

// https://github.com/huggingface/candle/issues/1948
fn squeeze_mm(device: &Device) -> Result<()> {
    let seq_len = 8_usize;
    let a = Tensor::zeros((1, seq_len, 16), DType::F32, device)?;
    let x = a.i((.., seq_len - 1, ..))?;
    let w = Tensor::zeros((32, 16), DType::F32, device)?.t()?;
    let x = x.matmul(&w)?;
    assert_eq!(x.dims(), &[1, 32]);
    Ok(())
}

// https://github.com/huggingface/candle/issues/1992
fn mm_layout(device: &Device) -> Result<()> {
    let a = Tensor::arange(0f32, 16f32, device)?.reshape((1, 1, 4, 4))?;
    let b = Tensor::arange(0f32, 8f32, device)?.reshape((1, 1, 4, 2))?;
    let mm1 = a.matmul(&b)?;
    // Forces the layout to be:
    // shape: [1, 1, 4, 2], stride: [8, 2, 2, 1], start_offset: 0
    // This is still a contiguous matrix but matmul checks are only the two last dimensions have
    // non 1 sizes but matmul check may be reluctant to handle it.
    let b = b.transpose(1, 2)?.force_contiguous()?.transpose(1, 2)?;
    let mm2 = a.matmul(&b)?;
    let diff = (mm1 - mm2)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    assert_eq!(diff, 0.);
    Ok(())
}

// https://github.com/huggingface/candle/issues/2373
fn matmul_padded_leading_dim(device: &Device) -> Result<()> {
    // Exact SAM MaskDecoder reproducer: [64, 7, 256] -> i((.., idx, ..)) produces
    // Layout { shape: [64, 256], stride: [1792, 1], start_offset: idx * 256 }.
    // Includes both idx = 1 (issue repro) and idx = 6 (very last slice at allocation boundary).
    let src = Tensor::rand(-1f32, 1f32, (64, 7, 256), device)?;
    let w = Tensor::rand(-1f32, 1f32, (256, 256), device)?.t()?;
    for idx in [0usize, 1, 6] {
        let slice = src.i((.., idx, ..))?;
        assert_eq!(slice.dims(), &[64, 256]);
        assert_eq!(slice.stride(), &[1792, 1]);
        assert_eq!(slice.layout().start_offset(), idx * 256);
        assert!(!slice.is_contiguous());

        let got = slice.matmul(&w)?;
        let expected = slice.contiguous()?.matmul(&w)?;
        let diff = (&got - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff < 1e-4,
            "SAM repro idx={idx} max diff {diff} exceeds tolerance"
        );
    }

    // Both lhs and rhs with padded leading dims, plus transposed (OP_T) padded views and non-zero offsets.
    let a_full = Tensor::rand(-1f32, 1f32, (8, 13), device)?;
    let b_full = Tensor::rand(-1f32, 1f32, (9, 11), device)?;
    // OP_N x OP_N (padded row strides)
    let a_nn = a_full.narrow(1, 3, 5)?; // shape [8, 5], stride [13, 1], offset 3
    let b_nn = b_full.narrow(0, 2, 5)?.narrow(1, 4, 6)?; // shape [5, 6], stride [11, 1], offset 26

    // OP_T x OP_N (padded col stride on lhs)
    let a_tn = Tensor::rand(-1f32, 1f32, (5, 14), device)?
        .narrow(1, 4, 8)?
        .t()?; // shape [8, 5], stride [1, 14], offset 4

    // OP_N x OP_T (padded col stride on rhs)
    let b_nt = Tensor::rand(-1f32, 1f32, (6, 12), device)?
        .narrow(1, 5, 5)?
        .t()?; // shape [5, 6], stride [1, 12], offset 5
    for (name, lhs, rhs) in [
        ("nn", &a_nn, &b_nn),
        ("tn", &a_tn, &b_nn),
        ("nt", &a_nn, &b_nt),
        ("tt", &a_tn, &b_nt),
    ] {
        assert!(!lhs.is_contiguous() || !rhs.is_contiguous());
        let got = lhs.matmul(rhs)?;
        let expected = lhs.contiguous()?.matmul(&rhs.contiguous()?)?;
        let diff = (&got - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "{name}: max diff {diff}");
    }

    // 3D and 4D batched padded layouts with non-zero offsets.
    let a3 = Tensor::rand(-1f32, 1f32, (4, 6, 10), device)?.narrow(2, 3, 5)?;
    let b3 = Tensor::rand(-1f32, 1f32, (4, 5, 9), device)?.narrow(2, 2, 4)?;
    let diff3 = (a3.matmul(&b3)? - a3.contiguous()?.matmul(&b3.contiguous()?)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(diff3 < 1e-4, "3D padded diff {diff3}");

    let a4 = Tensor::rand(-1f32, 1f32, (2, 3, 6, 10), device)?.narrow(3, 4, 5)?;
    let b4 = Tensor::rand(-1f32, 1f32, (2, 3, 5, 9), device)?.narrow(3, 3, 4)?;
    let diff4 = (a4.matmul(&b4)? - a4.contiguous()?.matmul(&b4.contiguous()?)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(diff4 < 1e-4, "4D padded diff {diff4}");

    // Singleton dimensions (m=1, n=1, k=1) with padded strides and non-zero offsets.
    // m=1, padded stride on outer dim:
    let s_m1 = Tensor::rand(-1f32, 1f32, (5, 9), device)?
        .narrow(0, 3, 1)?
        .narrow(1, 2, 4)?; // [1, 4], stride [9, 1]
    let s_b = Tensor::rand(-1f32, 1f32, (4, 7), device)?.narrow(1, 1, 3)?; // [4, 3], stride [7, 1]
    assert!(
        (s_m1.matmul(&s_b)? - s_m1.contiguous()?.matmul(&s_b.contiguous()?)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            < 1e-4
    );

    // n=1, padded stride along k:
    let s_n1 = Tensor::rand(-1f32, 1f32, (4, 7), device)?.narrow(1, 5, 1)?; // [4, 1], stride [7, 1]
    let s_a = Tensor::rand(-1f32, 1f32, (6, 9), device)?.narrow(1, 3, 4)?; // [6, 4], stride [9, 1]
    assert!(
        (s_a.matmul(&s_n1)? - s_a.contiguous()?.matmul(&s_n1.contiguous()?)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            < 1e-4
    );

    // k=1, padded strides on both lhs [6, 1] and rhs [1, 5] (including transposed strided row):
    let s_k1_a = Tensor::rand(-1f32, 1f32, (6, 5), device)?.narrow(1, 4, 1)?; // [6, 1], stride [5, 1]
    let s_k1_b = Tensor::rand(-1f32, 1f32, (5, 7), device)?
        .t()?
        .narrow(0, 6, 1)?; // [1, 5], stride [1, 7]
    assert!(
        (s_k1_a.matmul(&s_k1_b)? - s_k1_a.contiguous()?.matmul(&s_k1_b.contiguous()?)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            < 1e-4
    );

    Ok(())
}

fn matmul_padded_leading_dim_dtypes(device: &Device) -> Result<()> {
    let base_a = Tensor::rand(-1f32, 1f32, (16, 7, 32), device)?;
    let base_b = Tensor::rand(-1f32, 1f32, (32, 48), device)?;

    let mut dtypes: Vec<(DType, f32)> =
        vec![(DType::F32, 1e-4), (DType::F16, 5e-2), (DType::F64, 1e-10)];
    if device.supports_bf16() {
        dtypes.push((DType::BF16, 1e-1));
    }

    for (dtype, tol) in dtypes {
        // Test the very last slice (idx=6) right against the end of the allocation!
        let lhs = base_a.to_dtype(dtype)?.i((.., 6, ..))?;
        let rhs = base_b.to_dtype(dtype)?.narrow(1, 16, 24)?;
        assert_eq!(lhs.dims(), &[16, 32]);
        assert_eq!(lhs.stride(), &[224, 1]);
        assert_eq!(rhs.dims(), &[32, 24]);
        assert_eq!(rhs.stride(), &[48, 1]);

        let got = lhs.matmul(&rhs)?;
        assert_eq!(got.dtype(), dtype);
        let expected = lhs.contiguous()?.matmul(&rhs.contiguous()?)?;
        let diff = (got.to_dtype(DType::F32)? - expected.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff < tol,
            "{dtype:?} padded matmul max diff {diff} >= {tol}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn matmul_cuda_rejects_overlapping_and_unrepresentable_layouts() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let rhs = Tensor::ones((4, 4), DType::F32, &dev)?;

    // Intra-matrix overlapping strides: shape [7, 4], stride [2, 1] -> stride 2 < k=4.
    let overlap_src = Tensor::arange(0f32, 16f32, &dev)?;
    let overlap = overlap_src.unfold(0, 4, 2)?;
    assert_eq!(overlap.dims(), &[7, 4]);
    assert_eq!(overlap.stride(), &[2, 1]);
    assert!(overlap.matmul(&rhs).is_err());

    // Intra-matrix broadcast (stride 0 along a non-singleton matrix dim).
    let bcast_row = Tensor::ones((1, 4), DType::F32, &dev)?.broadcast_as((4, 4))?;
    assert_eq!(bcast_row.stride(), &[0, 1]);
    assert!(bcast_row.matmul(&rhs).is_err());

    let bcast_col = Tensor::ones((4, 1), DType::F32, &dev)?.broadcast_as((4, 4))?;
    assert_eq!(bcast_col.stride(), &[1, 0]);
    assert!(bcast_col.matmul(&rhs).is_err());

    // Intra-matrix broadcast on singleton-col rhs: shape [4, 1], stride [0, 1].
    let bcast_k = Tensor::ones((1, 1), DType::F32, &dev)?.broadcast_as((4, 1))?;
    assert_eq!(bcast_k.stride(), &[0, 1]);
    assert!(rhs.matmul(&bcast_k).is_err());

    // Non-uniform 4D batch strides (narrow along inner batch dim).
    let bad_4d = Tensor::ones((4, 6, 4, 4), DType::F32, &dev)?.narrow(1, 0, 3)?;
    let rhs_4d = Tensor::ones((4, 3, 4, 4), DType::F32, &dev)?;
    assert!(bad_4d.matmul(&rhs_4d).is_err());

    // Stride > 1 on both matrix dims (unrepresentable in cuBLAS).
    let strided_2d = Tensor::arange(0f32, 64f32, &dev)?
        .reshape((8, 8))?
        .unfold(1, 2, 2)? // [8, 4, 2], stride [8, 2, 1]
        .i((..4, .., 0))?; // [4, 4], stride [8, 2] -> both strides > 1!
    assert_eq!(strided_2d.dims(), &[4, 4]);
    assert_eq!(strided_2d.stride(), &[8, 2]);
    assert!(strided_2d.matmul(&rhs).is_err());

    Ok(())
}

#[test]
fn matmul_padded_leading_dim_cpu() -> Result<()> {
    matmul_padded_leading_dim(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn matmul_padded_leading_dim_gpu() -> Result<()> {
    matmul_padded_leading_dim(&Device::new_cuda(0)?)
}

#[test]
fn matmul_padded_leading_dim_dtypes_cpu() -> Result<()> {
    matmul_padded_leading_dim_dtypes(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn matmul_padded_leading_dim_dtypes_gpu() -> Result<()> {
    matmul_padded_leading_dim_dtypes(&Device::new_cuda(0)?)
}

test_device!(matmul, matmul_cpu, matmul_gpu, matmul_metal);
test_device!(
    matmul_bf16,
    matmul_bf16_cpu,
    matmul_bf16_gpu,
    matmul_bf16_metal
);
test_device!(
    broadcast_matmul,
    broadcast_matmul_cpu,
    broadcast_matmul_gpu,
    broadcast_matmul_metal
);
test_device!(
    broadcast_matmul_stride_zero_lhs,
    broadcast_matmul_stride_zero_lhs_cpu,
    broadcast_matmul_stride_zero_lhs_gpu,
    broadcast_matmul_stride_zero_lhs_metal
);
test_device!(
    zero_matmul,
    zero_matmul_cpu,
    zero_matmul_gpu,
    zero_matmul_metal
);
test_device!(
    zero_matmul_validation,
    zero_matmul_validation_cpu,
    zero_matmul_validation_gpu,
    zero_matmul_validation_metal
);
test_device!(
    zero_matmul_device_validation,
    zero_matmul_device_validation_cpu,
    zero_matmul_device_validation_gpu,
    zero_matmul_device_validation_metal
);
test_device!(
    broadcast_matmul_rank2_rhs,
    broadcast_matmul_rank2_rhs_cpu,
    broadcast_matmul_rank2_rhs_gpu,
    broadcast_matmul_rank2_rhs_metal
);
test_device!(squeeze_mm, squeeze_mm_cpu, squeeze_mm_gpu, squeeze_mm_metal);
test_device!(mm_layout, mm_layout_cpu, mm_layout_gpu, mm_layout_metal);
