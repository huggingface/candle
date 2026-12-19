//! Integration tests for the Vulkan runtime and V1-V4 kernels.
//!
//! Device selection: `CANDLE_VULKAN_TEST_GPU=<n>` (defaults to physical
//! device 0). Never target a `PHYSICAL_DEVICE_TYPE_CPU` (llvmpipe) device.
//!
//! `MESA_VK_DEVICE_SELECT=vendor:device` (or a device name) pins a GPU to
//! index 0 on Mesa hosts; list devices with `MESA_VK_DEVICE_SELECT=list
//! vulkaninfo --summary`.
#![cfg(feature = "vulkan")]

use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::vulkan_backend::VulkanStorageBuffer;
use candle_core::{DType, Device, Result, Shape, Tensor, VulkanDevice};
use float8::F8E4M3 as f8e4m3;
use std::sync::LazyLock;

static INIT: LazyLock<()> = LazyLock::new(|| {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_test_writer()
        .init();
});
static GPU_ID: LazyLock<usize> = LazyLock::new(|| {
    std::env::var("CANDLE_VULKAN_TEST_GPU")
        .map(|value| value.parse().unwrap())
        .unwrap_or_default()
});

fn device() -> Option<Device> {
    match Device::new_vulkan(*GPU_ID) {
        Ok(dev) => Some(dev),
        Err(e) => {
            eprintln!("skipping: no Vulkan device available ({e})");
            None
        }
    }
}

fn supports_f64(dev: &Device) -> bool {
    dev.as_vulkan_device()
        .map(|device| device.supports_f64())
        .unwrap_or(false)
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.is_infinite() && b.is_infinite() && a.signum() == b.signum() {
        return true;
    }
    if a.is_nan() != b.is_nan() || a.is_infinite() != b.is_infinite() {
        return false;
    }
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn close64(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.is_infinite() && b.is_infinite() && a.signum() == b.signum() {
        return true;
    }
    if a.is_nan() != b.is_nan() || a.is_infinite() != b.is_infinite() {
        return false;
    }
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn assert_tensor_close(gpu: &Tensor, cpu: &Tensor, tol: f64) -> Result<()> {
    let g = gpu
        .flatten_all()?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .to_vec1::<f64>()?;
    let c = cpu.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
    assert_eq!(g.len(), c.len());
    for (i, (a, b)) in g.iter().zip(c.iter()).enumerate() {
        assert!(close64(*a, *b, tol), "at {i}: gpu {a} cpu {b}");
    }
    Ok(())
}

#[test]
fn test_vulkan_device_properties() {
    (*INIT);
    let Some(dev) = device() else { return };
    let vd = dev.as_vulkan_device().unwrap();
    let props = vd.properties();
    let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    tracing::debug!(
        "Vulkan device {} name={} api={}.{}.{} shader_f64={} bf16={} f8e4m3={}",
        *GPU_ID,
        name,
        ash::vk::api_version_major(props.api_version),
        ash::vk::api_version_minor(props.api_version),
        ash::vk::api_version_patch(props.api_version),
        vd.supports_f64(),
        vd.supports_bf16(),
        vd.supports_f8e4m3(),
    );
    assert_eq!(
        vd.supports_f8e4m3(),
        vd.supports_f8e4m3_ext() && vd.supports_f8e4m3_feature()
    );
    assert_eq!(
        vd.supports_bf16(),
        vd.supports_bf16_ext() && vd.supports_bf16_feature()
    );
    assert!(dev.is_vulkan());
}

#[test]
fn test_vulkan_device_storage_and_rng() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    // upload / readback round-trip through the device.
    let h = Tensor::new(&[1f32, -2., 3.5, 4., 5.25, 6.], &cpu)?;
    let g = h.to_device(&dev)?;
    assert_eq!(g.to_vec1::<f32>()?, h.to_vec1::<f32>()?);
    // zeros, full and arange exercise zero_fill and const_set.
    let z = Tensor::zeros((3, 5), DType::F32, &dev)?;
    assert_eq!(z.to_vec2::<f32>()?.concat(), vec![0f32; 15]);
    for dtype in [DType::U8, DType::U32, DType::I16, DType::I32, DType::I64] {
        let full = Tensor::full(2i64, (4, 4), &dev)?.to_dtype(dtype)?;
        let expected = Tensor::full(2i64, (4, 4), &cpu)?.to_dtype(dtype)?;
        assert_eq!(
            full.to_device(&cpu)?
                .to_dtype(DType::I64)?
                .to_vec2::<i64>()?,
            expected.to_dtype(DType::I64)?.to_vec2::<i64>()?,
            "full {dtype:?}"
        );
    }
    // device seed and host-side RNG.
    dev.set_seed(42)?;
    assert_eq!(dev.get_current_seed()?, 42);
    let a = Tensor::rand(0f32, 1f32, (8, 8), &dev)?;
    let b = Tensor::zeros((8, 8), DType::F32, &dev)?;
    assert_ne!(
        a.flatten_all()?.to_vec1::<f32>()?,
        b.flatten_all()?.to_vec1::<f32>()?
    );
    dev.synchronize()?;
    Ok(())
}

#[test]
fn test_vulkan_const_set_and_fill() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;

    // zero_fill kernel (small 4-byte-multiple region) and its tail path.
    for shape in [Shape::from((3,)), Shape::from((7,))] {
        let z = Tensor::zeros(shape.clone(), DType::U8, &dev)?;
        assert_eq!(z.to_vec1::<u8>()?, vec![0u8; shape.elem_count()]);
    }
    let z = Tensor::zeros((3,), DType::F32, &dev)?;
    assert_eq!(z.to_vec1::<f32>()?, vec![0f32; 3]);

    // const_set kernels for every V1 const_set dtype.
    let f = Tensor::full(3.5f32, (128,), &dev)?;
    assert!(f.to_vec1::<f32>()?.iter().all(|x| *x == 3.5));
    let f16 = Tensor::full(half::f16::from_f32(1.5), (64,), &dev)?;
    assert!(f16
        .to_vec1::<half::f16>()?
        .iter()
        .all(|x| x.to_f32() == 1.5));
    let bf16 = Tensor::full(half::bf16::from_f32(-2.0), (64,), &dev)?;
    assert!(bf16
        .to_vec1::<half::bf16>()?
        .iter()
        .all(|x| x.to_f32() == -2.0));
    let f8 = Tensor::full(f8e4m3::from_f32(4.0), (64,), &dev)?;
    assert!(f8.to_vec1::<f8e4m3>()?.iter().all(|x| x.to_f32() == 4.0));
    let u8s = Tensor::full(7u8, (64,), &dev)?;
    assert!(u8s.to_vec1::<u8>()?.iter().all(|x| *x == 7));
    let u32s = Tensor::full(1_000_000u32, (64,), &dev)?;
    assert!(u32s.to_vec1::<u32>()?.iter().all(|x| *x == 1_000_000));
    let i64s = Tensor::full(1i64 << 40, (64,), &dev)?;
    assert!(i64s.to_vec1::<i64>()?.iter().all(|x| *x == 1i64 << 40));

    // f64 const_set is gated on shaderFloat64.
    if supports_f64(&dev) {
        let f64s = Tensor::full(1.25f64, (32,), &dev)?;
        assert!(f64s.to_vec1::<f64>()?.iter().all(|x| *x == 1.25));
    } else {
        let err = Tensor::full(1.25f64, (32,), &dev).unwrap_err();
        assert!(err.to_string().contains("shaderFloat64"), "{err}");
    }

    // const_fill_bytes kernel directly (not on the Tensor fast path for
    // these lengths).
    let vd = dev.as_vulkan_device().unwrap();
    let mut storage = vd.storage_from_slice(&[0u8; 257])?;
    let dst = match storage.buffer() {
        VulkanStorageBuffer::U8(b) => b.clone(),
        _ => panic!("expected u8 storage"),
    };
    let kernels = vd.kernels();
    let params = candle_vulkan_kernels::ConstFillBytesParams {
        count: 257,
        pattern: 0xABAB_ABAB,
    };
    vd.execute(move |cbb| {
        candle_vulkan_kernels::call_const_fill_bytes(cbb, &kernels, &dst, &params, 257)
            .map_err(|e| e.to_string())
    })?;
    let got = storage.to_cpu_storage()?;
    assert_eq!(got.as_slice::<u8>()?, vec![0xABu8; 257]);
    // keep the mutable binding used above meaningful.
    storage = vd.zeros_impl(&Shape::from((2,)), DType::U8)?;
    assert_eq!(storage.to_cpu_storage()?.as_slice::<u8>()?, &[0, 0]);
    let _ = cpu;
    Ok(())
}

#[test]
fn test_vulkan_copy_ops() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    let vals: Vec<f32> = (0..48).map(|i| i as f32 * 0.5 - 3.0).collect();
    let a = Tensor::new(vals.as_slice(), &dev)?.reshape((6, 8))?;
    let b = Tensor::new(vals.as_slice(), &cpu)?.reshape((6, 8))?;
    // copy_strided_src: slice_scatter0 at a non-zero destination offset and
    // contiguous() of a transposed view.
    let src_vals: Vec<f32> = (0..16).map(|i| 100.0 + i as f32).collect();
    let s = Tensor::new(src_vals.as_slice(), &dev)?.reshape((2, 8))?;
    let sc = Tensor::new(src_vals.as_slice(), &cpu)?.reshape((2, 8))?;
    assert_eq!(
        a.clone().slice_scatter0(&s, 1)?.to_vec2::<f32>()?,
        b.clone().slice_scatter0(&sc, 1)?.to_vec2::<f32>()?
    );
    assert_eq!(
        a.t()?.contiguous()?.to_vec2::<f32>()?,
        b.t()?.contiguous()?.to_vec2::<f32>()?
    );
    // copy2d: cat along both dims and from a transposed source.
    let c_vals: Vec<f32> = (0..48).map(|i| 50.0 + i as f32).collect();
    let c = Tensor::new(c_vals.as_slice(), &dev)?.reshape((6, 8))?;
    let cc = Tensor::new(c_vals.as_slice(), &cpu)?.reshape((6, 8))?;
    assert_eq!(
        Tensor::cat(&[a.clone(), c.clone()], 0)?.to_vec2::<f32>()?,
        Tensor::cat(&[b.clone(), cc.clone()], 0)?.to_vec2::<f32>()?
    );
    assert_eq!(
        Tensor::cat(&[a.clone(), c.clone()], 1)?.to_vec2::<f32>()?,
        Tensor::cat(&[b.clone(), cc.clone()], 1)?.to_vec2::<f32>()?
    );
    assert_eq!(
        Tensor::cat(&[a.t()?, c.t()?], 0)?.to_vec2::<f32>()?,
        Tensor::cat(&[b.t()?, cc.t()?], 0)?.to_vec2::<f32>()?
    );
    // copy2d/copy_strided_src for the remaining V1 dtypes.
    for dtype in [
        DType::F16,
        DType::BF16,
        DType::F64,
        DType::U8,
        DType::U32,
        DType::I64,
    ] {
        if dtype == DType::F64 && !supports_f64(&dev) {
            continue;
        }
        let x = Tensor::arange(0u32, 24, &dev)?
            .to_dtype(dtype)?
            .reshape((4, 6))?;
        let y = Tensor::arange(0u32, 24, &dev)?
            .to_dtype(dtype)?
            .reshape((4, 6))?;
        let _ = Tensor::cat(&[x, y], 0)?;
    }
    Ok(())
}

fn source_values(dtype: DType) -> Vec<f64> {
    match dtype {
        DType::U8 | DType::U32 => vec![0., 1., 2., 50., 100., 200.],
        DType::I16 | DType::I32 | DType::I64 => vec![-100., -2., -1., 0., 1., 2., 100.],
        _ => vec![-2.5, -1., 0., 0.5, 1., 2.75, 100.],
    }
}

fn make_tensor(dev: &Device, dtype: DType, vals: &[f64]) -> Result<Tensor> {
    match dtype {
        DType::U8 => {
            let v: Vec<u8> = vals.iter().map(|x| *x as u8).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::U32 => {
            let v: Vec<u32> = vals.iter().map(|x| *x as u32).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::I16 => {
            let v: Vec<i16> = vals.iter().map(|x| *x as i16).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::I32 => {
            let v: Vec<i32> = vals.iter().map(|x| *x as i32).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::I64 => {
            let v: Vec<i64> = vals.iter().map(|x| *x as i64).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::BF16 => {
            let v: Vec<half::bf16> = vals.iter().map(|x| half::bf16::from_f64(*x)).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::F16 => {
            let v: Vec<half::f16> = vals.iter().map(|x| half::f16::from_f64(*x)).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::F32 => {
            let v: Vec<f32> = vals.iter().map(|x| *x as f32).collect();
            Tensor::new(v.as_slice(), dev)
        }
        DType::F64 => Tensor::new(vals, dev),
        DType::F8E4M3 => {
            let v: Vec<f8e4m3> = vals.iter().map(|x| f8e4m3::from_f64(*x)).collect();
            Tensor::new(v.as_slice(), dev)
        }
        _ => unreachable!(),
    }
}

#[test]
fn test_vulkan_to_dtype_all_pairs() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    let all = [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::F8E4M3,
    ];
    for &src in &all {
        for &dst in &all {
            if src == dst {
                continue;
            }
            if (src == DType::F64 || dst == DType::F64) && !supports_f64(&dev) {
                let x = make_tensor(&dev, src, &source_values(src))?;
                let err = x.to_dtype(dst).unwrap_err();
                assert!(
                    err.to_string().contains("shaderFloat64"),
                    "expected f64 gate error for {src:?}->{dst:?}, got {err}"
                );
                continue;
            }
            let vals = source_values(src);
            let g = make_tensor(&dev, src, &vals)?.to_dtype(dst)?;
            let c = make_tensor(&cpu, src, &vals)?.to_dtype(dst)?;
            let g = g.to_device(&cpu)?;
            let is_float = matches!(
                dst,
                DType::F16 | DType::BF16 | DType::F32 | DType::F64 | DType::F8E4M3
            );
            if is_float {
                let gv = g.to_dtype(DType::F64)?.to_vec1::<f64>()?;
                let cv = c.to_dtype(DType::F64)?.to_vec1::<f64>()?;
                let tol = match dst {
                    DType::F8E4M3 => 0.2,
                    DType::BF16 => 0.02,
                    DType::F16 => 0.01,
                    _ => 1e-6,
                };
                for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
                    assert!(
                        close64(*a, *b, tol),
                        "{src:?}->{dst:?} at {i}: gpu {a} cpu {b}"
                    );
                }
            } else {
                let gv = g.to_dtype(DType::I64)?.to_vec1::<i64>()?;
                let cv = c.to_dtype(DType::I64)?.to_vec1::<i64>()?;
                assert_eq!(gv, cv, "{src:?}->{dst:?}");
            }
        }
    }
    // Floating -> integer saturation matches Rust `as` casts.
    let vals: Vec<f32> = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        3e9,
        -3e9,
        3.7,
        -3.7,
        300.0,
        -1.0,
    ];
    let t = Tensor::new(vals.as_slice(), &dev)?;
    for dtype in [DType::I32, DType::U32, DType::I16, DType::U8] {
        let got = t.to_dtype(dtype)?.to_device(&cpu)?;
        match dtype {
            DType::I32 => assert_eq!(
                got.to_vec1::<i32>()?,
                vals.iter().map(|&v| v as i32).collect::<Vec<_>>()
            ),
            DType::U32 => assert_eq!(
                got.to_vec1::<u32>()?,
                vals.iter().map(|&v| v as u32).collect::<Vec<_>>()
            ),
            DType::I16 => assert_eq!(
                got.to_vec1::<i16>()?,
                vals.iter().map(|&v| v as i16).collect::<Vec<_>>()
            ),
            DType::U8 => assert_eq!(
                got.to_vec1::<u8>()?,
                vals.iter().map(|&v| v as u8).collect::<Vec<_>>()
            ),
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[test]
fn test_vulkan_affine_powf_elu() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    let vals: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 - 8.0).collect();
    // F32 affine (including a non-contiguous view) and powf/elu.
    let g = Tensor::new(vals.as_slice(), &dev)?.reshape((8, 8))?;
    let c = Tensor::new(vals.as_slice(), &cpu)?.reshape((8, 8))?;
    let gv = g.t()?.affine(2.5, -1.0)?.flatten_all()?.to_vec1::<f32>()?;
    let cv = c.t()?.affine(2.5, -1.0)?.flatten_all()?.to_vec1::<f32>()?;
    for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
        assert!(close(*a, *b, 1e-5), "affine at {i}: gpu {a} cpu {b}");
    }
    let gv = g.powf(1.5)?.flatten_all()?.to_vec1::<f32>()?;
    let cv = c.powf(1.5)?.flatten_all()?.to_vec1::<f32>()?;
    for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
        assert!(close(*a, *b, 1e-4), "powf at {i}: gpu {a} cpu {b}");
    }
    let gv = g.elu(1.25)?.flatten_all()?.to_vec1::<f32>()?;
    let cv = c.elu(1.25)?.flatten_all()?.to_vec1::<f32>()?;
    for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
        assert!(close(*a, *b, 1e-5), "elu at {i}: gpu {a} cpu {b}");
    }
    // Other dtypes for affine/powf/elu.
    let f: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 2.0).collect();
    for dtype in [DType::F16, DType::BF16, DType::F8E4M3] {
        let gt = Tensor::new(f.as_slice(), &dev)?.to_dtype(dtype)?;
        let ct = Tensor::new(f.as_slice(), &cpu)?.to_dtype(dtype)?;
        let gv = gt
            .affine(1.5, 0.25)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        let cv = ct
            .affine(1.5, 0.25)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                close64(*a, *b, 0.2),
                "{dtype:?} affine at {i}: gpu {a} cpu {b}"
            );
        }
        let positive = gt.abs()?.affine(1.0, 0.5)?;
        let positive_c = ct.abs()?.affine(1.0, 0.5)?;
        let gv = positive
            .powf(1.25)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        let cv = positive_c
            .powf(1.25)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                close64(*a, *b, 0.25),
                "{dtype:?} powf at {i}: gpu {a} cpu {b}"
            );
        }
        let gv = gt.elu(1.0)?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
        let cv = ct.elu(1.0)?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                close64(*a, *b, 0.2),
                "{dtype:?} elu at {i}: gpu {a} cpu {b}"
            );
        }
    }
    if supports_f64(&dev) {
        let fv: Vec<f64> = (0..32).map(|i| i as f64 * 0.25 - 4.0).collect();
        let gt = Tensor::new(fv.as_slice(), &dev)?;
        let ct = Tensor::new(fv.as_slice(), &cpu)?;
        let gv = gt.affine(2.5, -1.0)?.to_vec1::<f64>()?;
        let cv = ct.affine(2.5, -1.0)?.to_vec1::<f64>()?;
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(close64(*a, *b, 1e-12), "f64 affine at {i}: gpu {a} cpu {b}");
        }
        let positive = gt.abs()?.affine(1.0, 0.5)?;
        let positive_c = ct.abs()?.affine(1.0, 0.5)?;
        let gv = positive.powf(1.25)?.to_vec1::<f64>()?;
        let cv = positive_c.powf(1.25)?.to_vec1::<f64>()?;
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(close64(*a, *b, 1e-5), "f64 powf at {i}: gpu {a} cpu {b}");
        }
        let gv = gt.elu(1.0)?.to_vec1::<f64>()?;
        let cv = ct.elu(1.0)?.to_vec1::<f64>()?;
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(close64(*a, *b, 1e-5), "f64 elu at {i}: gpu {a} cpu {b}");
        }
    }
    Ok(())
}

#[test]
fn test_vulkan_unary_all_dtypes() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    let f: Vec<f32> = (-16..16).map(|i| i as f32 * 0.5).collect();
    for dtype in [DType::F32, DType::F16, DType::BF16, DType::F8E4M3] {
        let gt = Tensor::new(f.as_slice(), &dev)?.to_dtype(dtype)?;
        let ct = Tensor::new(f.as_slice(), &cpu)?.to_dtype(dtype)?;
        let tol = match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 0.01,
            DType::BF16 => 0.02,
            DType::F8E4M3 => 0.15,
            _ => unreachable!(),
        };
        macro_rules! check {
            ($name:literal, $op:ident) => {{
                let g = gt
                    .$op()?
                    .to_dtype(DType::F64)?
                    .to_device(&cpu)?
                    .to_vec1::<f64>()?;
                let c = ct.$op()?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
                for (i, (a, b)) in g.iter().zip(c.iter()).enumerate() {
                    assert!(
                        close64(*a, *b, tol as f64),
                        "{dtype:?} unary {} at {i}: gpu {a} cpu {b}",
                        $name
                    );
                }
            }};
        }
        check!("log", log);
        check!("abs", abs);
        check!("recip", recip);
        check!("sqr", sqr);
        check!("gelu", gelu);
        check!("gelu_erf", gelu_erf);
        check!("erf", erf);
        check!("relu", relu);
        check!("tanh", tanh);
        check!("floor", floor);
        check!("ceil", ceil);
        check!("round", round);
        check!("sign", sign);
        check!("exp", exp);
        check!("silu", silu);
        check!("sqrt", sqrt);
        check!("sin", sin);
        check!("cos", cos);
        check!("neg", neg);
    }
    if supports_f64(&dev) {
        let fv: Vec<f64> = (-8..8).map(|i| i as f64 * 0.5).collect();
        let gt = Tensor::new(fv.as_slice(), &dev)?;
        let ct = Tensor::new(fv.as_slice(), &cpu)?;
        macro_rules! check64 {
            ($name:literal, $op:ident) => {{
                let g = gt.$op()?.to_vec1::<f64>()?;
                let c = ct.$op()?.to_vec1::<f64>()?;
                for (i, (a, b)) in g.iter().zip(c.iter()).enumerate() {
                    assert!(
                        close64(*a, *b, 1e-5),
                        "F64 unary {} at {i}: gpu {a} cpu {b}",
                        $name
                    );
                }
            }};
        }
        check64!("log", log);
        check64!("abs", abs);
        check64!("recip", recip);
        check64!("sqr", sqr);
        check64!("gelu", gelu);
        check64!("gelu_erf", gelu_erf);
        check64!("erf", erf);
        check64!("relu", relu);
        check64!("tanh", tanh);
        check64!("floor", floor);
        check64!("ceil", ceil);
        check64!("round", round);
        check64!("sign", sign);
        check64!("exp", exp);
        check64!("silu", silu);
        check64!("sqrt", sqrt);
        check64!("sin", sin);
        check64!("cos", cos);
        check64!("neg", neg);
    }
    Ok(())
}

fn check_binary_cmp_where(dev: &Device, cpu: &Device, dtype: DType) -> Result<()> {
    let shape = Shape::from((4, 8));
    let vals: Vec<f32> = if matches!(dtype, DType::U8 | DType::U32) {
        (0..32).map(|i| ((i % 5) + 10) as f32).collect()
    } else {
        (0..32).map(|i| ((i % 9) as f32 - 4.0) * 0.5).collect()
    };
    let g = Tensor::new(vals.as_slice(), dev)?
        .to_dtype(dtype)?
        .reshape(shape.clone())?;
    let c = Tensor::new(vals.as_slice(), cpu)?
        .to_dtype(dtype)?
        .reshape(shape.clone())?;
    let rvals: Vec<f32> = (0..32).map(|i| ((i % 5) + 1) as f32).collect();
    let gr = Tensor::new(rvals.as_slice(), dev)?
        .to_dtype(dtype)?
        .reshape(shape.clone())?;
    let cr = Tensor::new(rvals.as_slice(), cpu)?
        .to_dtype(dtype)?
        .reshape(shape.clone())?;
    let tol = match dtype {
        DType::F8E4M3 => 0.25,
        DType::BF16 => 0.02,
        DType::F16 => 0.01,
        _ => 1e-6,
    };
    macro_rules! bin {
        ($name:literal, $op:ident) => {{
            let g = g
                .$op(&gr)?
                .to_device(cpu)?
                .to_dtype(DType::F64)?
                .to_vec2::<f64>()?;
            let c = c.$op(&cr)?.to_dtype(DType::F64)?.to_vec2::<f64>()?;
            for (row_g, row_c) in g.iter().zip(c.iter()) {
                for (a, b) in row_g.iter().zip(row_c.iter()) {
                    assert!(
                        close64(*a, *b, tol),
                        "{dtype:?} binary {}: gpu {a} cpu {b}",
                        $name
                    );
                }
            }
        }};
    }
    if matches!(dtype, DType::F8E4M3) {
        // Keep the divisor away from zero for the narrow float type.
        let gr_div = gr.affine(1.0, 1.0)?;
        let cr_div = cr.affine(1.0, 1.0)?;
        let g = g
            .div(&gr_div)?
            .to_device(cpu)?
            .to_dtype(DType::F64)?
            .to_vec2::<f64>()?;
        let c = c.div(&cr_div)?.to_dtype(DType::F64)?.to_vec2::<f64>()?;
        for (row_g, row_c) in g.iter().zip(c.iter()) {
            for (a, b) in row_g.iter().zip(row_c.iter()) {
                assert!(close64(*a, *b, tol), "F8E4M3 binary div: gpu {a} cpu {b}");
            }
        }
    } else {
        bin!("add", add);
        bin!("sub", sub);
        bin!("mul", mul);
        bin!("div", div);
    }
    if !matches!(dtype, DType::F8E4M3) {
        bin!("maximum", maximum);
        bin!("minimum", minimum);
    } else {
        // Still exercise the max/min shaders.
        let gmax = g
            .maximum(&gr)?
            .to_device(cpu)?
            .to_dtype(DType::F64)?
            .to_vec2::<f64>()?;
        let cmax = c.maximum(&cr)?.to_dtype(DType::F64)?.to_vec2::<f64>()?;
        assert_eq!(gmax, cmax, "F8E4M3 maximum");
        let gmin = g
            .minimum(&gr)?
            .to_device(cpu)?
            .to_dtype(DType::F64)?
            .to_vec2::<f64>()?;
        let cmin = c.minimum(&cr)?.to_dtype(DType::F64)?.to_vec2::<f64>()?;
        assert_eq!(gmin, cmin, "F8E4M3 minimum");
    }
    // cmp shaders.
    macro_rules! cmp {
        ($name:literal, $op:ident) => {{
            let g = g.$op(&gr)?;
            let c = c.$op(&cr)?;
            assert_tensor_close(&g, &c, 0.0)?;
            let _ = $name;
        }};
    }
    cmp!("eq", eq);
    cmp!("ne", ne);
    cmp!("lt", lt);
    cmp!("le", le);
    cmp!("gt", gt);
    cmp!("ge", ge);
    // where shader: alternating predicate, true=g, false=gr.
    if matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3 | DType::F64
    ) {
        let pred_vals: Vec<u8> = (0..32).map(|i| (i % 2) as u8).collect();
        let pred = Tensor::new(pred_vals.as_slice(), dev)?.reshape(shape.clone())?;
        let pred_c = Tensor::new(pred_vals.as_slice(), cpu)?.reshape(shape.clone())?;
        let gw = pred
            .where_cond(&g, &gr)?
            .to_device(cpu)?
            .to_dtype(DType::F64)?
            .to_vec2::<f64>()?;
        let cw = pred_c
            .where_cond(&c, &cr)?
            .to_dtype(DType::F64)?
            .to_vec2::<f64>()?;
        for (row_g, row_c) in gw.iter().zip(cw.iter()) {
            for (a, b) in row_g.iter().zip(row_c.iter()) {
                assert!(close64(*a, *b, tol), "{dtype:?} where: gpu {a} cpu {b}");
            }
        }
    }
    Ok(())
}

#[test]
fn test_vulkan_binary_cmp_where_all_dtypes() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    let mut dtypes = vec![
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F8E4M3,
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
    ];
    if supports_f64(&dev) {
        dtypes.push(DType::F64);
    }
    for dtype in dtypes {
        check_binary_cmp_where(&dev, &cpu, dtype)?;
    }
    Ok(())
}

#[test]
fn test_vulkan_reduce_all_dtypes() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    let vals: Vec<f32> = (0..32).map(|i| (i as f32 % 7.0) - 3.0).collect();
    let dtypes = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
    ];
    for dtype in dtypes {
        let g = Tensor::new(vals.as_slice(), &dev)?
            .to_dtype(dtype)?
            .reshape((4, 8))?;
        let c = Tensor::new(vals.as_slice(), &cpu)?
            .to_dtype(dtype)?
            .reshape((4, 8))?;
        for op in ["sum", "max", "min", "argmax", "argmin"] {
            let (g, c) = match op {
                "sum" => (g.sum_keepdim(1)?, c.sum_keepdim(1)?),
                "max" => (g.max_keepdim(1)?, c.max_keepdim(1)?),
                "min" => (g.min_keepdim(1)?, c.min_keepdim(1)?),
                "argmax" => (g.argmax_keepdim(1)?, c.argmax_keepdim(1)?),
                _ => (g.argmin_keepdim(1)?, c.argmin_keepdim(1)?),
            };
            assert_tensor_close(&g, &c, 0.2)?;
        }
        // reduce_all path.
        assert_tensor_close(&g.sum_all()?, &c.sum_all()?, 0.2)?;
    }
    if supports_f64(&dev) {
        let fv: Vec<f64> = (0..32).map(|i| (i as f64 % 7.0) - 3.0).collect();
        let g = Tensor::new(fv.as_slice(), &dev)?.reshape((4, 8))?;
        let c = Tensor::new(fv.as_slice(), &cpu)?.reshape((4, 8))?;
        assert_tensor_close(&g.sum_keepdim(1)?, &c.sum_keepdim(1)?, 1e-6)?;
        assert_tensor_close(&g.max_keepdim(1)?, &c.max_keepdim(1)?, 1e-6)?;
        assert_tensor_close(&g.argmax_keepdim(1)?, &c.argmax_keepdim(1)?, 0.0)?;
    } else {
        // f64 reduce gated cleanly.
        let g = Tensor::zeros((2, 2), DType::F64, &dev)?;
        let err = g.sum_keepdim(1).unwrap_err();
        assert!(err.to_string().contains("shaderFloat64"), "{err}");
    }
    Ok(())
}

#[test]
fn test_vulkan_gather_scatter_index_add() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let cpu = Device::Cpu;
    // gather and index_select over supported source dtypes.
    let emb: Vec<f32> = (0..80).map(|i| i as f32 * 0.25 - 10.0).collect();
    let ids_v: Vec<u32> = (0..32).map(|i| (i * 7 % 10) as u32).collect();
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let e = Tensor::new(emb.as_slice(), &dev)?
            .to_dtype(dtype)?
            .reshape((10, 8))?;
        let ec = Tensor::new(emb.as_slice(), &cpu)?
            .to_dtype(dtype)?
            .reshape((10, 8))?;
        if matches!(dtype, DType::F32 | DType::F16) {
            let ids = Tensor::new(ids_v.as_slice(), &dev)?.reshape((4, 8))?;
            let ids_c = Tensor::new(ids_v.as_slice(), &cpu)?.reshape((4, 8))?;
            assert_tensor_close(&e.gather(&ids, 0)?, &ec.gather(&ids_c, 0)?, 0.05)?;
        }
        let sel: Vec<u32> = vec![5, 0, 7, 3, 3, 1, 6, 2];
        let sel_g = Tensor::new(sel.as_slice(), &dev)?;
        let sel_c = Tensor::new(sel.as_slice(), &cpu)?;
        assert_tensor_close(
            &e.index_select(&sel_g, 0)?,
            &ec.index_select(&sel_c, 0)?,
            0.05,
        )?;
    }
    if supports_f64(&dev) {
        let e = Tensor::new(emb.as_slice(), &dev)?
            .to_dtype(DType::F64)?
            .reshape((10, 8))?;
        let ec = Tensor::new(emb.as_slice(), &cpu)?
            .to_dtype(DType::F64)?
            .reshape((10, 8))?;
        let sel: Vec<u32> = vec![5, 0, 7, 3, 3, 1, 6, 2];
        let sel_g = Tensor::new(sel.as_slice(), &dev)?;
        let sel_c = Tensor::new(sel.as_slice(), &cpu)?;
        assert_tensor_close(
            &e.index_select(&sel_g, 0)?,
            &ec.index_select(&sel_c, 0)?,
            1e-6,
        )?;
    }

    // scatter and scatter_add.
    let b = 3usize;
    let c = 6usize;
    let base: Vec<f32> = (0..b * c).map(|i| i as f32 * 0.5).collect();
    let idx: Vec<u32> = vec![3, 0, 5, 1, 4, 2, 0, 2, 4, 1, 5, 3, 2, 0, 5, 1, 3, 4];
    let src: Vec<f32> = (0..b * c).map(|i| i as f32 * -1.25 + 4.0).collect();
    for dim in [0usize, 1usize] {
        let (b2, c2) = if dim == 0 { (c, b) } else { (b, c) };
        let mut base2 = Vec::new();
        let mut idx2 = Vec::new();
        let mut src2 = Vec::new();
        if dim == 0 {
            for i in 0..c {
                for j in 0..b {
                    base2.push(base[j * c + i]);
                    idx2.push(idx[j * c + i]);
                    src2.push(src[j * c + i]);
                }
            }
        } else {
            base2.extend_from_slice(&base);
            idx2.extend_from_slice(&idx);
            src2.extend_from_slice(&src);
        }
        let gid = Tensor::new(idx2.as_slice(), &dev)?.reshape((b2, c2))?;
        let gsr = Tensor::new(src2.as_slice(), &dev)?.reshape((b2, c2))?;
        let gdst = Tensor::new(base2.as_slice(), &dev)?.reshape((b2, c2))?;
        let cid = Tensor::new(idx2.as_slice(), &cpu)?.reshape((b2, c2))?;
        let csr = Tensor::new(src2.as_slice(), &cpu)?.reshape((b2, c2))?;
        let cdst = Tensor::new(base2.as_slice(), &cpu)?.reshape((b2, c2))?;
        assert_tensor_close(
            &gdst.clone().scatter(&gid, &gsr, dim)?,
            &cdst.clone().scatter(&cid, &csr, dim)?,
            1e-5,
        )?;
        assert_tensor_close(
            &gdst.clone().scatter_add(&gid, &gsr, dim)?,
            &cdst.clone().scatter_add(&cid, &csr, dim)?,
            1e-5,
        )?;
        let gset = gdst.clone();
        let cset = cdst.clone();
        gset.scatter_set(&gid, &gsr, dim)?;
        cset.scatter_set(&cid, &csr, dim)?;
        assert_tensor_close(&gset, &cset, 1e-5)?;
    }

    // index_add with duplicates and all V1 index dtypes.
    let ib = 4usize;
    let ic = 5usize;
    let ibase: Vec<f32> = (0..ib * ic).map(|i| i as f32 * 0.25 - 2.0).collect();
    let ids: Vec<u32> = vec![3, 0, 3, 1];
    for dim in [0usize, 1usize] {
        let (sb, sc) = if dim == 0 { (4usize, ic) } else { (ib, 4usize) };
        let src: Vec<f32> = (0..sb * sc).map(|i| i as f32 * -1.1 + 1.5).collect();
        let gid = Tensor::new(ids.as_slice(), &dev)?;
        let gsr = Tensor::new(src.as_slice(), &dev)?.reshape((sb, sc))?;
        let gdst = Tensor::new(ibase.as_slice(), &dev)?.reshape((ib, ic))?;
        let cid = Tensor::new(ids.as_slice(), &cpu)?;
        let csr = Tensor::new(src.as_slice(), &cpu)?.reshape((sb, sc))?;
        let cdst = Tensor::new(ibase.as_slice(), &cpu)?.reshape((ib, ic))?;
        assert_tensor_close(
            &gdst.index_add(&gid, &gsr, dim)?,
            &cdst.index_add(&cid, &csr, dim)?,
            1e-5,
        )?;
    }
    // sentinel index test for u8/i64/u32.
    let base_s: Vec<f32> = (0..ib * ic).map(|i| i as f32 * 0.25 - 2.0).collect();
    for dim in [0usize, 1usize] {
        let (sb, sc) = if dim == 0 { (4usize, ic) } else { (ib, 4usize) };
        let src: Vec<f32> = (0..sb * sc).map(|i| i as f32 * -1.1 + 1.5).collect();
        let u8_ids: Vec<u8> = vec![3, 0, u8::MAX, 1];
        let gid = Tensor::new(u8_ids.as_slice(), &dev)?;
        let gsr = Tensor::new(src.as_slice(), &dev)?.reshape((sb, sc))?;
        let gdst = Tensor::new(base_s.as_slice(), &dev)?.reshape((ib, ic))?;
        let cid = Tensor::new(u8_ids.as_slice(), &cpu)?;
        let csr = Tensor::new(src.as_slice(), &cpu)?.reshape((sb, sc))?;
        let cdst = Tensor::new(base_s.as_slice(), &cpu)?.reshape((ib, ic))?;
        assert_tensor_close(
            &gdst.index_add(&gid, &gsr, dim)?,
            &cdst.index_add(&cid, &csr, dim)?,
            1e-5,
        )?;
        let i64_ids: Vec<i64> = vec![3, 0, i64::MAX, 1];
        let gid = Tensor::new(i64_ids.as_slice(), &dev)?;
        let cid = Tensor::new(i64_ids.as_slice(), &cpu)?;
        let gdst = Tensor::new(base_s.as_slice(), &dev)?.reshape((ib, ic))?;
        let cdst = Tensor::new(base_s.as_slice(), &cpu)?.reshape((ib, ic))?;
        assert_tensor_close(
            &gdst.index_add(&gid, &gsr, dim)?,
            &cdst.index_add(&cid, &csr, dim)?,
            1e-5,
        )?;
        assert_tensor_close(
            &Tensor::new(base_s.as_slice(), &dev)?
                .reshape((ib, ic))?
                .index_add(&Tensor::new(&[3u32, 0, 3, 1], &dev)?, &gsr, dim)?,
            &Tensor::new(base_s.as_slice(), &cpu)?
                .reshape((ib, ic))?
                .index_add(&Tensor::new(&[3u32, 0, 3, 1], &cpu)?, &csr, dim)?,
            1e-5,
        )?;
    }
    Ok(())
}

#[test]
fn test_vulkan_f64_gate() -> Result<()> {
    (*INIT);
    let Some(dev) = device() else { return Ok(()) };
    let vd = dev.as_vulkan_device().unwrap();
    if supports_f64(&dev) {
        let f = Tensor::new(&[1.5f64, -2.25, 3.0], &dev)?;
        let c = Tensor::new(&[1.5f64, -2.25, 3.0], &Device::Cpu)?;
        assert_eq!(
            f.affine(2.0, 1.0)?.to_vec1::<f64>()?,
            c.affine(2.0, 1.0)?.to_vec1::<f64>()?
        );
        return Ok(());
    }
    // Without shaderFloat64, f64 operations return a clean error and no
    // f64 shader pipeline is validated.
    let f = Tensor::new(&[1.5f64, -2.25], &dev)?;
    for err in [
        f.affine(2.0, 1.0).unwrap_err(),
        f.sqrt().unwrap_err(),
        f.to_dtype(DType::F32).unwrap_err(),
        Tensor::new(&[1f32], &dev)?
            .to_dtype(DType::F64)
            .unwrap_err(),
        Tensor::new(&[1f32], &dev)?
            .affine(1.5, 0.5)
            .and_then(|t| t.to_dtype(DType::F64))
            .unwrap_err(),
    ] {
        assert!(err.to_string().contains("shaderFloat64"), "{err}");
    }
    assert!(!vd.supports_f64());
    Ok(())
}

// ---------------------------------------------------------------------------
// Shader printf validation (test_printf shader)
// ---------------------------------------------------------------------------
fn printf_probe_words() -> Vec<i64> {
    vec![
        i64::from(u8::MIN),
        i64::from(u8::MAX),
        i64::from(u32::MIN),
        i64::from(u32::MAX),
        i64::from(i16::MIN),
        i64::from(i16::MAX),
        i64::from(i32::MIN),
        i64::from(i32::MAX),
        i64::MIN,
        i64::MAX,
        i64::from(half::bf16::MIN.to_bits()),
        i64::from(half::bf16::MAX.to_bits()),
        i64::from(half::f16::MIN.to_bits()),
        i64::from(half::f16::MAX.to_bits()),
        i64::from(f32::MIN.to_bits()),
        i64::from(f32::MAX.to_bits()),
        f64::MIN.to_bits() as i64,
        f64::MAX.to_bits() as i64,
    ]
}

fn run_test_printf(
    device: &VulkanDevice,
    in_buf: &candle_vulkan_kernels::BufferView<i64>,
    out_buf: &candle_vulkan_kernels::BufferView<i64>,
) -> candle_core::Result<()> {
    let kernels = device.kernels();
    let in_buf = in_buf.clone();
    let out_buf = out_buf.clone();
    device.execute(move |cbb| {
        candle_vulkan_kernels::call_test_printf(cbb, &kernels, &in_buf, &out_buf)
            .map_err(|e| e.to_string())
    })
}

#[test]
fn test_vulkan_shader_printf() {
    (*INIT);
    let Some(dev) = device() else { return };
    let vd = dev.as_vulkan_device().unwrap();
    if !vd.supports_f64() {
        eprintln!("skipping shader printf test: test_printf includes f64");
        return;
    }
    let words = printf_probe_words();
    let in_storage = vd
        .storage_from_cpu_storage(&candle_core::CpuStorage::I64(words.clone()))
        .unwrap();
    let out_storage = vd.zeros_impl(&Shape::from(18), DType::I64).unwrap();
    let in_buf = match in_storage.buffer() {
        VulkanStorageBuffer::I64(b) => b.clone(),
        _ => panic!("expected I64 storage buffer"),
    };
    let out_buf = match out_storage.buffer() {
        VulkanStorageBuffer::I64(b) => b.clone(),
        _ => panic!("expected I64 storage buffer"),
    };
    if std::env::var("CANDLE_VULKAN_TEST_PRINTF_CHILD").is_ok() {
        run_test_printf(vd, &in_buf, &out_buf).unwrap();
        let cpu = out_storage.to_cpu_storage().unwrap();
        assert_eq!(cpu.as_slice::<i64>().unwrap(), words.as_slice());
        return;
    }
    run_test_printf(vd, &in_buf, &out_buf).unwrap();
    let cpu = out_storage.to_cpu_storage().unwrap();
    assert_eq!(cpu.as_slice::<i64>().unwrap(), words.as_slice());
    if std::env::var("VK_LAYER_PRINTF_ENABLE").is_err() {
        eprintln!("VK_LAYER_PRINTF_ENABLE not set: test_printf data path verified only");
        return;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("test_vulkan_shader_printf")
        .arg("--exact")
        .env("CANDLE_VULKAN_TEST_PRINTF_CHILD", "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .unwrap();
    let mut captured = String::new();
    let mut stdout = child.stdout.take().unwrap();
    std::io::Read::read_to_string(&mut stdout, &mut captured).unwrap();
    assert!(
        child.wait().unwrap().success(),
        "printf child process failed"
    );
    for line in [
        "Expected u8 lowest value '0', actual value '0'",
        "Expected f32 highest value '3.4028234663852886e+38'",
        "Expected f64 highest value '1.7976931348623157e+308'",
    ] {
        assert!(
            captured.contains(line),
            "missing printf output {line:?}:\n{captured}"
        );
    }
}

// ---------------------------------------------------------------------------
// V2 dense ops
// ---------------------------------------------------------------------------

/// `matmul` (2D and 3D, standard and transposed rhs) vs the CPU backend.
#[test]
fn test_vulkan_matmul() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    // 2D: (4,8) @ (8,6) and (4,8) @ (6,8)^T.
    let a: Vec<f32> = (0..32).map(|i| (i as f32) * 0.2 - 3.0).collect();
    let b: Vec<f32> = (0..48).map(|i| (i as f32) * 0.1 - 2.0).collect();
    let ag = candle_core::Tensor::new(a.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((4, 8)))
        .unwrap();
    let ac = candle_core::Tensor::new(a.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((4, 8)))
        .unwrap();
    let bg = candle_core::Tensor::new(b.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((8, 6)))
        .unwrap();
    let bc = candle_core::Tensor::new(b.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((8, 6)))
        .unwrap();
    let g = ag.clone().matmul(&bg).unwrap();
    let c = ac.clone().matmul(&bc).unwrap();
    for (x, y) in g
        .to_vec2::<f32>()
        .unwrap()
        .into_iter()
        .flatten()
        .zip(c.to_vec2::<f32>().unwrap().into_iter().flatten())
    {
        assert!(
            (x - y).abs() < 1e-3 * (1.0 + y.abs()),
            "matmul: gpu {x} cpu {y}"
        );
    }
    // Transposed rhs: (4,8) @ (6,8)^T -> (4,6).
    let bt_g = candle_core::Tensor::new(b.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((6, 8)))
        .unwrap();
    let bt_c = candle_core::Tensor::new(b.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((6, 8)))
        .unwrap();
    let g2 = ag.clone().matmul(&bt_g.t().unwrap()).unwrap();
    let c2 = ac.clone().matmul(&bt_c.t().unwrap()).unwrap();
    for (x, y) in g2
        .to_vec2::<f32>()
        .unwrap()
        .into_iter()
        .flatten()
        .zip(c2.to_vec2::<f32>().unwrap().into_iter().flatten())
    {
        assert!(
            (x - y).abs() < 1e-3 * (1.0 + y.abs()),
            "matmul T: gpu {x} cpu {y}"
        );
    }
    // 3D batched: (2,3,4) @ (2,4,5).
    let a3: Vec<f32> = (0..24).map(|i| (i as f32) * 0.3 - 2.0).collect();
    let b3: Vec<f32> = (0..40).map(|i| (i as f32) * 0.15 - 1.5).collect();
    let a3g = candle_core::Tensor::new(a3.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((2, 3, 4)))
        .unwrap();
    let a3c = candle_core::Tensor::new(a3.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((2, 3, 4)))
        .unwrap();
    let b3g = candle_core::Tensor::new(b3.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((2, 4, 5)))
        .unwrap();
    let b3c = candle_core::Tensor::new(b3.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((2, 4, 5)))
        .unwrap();
    let g3 = a3g.matmul(&b3g).unwrap();
    let c3 = a3c.matmul(&b3c).unwrap();
    for (x, y) in g3
        .to_vec3::<f32>()
        .unwrap()
        .into_iter()
        .flatten()
        .flatten()
        .zip(c3.to_vec3::<f32>().unwrap().into_iter().flatten().flatten())
    {
        assert!(
            (x - y).abs() < 1e-3 * (1.0 + y.abs()),
            "matmul 3d: gpu {x} cpu {y}"
        );
    }
    tracing::debug!("Vulkan device {gpu_id} matmul OK");
}

/// `avg_pool2d` vs the CPU backend.
#[test]
fn test_vulkan_avg_pool2d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    // (b, c, h, w) = (1, 2, 8, 8)
    let v: Vec<f32> = (0..128).map(|i| (i as f32) * 0.2 - 12.0).collect();
    let g = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    let c = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    for (k, s) in [
        ((2usize, 2usize), (2usize, 2usize)),
        ((3usize, 2usize), (1usize, 1usize)),
    ] {
        let gg = g.clone().avg_pool2d_with_stride(k, s).unwrap();
        let cc = c.clone().avg_pool2d_with_stride(k, s).unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (a, b) in gv.iter().zip(cv.iter()) {
            assert!(
                (a - b).abs() < 1e-5 * (1.0 + b.abs()),
                "avg_pool k={k:?} s={s:?}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} avg_pool2d OK");
}

/// `max_pool2d` vs the CPU backend.
#[test]
fn test_vulkan_max_pool2d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let v: Vec<f32> = (0..128).map(|i| (i as f32) * 0.2 - 12.0).collect();
    let g = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    let c = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    for (k, s) in [
        ((2usize, 2usize), (2usize, 2usize)),
        ((3usize, 2usize), (1usize, 1usize)),
    ] {
        let gg = g.clone().max_pool2d_with_stride(k, s).unwrap();
        let cc = c.clone().max_pool2d_with_stride(k, s).unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (a, b) in gv.iter().zip(cv.iter()) {
            assert!(
                (a - b).abs() < 1e-5 * (1.0 + b.abs()),
                "max_pool k={k:?} s={s:?}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} max_pool2d OK");
}

/// `upsample_nearest1d` vs the CPU backend.
#[test]
fn test_vulkan_upsample_nearest1d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let v: Vec<f32> = (0..48).map(|i| (i as f32) * 0.4 - 8.0).collect();
    let g = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((2, 3, 8)))
        .unwrap();
    let c = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((2, 3, 8)))
        .unwrap();
    for dst in [16usize, 8usize, 3usize] {
        let gg = g.clone().upsample_nearest1d(dst).unwrap();
        let cc = c.clone().upsample_nearest1d(dst).unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (a, b) in gv.iter().zip(cv.iter()) {
            assert!(
                (a - b).abs() < 1e-5 * (1.0 + b.abs()),
                "upsample1d dst={dst}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} upsample_nearest1d OK");
}

/// `upsample_nearest2d` vs the CPU backend.
#[test]
fn test_vulkan_upsample_nearest2d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let v: Vec<f32> = (0..128).map(|i| (i as f32) * 0.3 - 10.0).collect();
    let g = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    let c = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    for (h, w) in [(16usize, 16usize), (4usize, 12usize), (6usize, 3usize)] {
        let gg = g.clone().upsample_nearest2d(h, w).unwrap();
        let cc = c.clone().upsample_nearest2d(h, w).unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (a, b) in gv.iter().zip(cv.iter()) {
            assert!(
                (a - b).abs() < 1e-5 * (1.0 + b.abs()),
                "upsample2d {h}x{w}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} upsample_nearest2d OK");
}

/// `upsample_bilinear2d` (align_corners on/off, with/without scale) vs CPU.
#[test]
fn test_vulkan_upsample_bilinear2d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let v: Vec<f32> = (0..128).map(|i| (i as f32) * 0.3 - 10.0).collect();
    let g = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    let c = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 8, 8)))
        .unwrap();
    let cases: Vec<(String, candle_core::Tensor, candle_core::Tensor)> = vec![
        (
            "ac_false 16x16".into(),
            g.clone().upsample_bilinear2d(16, 16, false).unwrap(),
            c.clone().upsample_bilinear2d(16, 16, false).unwrap(),
        ),
        (
            "ac_true 6x10".into(),
            g.clone().upsample_bilinear2d(6, 10, true).unwrap(),
            c.clone().upsample_bilinear2d(6, 10, true).unwrap(),
        ),
        (
            "scale 2x -> 16x16".into(),
            g.clone()
                .upsample_bilinear2d_with_scale(2.0f64, 2.0f64, false)
                .unwrap(),
            c.clone()
                .upsample_bilinear2d_with_scale(2.0f64, 2.0f64, false)
                .unwrap(),
        ),
    ];
    for (name, gg, cc) in &cases {
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * (1.0 + b.abs()),
                "bilinear {name}: mismatch at {i}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} upsample_bilinear2d OK");
}

/// `conv1d` vs the CPU backend.
#[test]
fn test_vulkan_conv1d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let b = 2usize;
    let c_in = 3usize;
    let l_in = 12usize;
    let c_out = 4usize;
    let k = 4usize;
    let in_v: Vec<f32> = (0..b * c_in * l_in)
        .map(|i| (i as f32) * 0.1 - 5.0)
        .collect();
    let w_v: Vec<f32> = (0..c_out * c_in * k)
        .map(|i| (i as f32) * 0.05 - 0.9)
        .collect();
    let cases: Vec<(usize, usize, usize)> = vec![(0, 1, 1), (2, 2, 1), (1, 2, 2)];
    for (padding, stride, dilation) in cases {
        {
            let gin = candle_core::Tensor::new(in_v.as_slice(), &dev)
                .unwrap()
                .reshape(candle_core::Shape::from((b, c_in, l_in)))
                .unwrap();
            let gk = candle_core::Tensor::new(w_v.as_slice(), &dev)
                .unwrap()
                .reshape(candle_core::Shape::from((c_out, c_in, k)))
                .unwrap();
            let cin = candle_core::Tensor::new(in_v.as_slice(), &cpu)
                .unwrap()
                .reshape(candle_core::Shape::from((b, c_in, l_in)))
                .unwrap();
            let ck = candle_core::Tensor::new(w_v.as_slice(), &cpu)
                .unwrap()
                .reshape(candle_core::Shape::from((c_out, c_in, k)))
                .unwrap();
            let gg = gin.conv1d(&gk, padding, stride, dilation, 1).unwrap();
            let cc = cin.conv1d(&ck, padding, stride, dilation, 1).unwrap();
            let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(gv.len(), cv.len());
            for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4 * (1.0 + b.abs()),
                    "conv1d p={padding} s={stride} d={dilation} at {i}: gpu {a} cpu {b}"
                );
            }
        }
    }
    tracing::debug!("Vulkan device {gpu_id} conv1d OK");
}

/// `conv2d` vs the CPU backend.
#[test]
fn test_vulkan_conv2d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let b = 2usize;
    let c_in = 2usize;
    let i_h = 8usize;
    let i_w = 10usize;
    let c_out = 3usize;
    let k_h = 3usize;
    let k_w = 3usize;
    let in_v: Vec<f32> = (0..b * c_in * i_h * i_w)
        .map(|i| (i as f32) * 0.1 - 6.0)
        .collect();
    let w_v: Vec<f32> = (0..c_out * c_in * k_h * k_w)
        .map(|i| (i as f32) * 0.05 - 0.5)
        .collect();
    let cases: Vec<(usize, usize, usize)> = vec![(0, 1, 1), (1, 2, 1), (0, 1, 2)];
    for (padding, stride, dilation) in cases {
        let gin = candle_core::Tensor::new(in_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, i_h, i_w)))
            .unwrap();
        let gk = candle_core::Tensor::new(w_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((c_out, c_in, k_h, k_w)))
            .unwrap();
        let cin = candle_core::Tensor::new(in_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, i_h, i_w)))
            .unwrap();
        let ck = candle_core::Tensor::new(w_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((c_out, c_in, k_h, k_w)))
            .unwrap();
        let gg = gin.conv2d(&gk, padding, stride, dilation, 1).unwrap();
        let cc = cin.conv2d(&ck, padding, stride, dilation, 1).unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * (1.0 + b.abs()),
                "conv2d p={padding} s={stride} d={dilation} at {i}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} conv2d OK");
}

/// `conv_transpose1d` vs the CPU backend.
#[test]
fn test_vulkan_conv_transpose1d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let b = 2usize;
    let c_in = 3usize;
    let l_in = 6usize;
    let c_out = 4usize;
    let k = 4usize;
    let in_v: Vec<f32> = (0..b * c_in * l_in)
        .map(|i| (i as f32) * 0.2 - 3.0)
        .collect();
    let w_v: Vec<f32> = (0..c_in * c_out * k)
        .map(|i| (i as f32) * 0.05 - 0.9)
        .collect();
    let cases: Vec<(usize, usize, usize, usize)> = vec![(0, 0, 1, 1), (1, 0, 2, 1), (0, 1, 2, 2)];
    for (padding, out_padding, stride, dilation) in cases {
        let gin = candle_core::Tensor::new(in_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, l_in)))
            .unwrap();
        let gk = candle_core::Tensor::new(w_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((c_in, c_out, k)))
            .unwrap();
        let cin = candle_core::Tensor::new(in_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, l_in)))
            .unwrap();
        let ck = candle_core::Tensor::new(w_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((c_in, c_out, k)))
            .unwrap();
        let gg = gin
            .conv_transpose1d(&gk, padding, out_padding, stride, dilation, 1)
            .unwrap();
        let cc = cin
            .conv_transpose1d(&ck, padding, out_padding, stride, dilation, 1)
            .unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * (1.0 + b.abs()),
                "convtr1d p={padding} op={out_padding} s={stride} d={dilation} at {i}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} conv_transpose1d OK");
}

/// `conv_transpose2d` vs the CPU backend.
#[test]
fn test_vulkan_conv_transpose2d() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let b = 2usize;
    let c_in = 2usize;
    let i_h = 5usize;
    let i_w = 6usize;
    let c_out = 3usize;
    let k_h = 3usize;
    let k_w = 3usize;
    let in_v: Vec<f32> = (0..b * c_in * i_h * i_w)
        .map(|i| (i as f32) * 0.1 - 4.0)
        .collect();
    let w_v: Vec<f32> = (0..c_in * c_out * k_h * k_w)
        .map(|i| (i as f32) * 0.05 - 0.7)
        .collect();
    let cases: Vec<(usize, usize, usize, usize)> = vec![(0, 0, 1, 1), (1, 0, 2, 1), (0, 1, 2, 1)];
    for (padding, out_padding, stride, dilation) in cases {
        let gin = candle_core::Tensor::new(in_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, i_h, i_w)))
            .unwrap();
        let gk = candle_core::Tensor::new(w_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((c_in, c_out, k_h, k_w)))
            .unwrap();
        let cin = candle_core::Tensor::new(in_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, i_h, i_w)))
            .unwrap();
        let ck = candle_core::Tensor::new(w_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((c_in, c_out, k_h, k_w)))
            .unwrap();
        let gg = gin
            .conv_transpose2d(&gk, padding, out_padding, stride, dilation)
            .unwrap();
        let cc = cin
            .conv_transpose2d(&ck, padding, out_padding, stride, dilation)
            .unwrap();
        let gv: Vec<f32> = gg.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cv: Vec<f32> = cc.clone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * (1.0 + b.abs()),
                "convtr2d p={padding} op={out_padding} s={stride} d={dilation} at {i}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} conv_transpose2d OK");
}

/// Matmul for F16 (native half, F32 accumulate) vs the CPU backend.
#[test]
fn test_vulkan_matmul_f16() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let f: Vec<f32> = (0..32).map(|i| (i as f32) * 0.2 - 3.0).collect();
    let g: Vec<f32> = (0..48).map(|i| (i as f32) * 0.1 - 2.0).collect();
    let av: Vec<half::f16> = f.iter().map(|x| half::f16::from_f32(*x)).collect();
    let bv: Vec<half::f16> = g.iter().map(|x| half::f16::from_f32(*x)).collect();
    let ag = candle_core::Tensor::new(av.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((4, 8)))
        .unwrap();
    let ac = candle_core::Tensor::new(av.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((4, 8)))
        .unwrap();
    let bg = candle_core::Tensor::new(bv.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((8, 6)))
        .unwrap();
    let bc = candle_core::Tensor::new(bv.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((8, 6)))
        .unwrap();
    let gres = ag.clone().matmul(&bg).unwrap();
    let cres = ac.clone().matmul(&bc).unwrap();
    for (x, y) in gres
        .to_vec2::<half::f16>()
        .unwrap()
        .into_iter()
        .flatten()
        .zip(cres.to_vec2::<half::f16>().unwrap().into_iter().flatten())
    {
        assert!(
            (x.to_f32() - y.to_f32()).abs() < 0.05 * (1.0 + y.to_f32().abs()),
            "matmul f16: gpu {} cpu {}",
            x.to_f32(),
            y.to_f32()
        );
    }
    tracing::debug!("Vulkan device {gpu_id} matmul f16 OK");
}

/// Matmul for F64 (native double) vs the CPU backend.
#[test]
fn test_vulkan_matmul_f64() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    if !supports_f64(&dev) {
        eprintln!("skipping: device does not support shaderFloat64");
        return;
    }
    let cpu = candle_core::Device::Cpu;
    let f: Vec<f64> = (0..32).map(|i| (i as f64) * 0.2 - 3.0).collect();
    let g: Vec<f64> = (0..48).map(|i| (i as f64) * 0.1 - 2.0).collect();
    let ag = candle_core::Tensor::new(f.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((4, 8)))
        .unwrap();
    let ac = candle_core::Tensor::new(f.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((4, 8)))
        .unwrap();
    let bg = candle_core::Tensor::new(g.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((8, 6)))
        .unwrap();
    let bc = candle_core::Tensor::new(g.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((8, 6)))
        .unwrap();
    let gres = ag.clone().matmul(&bg).unwrap();
    let cres = ac.clone().matmul(&bc).unwrap();
    for (x, y) in gres
        .to_vec2::<f64>()
        .unwrap()
        .into_iter()
        .flatten()
        .zip(cres.to_vec2::<f64>().unwrap().into_iter().flatten())
    {
        assert!(
            (x - y).abs() < 1e-9 * (1.0 + y.abs()),
            "matmul f64: gpu {x} cpu {y}"
        );
    }
    tracing::debug!("Vulkan device {gpu_id} matmul f64 OK");
}

/// Matmul for BF16 (BFloat16) vs the CPU backend. The shapes are not
///
/// aligned to the cooperative-matrix GEMM gate (m, k, n multiples of
///
/// 16), so this exercises the f16-widening fallback path.
#[test]
fn test_vulkan_matmul_bf16() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let f: Vec<half::bf16> = (0..512)
        .map(|i| half::bf16::from_f32((i as f32) * 0.2 - 3.0))
        .collect();
    let g: Vec<half::bf16> = (0..384)
        .map(|i| half::bf16::from_f32((i as f32) * 0.1 - 2.0))
        .collect();
    let ag = candle_core::Tensor::new(f.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((32, 16)))
        .unwrap();
    let ac = candle_core::Tensor::new(f.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((32, 16)))
        .unwrap();
    let bg = candle_core::Tensor::new(g.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((16, 24)))
        .unwrap();
    let bc = candle_core::Tensor::new(g.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((16, 24)))
        .unwrap();
    let gres = ag.clone().matmul(&bg).unwrap();
    let cres = ac.clone().matmul(&bc).unwrap();
    for (x, y) in gres
        .to_vec2::<half::bf16>()
        .unwrap()
        .into_iter()
        .flatten()
        .zip(cres.to_vec2::<half::bf16>().unwrap().into_iter().flatten())
    {
        assert!(
            (x.to_f32() - y.to_f32()).abs() < 0.05 * (1.0 + y.to_f32().abs()),
            "matmul bf16: gpu {} cpu {}",
            x.to_f32(),
            y.to_f32()
        );
    }
    tracing::debug!("Vulkan device {gpu_id} matmul bf16 OK");
}

/// Matmul with m, k and n multiples of 16, the shapes the
///
/// cooperative-matrix GEMM kernels are gated on (the cooperative-
///
/// matrix load/store stride must be a multiple of the 16-element
///
/// tile row, and the lhs rows must not run past the end of the lhs
///
/// allocation): exercises the `linalg.CoopMat` kernels for F16 and
///
/// BF16 on capable devices (other shapes use the classic kernels,
///
/// covered by the plain matmul tests).
#[test]
fn test_vulkan_matmul_coopmat_aligned() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    // Path verification: this test exists to exercise the cooperative-matrix
    // GEMM. When the device (or probe) does not select coopmat, the matmuls
    // below would silently fall back to the tiled kernel and still compare
    // equal, so skip rather than validating the wrong path.
    let vdev = match &dev {
        candle_core::Device::Vulkan(v) => v,
        _ => unreachable!(),
    };
    if !vdev.coopmat_gemm_available(candle_core::DType::F16) {
        eprintln!("skipping: cooperative-matrix F16 GEMM not available on this device");
        return;
    }
    let cpu = candle_core::Device::Cpu;
    // The coopmat dispatch is only selected for matmuls of at least
    // ~0.5 GFLOP, so use a 1024^3 shape to exercise the coopmat path.
    let m = 1024usize;
    let k = 1024usize;
    let n = 1024usize;
    // Bounded values keep the products and the f16/bf16 accumulators in range.
    let f: Vec<f32> = (0..(m * k))
        .map(|i| ((i % 251) as f32) * 0.001 - 0.125)
        .collect();
    let g: Vec<f32> = (0..(k * n))
        .map(|i| ((i % 241) as f32) * 0.001 - 0.120)
        .collect();
    // F16.
    let af: Vec<half::f16> = f.iter().map(|x| half::f16::from_f32(*x)).collect();
    let gf: Vec<half::f16> = g.iter().map(|x| half::f16::from_f32(*x)).collect();
    let ag = candle_core::Tensor::new(af.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((m, k)))
        .unwrap();
    let ac = candle_core::Tensor::new(af.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((m, k)))
        .unwrap();
    let bg = candle_core::Tensor::new(gf.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((k, n)))
        .unwrap();
    let bc = candle_core::Tensor::new(gf.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((k, n)))
        .unwrap();
    let gres = ag.clone().matmul(&bg).unwrap();
    let cres = ac.clone().matmul(&bc).unwrap();
    let gv: Vec<half::f16> = gres
        .to_vec2::<half::f16>()
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let cv: Vec<half::f16> = cres
        .to_vec2::<half::f16>()
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let bads: Vec<(usize, f32, f32)> = gv
        .iter()
        .zip(cv.iter())
        .enumerate()
        .filter(|(_, (a, b))| (a.to_f32() - b.to_f32()).abs() >= 0.05 * (1.0 + b.to_f32().abs()))
        .map(|(i, (a, b))| (i, a.to_f32(), b.to_f32()))
        .collect();
    let first: Vec<(usize, f32, f32)> = bads.iter().take(24).cloned().collect();
    assert!(
        bads.is_empty(),
        "matmul f16 coopmat: {} mismatches, first: {first:?}",
        bads.len()
    );
    // BF16 coopmat needs shaderBFloat16CooperativeMatrix on top of the base
    // feature (e.g. RDNA 3.5 iGPUs lack it). Skip the BF16 leg rather than
    // silently validating the tiled fallback.
    if !vdev.coopmat_gemm_available(candle_core::DType::BF16) {
        eprintln!("skipping BF16 coopmat leg: not available on this device");
        return;
    }
    // BF16.
    let ab: Vec<half::bf16> = f.iter().map(|x| half::bf16::from_f32(*x)).collect();
    let gb: Vec<half::bf16> = g.iter().map(|x| half::bf16::from_f32(*x)).collect();
    let ag = candle_core::Tensor::new(ab.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((m, k)))
        .unwrap();
    let ac = candle_core::Tensor::new(ab.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((m, k)))
        .unwrap();
    let bg = candle_core::Tensor::new(gb.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((k, n)))
        .unwrap();
    let bc = candle_core::Tensor::new(gb.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((k, n)))
        .unwrap();
    let gres = ag.clone().matmul(&bg).unwrap();
    let cres = ac.clone().matmul(&bc).unwrap();
    for (x, y) in gres
        .to_vec2::<half::bf16>()
        .unwrap()
        .into_iter()
        .flatten()
        .zip(cres.to_vec2::<half::bf16>().unwrap().into_iter().flatten())
    {
        assert!(
            (x.to_f32() - y.to_f32()).abs() < 0.05 * (1.0 + y.to_f32().abs()),
            "matmul bf16 coopmat: gpu {} cpu {}",
            x.to_f32(),
            y.to_f32()
        );
    }
    tracing::debug!("Vulkan device {gpu_id} matmul coopmat-aligned OK");
}

/// conv1d for F16 (native half, F32 accumulate) vs the CPU backend.
#[test]
fn test_vulkan_conv1d_f16() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    let b = 2usize;
    let c_in = 3usize;
    let l_in = 12usize;
    let c_out = 4usize;
    let k = 4usize;
    let in_f: Vec<f32> = (0..b * c_in * l_in)
        .map(|i| (i as f32) * 0.1 - 5.0)
        .collect();
    let w_f: Vec<f32> = (0..c_out * c_in * k)
        .map(|i| (i as f32) * 0.05 - 0.9)
        .collect();
    let in_v: Vec<half::f16> = in_f.iter().map(|x| half::f16::from_f32(*x)).collect();
    let w_v: Vec<half::f16> = w_f.iter().map(|x| half::f16::from_f32(*x)).collect();
    for (padding, stride, dilation) in [(0, 1, 1), (2, 2, 1)] {
        let gin = candle_core::Tensor::new(in_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, l_in)))
            .unwrap();
        let gk = candle_core::Tensor::new(w_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((c_out, c_in, k)))
            .unwrap();
        let cin = candle_core::Tensor::new(in_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, l_in)))
            .unwrap();
        let ck = candle_core::Tensor::new(w_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((c_out, c_in, k)))
            .unwrap();
        let gg = gin.conv1d(&gk, padding, stride, dilation, 1).unwrap();
        let cc = cin.conv1d(&ck, padding, stride, dilation, 1).unwrap();
        let gv = gg
            .clone()
            .flatten_all()
            .unwrap()
            .to_vec1::<half::f16>()
            .unwrap();
        let cv = cc
            .clone()
            .flatten_all()
            .unwrap()
            .to_vec1::<half::f16>()
            .unwrap();
        assert_eq!(gv.len(), cv.len());
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                (a.to_f32() - b.to_f32()).abs() < 0.05 * (1.0 + b.to_f32().abs()),
                "conv1d f16 p={padding} s={stride} at {i}: gpu {} cpu {}",
                a.to_f32(),
                b.to_f32()
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} conv1d f16 OK");
}

/// conv1d for F64 (native double) vs the CPU backend.
#[test]
fn test_vulkan_conv1d_f64() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    if !supports_f64(&dev) {
        eprintln!("skipping: device does not support shaderFloat64");
        return;
    }
    let cpu = candle_core::Device::Cpu;
    let b = 2usize;
    let c_in = 3usize;
    let l_in = 12usize;
    let c_out = 4usize;
    let k = 4usize;
    let in_v: Vec<f64> = (0..b * c_in * l_in)
        .map(|i| (i as f64) * 0.1 - 5.0)
        .collect();
    let w_v: Vec<f64> = (0..c_out * c_in * k)
        .map(|i| (i as f64) * 0.05 - 0.9)
        .collect();
    for (padding, stride, dilation) in [(0, 1, 1), (2, 2, 1)] {
        let gin = candle_core::Tensor::new(in_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, l_in)))
            .unwrap();
        let gk = candle_core::Tensor::new(w_v.as_slice(), &dev)
            .unwrap()
            .reshape(candle_core::Shape::from((c_out, c_in, k)))
            .unwrap();
        let cin = candle_core::Tensor::new(in_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((b, c_in, l_in)))
            .unwrap();
        let ck = candle_core::Tensor::new(w_v.as_slice(), &cpu)
            .unwrap()
            .reshape(candle_core::Shape::from((c_out, c_in, k)))
            .unwrap();
        let gg = gin.conv1d(&gk, padding, stride, dilation, 1).unwrap();
        let cc = cin.conv1d(&ck, padding, stride, dilation, 1).unwrap();
        let gv = gg.clone().flatten_all().unwrap().to_vec1::<f64>().unwrap();
        let cv = cc.clone().flatten_all().unwrap().to_vec1::<f64>().unwrap();
        assert_eq!(gv.len(), cv.len());
        for (i, (a, b)) in gv.iter().zip(cv.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-9 * (1.0 + b.abs()),
                "conv1d f64 p={padding} s={stride} at {i}: gpu {a} cpu {b}"
            );
        }
    }
    tracing::debug!("Vulkan device {gpu_id} conv1d f64 OK");
}

#[test]
fn test_vulkan_avg_pool2d_f16() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let f: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let v: Vec<half::f16> = f.iter().map(|x| half::f16::from_f32(*x)).collect();
    let t = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 2, 4)))
        .unwrap();
    let out = t.avg_pool2d((2, 2)).unwrap();
    let got: Vec<f32> = out
        .flatten_all()
        .unwrap()
        .to_vec1::<half::f16>()
        .unwrap()
        .into_iter()
        .map(f32::from)
        .collect();
    let cpu = candle_core::Device::Cpu;
    let tc = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 2, 4)))
        .unwrap();
    let exp: Vec<f32> = tc
        .avg_pool2d((2, 2))
        .unwrap()
        .to_dtype(candle_core::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(got.len(), exp.len());
    for (g, e) in got.iter().zip(exp.iter()) {
        assert!((g - e).abs() < 0.05f32, "got {} vs exp {}", g, e);
    }
}

#[test]
fn test_vulkan_max_pool2d_f64() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    if !supports_f64(&dev) {
        eprintln!("skipping: device does not support shaderFloat64");
        return;
    }
    let f: Vec<f64> = (0..16).map(|i| (i as f64) * 0.5 - 3.0).collect();
    let t = candle_core::Tensor::new(f.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 2, 4)))
        .unwrap();
    let out = t.max_pool2d((2, 2)).unwrap();
    let got: Vec<f64> = out.flatten_all().unwrap().to_vec1().unwrap();
    let cpu = candle_core::Device::Cpu;
    let tc = candle_core::Tensor::new(f.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 2, 4)))
        .unwrap();
    let exp: Vec<f64> = tc
        .max_pool2d((2, 2))
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(got.len(), exp.len());
    for (g, e) in got.iter().zip(exp.iter()) {
        assert!((g - e).abs() < 1e-9f64, "got {} vs exp {}", g, e);
    }
}

#[test]
fn test_vulkan_upsample_nearest2d_f16() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let f: Vec<f32> = (0..8).map(|i| (i as f32) * 0.5 - 1.0).collect();
    let v: Vec<half::f16> = f.iter().map(|x| half::f16::from_f32(*x)).collect();
    let t = candle_core::Tensor::new(v.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 2, 2)))
        .unwrap();
    let out = t.upsample_nearest2d(4, 4).unwrap();
    let got: Vec<f32> = out
        .to_dtype(candle_core::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let cpu = candle_core::Device::Cpu;
    let tc = candle_core::Tensor::new(v.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((1, 2, 2, 2)))
        .unwrap();
    let exp: Vec<f32> = tc
        .upsample_nearest2d(4, 4)
        .unwrap()
        .to_dtype(candle_core::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(got.len(), exp.len());
    for (g, e) in got.iter().zip(exp.iter()) {
        assert!((g - e).abs() < 0.05f32, "got {} vs exp {}", g, e);
    }
}

#[test]
fn test_vulkan_rms_norm() {
    use candle_core::backend::BackendDevice;
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let n_rows = 5usize;
    let n = 64usize;
    let eps: f64 = 1e-6;
    let x_vals: Vec<f32> = (0..n_rows * n)
        .map(|i| ((i % 7) as f32) * 0.3 - 1.0)
        .collect();
    let alpha_vals: Vec<f32> = (0..n).map(|i| 1.0 + ((i % 5) as f32) * 0.2).collect();
    // CPU reference
    let mut ref_t = vec![0.0f32; n_rows * n];
    for i in 0..n_rows {
        let base = i * n;
        let sum2: f32 = (0..n).map(|j| x_vals[base + j] * x_vals[base + j]).sum();
        let m = (sum2 / n as f32 + eps as f32).sqrt();
        for j in 0..n {
            ref_t[base + j] = x_vals[base + j] / m * alpha_vals[j];
        }
    }
    for dtype in [
        candle_core::DType::F32,
        candle_core::DType::F16,
        candle_core::DType::BF16,
    ] {
        let shape = (n_rows, n);
        let in_storage = match dtype {
            candle_core::DType::F32 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F32(x_vals.clone()))
                .unwrap(),
            candle_core::DType::BF16 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::BF16(
                    x_vals.iter().map(|v| half::bf16::from_f32(*v)).collect(),
                ))
                .unwrap(),
            _ => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F16(
                    x_vals.iter().map(|v| half::f16::from_f32(*v)).collect(),
                ))
                .unwrap(),
        };
        let alpha_storage = match dtype {
            candle_core::DType::F32 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F32(alpha_vals.clone()))
                .unwrap(),
            candle_core::DType::BF16 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::BF16(
                    alpha_vals
                        .iter()
                        .map(|v| half::bf16::from_f32(*v))
                        .collect(),
                ))
                .unwrap(),
            _ => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F16(
                    alpha_vals.iter().map(|v| half::f16::from_f32(*v)).collect(),
                ))
                .unwrap(),
        };
        let in_l = candle_core::Layout::contiguous(shape);
        let alpha_l = candle_core::Layout::contiguous(n);
        let out = in_storage
            .rms_norm(&in_l, &alpha_storage, &alpha_l, eps)
            .unwrap();
        assert_eq!(out.dtype(), dtype, "rms_norm output dtype mismatch");
        let out_cpu = out.to_cpu_storage().unwrap();
        let out_f32: Vec<f32> = match out_cpu {
            candle_core::CpuStorage::F32(v) => v,
            candle_core::CpuStorage::F16(v) => v.iter().map(|v| v.to_f32()).collect(),
            candle_core::CpuStorage::BF16(v) => v.iter().map(|v| v.to_f32()).collect(),
            _ => panic!("unexpected out dtype"),
        };
        assert_eq!(out_f32.len(), ref_t.len(), "rms_norm length mismatch");
        let max_err = out_f32
            .iter()
            .zip(ref_t.iter())
            .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
            .fold(0.0f32, f32::max);
        let tol = if dtype == candle_core::DType::BF16 {
            1e-2
        } else {
            2e-3
        };
        assert!(
            max_err <= tol,
            "{dtype:?}: rms_norm max_err {max_err} exceeds {tol}"
        );
    }
    tracing::debug!("Vulkan rms_norm OK for F32 + F16 + BF16");
}

/// LayerNorm (fused mean/variance reduction + normalize) vs the CPU reference,
/// with a row longer than the workgroup so each thread folds multiple columns.
#[test]
fn test_vulkan_layer_norm() {
    use candle_core::backend::BackendDevice;
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let n_rows = 3usize;
    let n = 512usize;
    let eps = 1e-5f64;
    let x: Vec<f32> = (0..n_rows * n).map(|i| (i as f32) * 0.01 - 2.0).collect();
    let alpha: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001 + 0.5).collect();
    let beta: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.1).collect();
    let mut ref_t = vec![0.0f32; n_rows * n];
    for i in 0..n_rows {
        let base = i * n;
        let sum: f64 = (0..n).map(|j| x[base + j] as f64).sum();
        let sum2: f64 = (0..n).map(|j| (x[base + j] as f64).powi(2)).sum();
        let mean = sum / n as f64;
        let var = sum2 / n as f64 - mean * mean;
        let inv_std = 1.0 / (var + eps).sqrt();
        for j in 0..n {
            ref_t[base + j] =
                ((x[base + j] as f64 - mean) * inv_std * alpha[j] as f64 + beta[j] as f64) as f32;
        }
    }
    let in_storage = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(x))
        .unwrap();
    let alpha_storage = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(alpha))
        .unwrap();
    let beta_storage = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(beta))
        .unwrap();
    let in_l = candle_core::Layout::contiguous((n_rows, n));
    let p_l = candle_core::Layout::contiguous(n);
    let out = in_storage
        .layer_norm(&in_l, &alpha_storage, &p_l, &beta_storage, &p_l, eps)
        .unwrap();
    let out_f32 = match out.to_cpu_storage().unwrap() {
        candle_core::CpuStorage::F32(v) => v,
        _ => panic!("unexpected out dtype"),
    };
    let max_err = out_f32
        .iter()
        .zip(ref_t.iter())
        .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
        .fold(0.0f32, f32::max);
    assert!(max_err <= 2e-3, "layer_norm max_err {max_err} exceeds 2e-3");
    tracing::debug!("Vulkan layer_norm OK (max_err {max_err})");
}

#[test]
fn test_vulkan_softmax_last_dim() {
    use candle_core::backend::BackendDevice;
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let n_rows = 4usize;
    let n = 32usize;
    let x_vals: Vec<f32> = (0..n_rows * n)
        .map(|i| ((i % 11) as f32) * 0.4 - 2.0)
        .collect();
    // CPU reference (numerically-stable softmax per row)
    let mut ref_t = vec![0.0f32; n_rows * n];
    for i in 0..n_rows {
        let base = i * n;
        let mx = (0..n)
            .map(|j| x_vals[base + j])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = (0..n).map(|j| (x_vals[base + j] - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for j in 0..n {
            ref_t[base + j] = exps[j] / sum;
        }
    }
    for dtype in [
        candle_core::DType::F32,
        candle_core::DType::F16,
        candle_core::DType::BF16,
    ] {
        let shape = (n_rows, n);
        let in_storage = match dtype {
            candle_core::DType::F32 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F32(x_vals.clone()))
                .unwrap(),
            candle_core::DType::BF16 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::BF16(
                    x_vals.iter().map(|v| half::bf16::from_f32(*v)).collect(),
                ))
                .unwrap(),
            _ => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F16(
                    x_vals.iter().map(|v| half::f16::from_f32(*v)).collect(),
                ))
                .unwrap(),
        };
        let in_l = candle_core::Layout::contiguous(shape);
        let out = in_storage.softmax_last_dim(&in_l).unwrap();
        assert_eq!(out.dtype(), dtype, "softmax output dtype mismatch");
        let out_cpu = out.to_cpu_storage().unwrap();
        let out_f32: Vec<f32> = match out_cpu {
            candle_core::CpuStorage::F32(v) => v,
            candle_core::CpuStorage::F16(v) => v.iter().map(|v| v.to_f32()).collect(),
            candle_core::CpuStorage::BF16(v) => v.iter().map(|v| v.to_f32()).collect(),
            _ => panic!("unexpected out dtype"),
        };
        assert_eq!(out_f32.len(), ref_t.len(), "softmax length mismatch");
        let max_err = out_f32
            .iter()
            .zip(ref_t.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // bf16 has an 8-bit mantissa, so its output values are quantized to
        // ~0.4% before comparison; use a looser tolerance for it.
        let (tol, sum_tol) = if dtype == candle_core::DType::BF16 {
            (1e-2, 1e-2)
        } else {
            (2e-3, 1e-3)
        };
        assert!(
            max_err <= tol,
            "{dtype:?}: softmax max_err {max_err} exceeds {tol}"
        );
        // each row must sum to 1
        for i in 0..n_rows {
            let row_sum: f32 = (i * n..(i + 1) * n).map(|k| out_f32[k]).sum();
            assert!(
                (row_sum - 1.0).abs() <= sum_tol,
                "{dtype:?}: softmax row {i} sum {row_sum} != 1"
            );
        }
    }
    tracing::debug!("Vulkan softmax_last_dim OK for F32 + F16 + BF16");
}

/// Softmax with a row longer than the 256-thread workgroup: each thread walks a
/// strided slice of the row, so the parallel reduction spans multiple elements
/// per thread.
#[test]
fn test_vulkan_softmax_wide_row() {
    use candle_core::backend::BackendDevice;
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let n_rows = 3usize;
    let n = 1024usize;
    let x_vals: Vec<f32> = (0..n_rows * n)
        .map(|i| ((i % 37) as f32) * 0.13 - 2.0)
        .collect();
    let mut ref_t = vec![0.0f32; n_rows * n];
    for i in 0..n_rows {
        let base = i * n;
        let mx = (0..n)
            .map(|j| x_vals[base + j])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = (0..n).map(|j| (x_vals[base + j] - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for j in 0..n {
            ref_t[base + j] = exps[j] / sum;
        }
    }
    let in_storage = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(x_vals))
        .unwrap();
    let in_l = candle_core::Layout::contiguous((n_rows, n));
    let out = in_storage.softmax_last_dim(&in_l).unwrap();
    let out_f32 = match out.to_cpu_storage().unwrap() {
        candle_core::CpuStorage::F32(v) => v,
        _ => panic!("unexpected out dtype"),
    };
    let max_err = out_f32
        .iter()
        .zip(ref_t.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 2e-3,
        "softmax wide-row max_err {max_err} exceeds 2e-3"
    );
    tracing::debug!("Vulkan softmax wide row (n={n}) OK (max_err {max_err})");
}

#[test]
fn test_vulkan_rotary_emb() {
    use candle_core::backend::BackendDevice;
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let (b, h, t, d) = (1usize, 2usize, 4usize, 16usize);
    let half_d = d / 2;
    let src_vals: Vec<f32> = (0..b * h * t * d)
        .map(|i| ((i % 9) as f32) * 0.25 - 1.0)
        .collect();
    let cos_vals: Vec<f32> = (0..t * half_d).map(|i| f32::cos(i as f32 * 0.3)).collect();
    let sin_vals: Vec<f32> = (0..t * half_d).map(|i| f32::sin(i as f32 * 0.3)).collect();
    // CPU reference (candle contiguous, non-interleaved, 2D cos/sin)
    let mut ref_t = vec![0.0f32; b * h * t * d];
    for bh_i in 0..b * h {
        for i_t in 0..t {
            for i_d in 0..half_d {
                let i1 = bh_i * t * d + i_t * d + i_d;
                let i2 = i1 + half_d;
                let i_cs = i_t * half_d + i_d;
                let s1 = src_vals[i1];
                let s2 = src_vals[i2];
                let c = cos_vals[i_cs];
                let s = sin_vals[i_cs];
                ref_t[i1] = s1 * c - s2 * s;
                ref_t[i2] = s1 * s + s2 * c;
            }
        }
    }
    for dtype in [candle_core::DType::F32, candle_core::DType::F16] {
        let to_storage = |vals: &Vec<f32>| match dtype {
            candle_core::DType::F32 => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F32(vals.clone()))
                .unwrap(),
            _ => device
                .storage_from_cpu_storage(&candle_core::CpuStorage::F16(
                    vals.iter().map(|v| half::f16::from_f32(*v)).collect(),
                ))
                .unwrap(),
        };
        let src = to_storage(&src_vals);
        let cos_s = to_storage(&cos_vals);
        let sin_s = to_storage(&sin_vals);
        let src_l = candle_core::Layout::contiguous((b, h, t, d));
        let cos_l = candle_core::Layout::contiguous((t, half_d));
        let out = src.rope(&src_l, &cos_s, &cos_l, &sin_s, &cos_l).unwrap();
        assert_eq!(out.dtype(), dtype, "rope output dtype mismatch");
        let out_cpu = out.to_cpu_storage().unwrap();
        let out_f32: Vec<f32> = match out_cpu {
            candle_core::CpuStorage::F32(v) => v,
            candle_core::CpuStorage::F16(v) => v.iter().map(|v| v.to_f32()).collect(),
            _ => panic!("unexpected out dtype"),
        };
        assert_eq!(out_f32.len(), ref_t.len(), "rope length mismatch");
        let max_err = out_f32
            .iter()
            .zip(ref_t.iter())
            .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 2e-3,
            "{dtype:?}: rope max_err {max_err} exceeds 2e-3"
        );
    }
    tracing::debug!("Vulkan rotary_emb OK for F32 + F16");
}

/// Fused add + RMSNorm: `residual = x + h`, `norm = RMSNorm(residual) * alpha`.
#[test]
fn test_vulkan_fused_add_rms_norm() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let dev = candle_core::Device::Vulkan(device);
    let n_rows = 5usize;
    let n = 129usize; // not a multiple of the thread count
    let eps = 1e-5f32;
    fn prng(i: usize) -> f32 {
        let x =
            (i as u64).wrapping_mul(2654435761u64).wrapping_shr(11) as f32 / (1u64 << 21) as f32;
        x * 2.0 - 1.0
    }
    let x_data: Vec<f32> = (0..n_rows * n).map(|i| prng(i + 1)).collect();
    let h_data: Vec<f32> = (0..n_rows * n).map(|i| prng(i + 5000)).collect();
    let alpha_data: Vec<f32> = (0..n).map(|i| prng(i + 9000)).collect();
    let x = candle_core::Tensor::from_vec(x_data.clone(), (n_rows, n), &dev).unwrap();
    let h = candle_core::Tensor::from_vec(h_data.clone(), (n_rows, n), &dev).unwrap();
    let alpha = candle_core::Tensor::from_vec(alpha_data.clone(), (n,), &dev).unwrap();
    let (residual, norm) = x.fused_add_rms_norm(&h, &alpha, eps).unwrap();
    let residual_cpu = residual
        .to_device(&candle_core::Device::Cpu)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let norm_cpu = norm
        .to_device(&candle_core::Device::Cpu)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    // Reference: residual = x + h; norm = residual / m * alpha.
    let mut ref_residual = vec![0.0f32; n_rows * n];
    let mut ref_norm = vec![0.0f32; n_rows * n];
    for i in 0..n_rows {
        let sum2: f64 = (0..n)
            .map(|j| {
                let a = (x_data[i * n + j] + h_data[i * n + j]) as f64;
                ref_residual[i * n + j] = a as f32;
                a * a
            })
            .sum();
        let m = (sum2 / n as f64 + eps as f64).sqrt();
        for j in 0..n {
            ref_norm[i * n + j] =
                (ref_residual[i * n + j] as f64 / m * alpha_data[j] as f64) as f32;
        }
    }
    let res_err = residual_cpu
        .iter()
        .flatten()
        .zip(ref_residual.iter())
        .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
        .fold(0.0f32, f32::max);
    let norm_err = norm_cpu
        .iter()
        .flatten()
        .zip(ref_norm.iter())
        .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
        .fold(0.0f32, f32::max);
    assert!(
        res_err <= 2e-3,
        "fused_add_rms_norm residual max err {res_err} exceeds 2e-3"
    );
    assert!(
        norm_err <= 2e-3,
        "fused_add_rms_norm norm max err {norm_err} exceeds 2e-3"
    );
    tracing::debug!(
        "Vulkan fused add + rmsnorm matches the reference (residual {res_err}, norm {norm_err})"
    );
}

/// Fused single-query decode attention: Q f32, K/V f16 caches with
/// contiguous rows, GQA grouping and optional pre-allocated cache stride.
#[test]
fn test_vulkan_fused_decode_attention() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let dev = candle_core::Device::Vulkan(device);
    // Small case: not a multiple of the 32-wide workgroup; the kv_len is
    // not a multiple of the 128-position chunk either.
    check_fused_decode_attention(&dev, 4, 2, 16, 33, 0.5, None);
    // Large case: kv_len above the old 4096 kernel cap (two-kernel
    // flash-decode removes the cap), not a multiple of 128 or 32, and
    // enough chunks (40) to exercise the combine pass.
    check_fused_decode_attention(&dev, 4, 2, 16, 5000, 0.5, None);
    // Pre-allocated cache: the rows are strided by max_kv * head_dim
    // (larger than kv_len * head_dim), the layout the GPU KV cache
    // produces; the kernel must index with kv_stride, not kv_len * D.
    check_fused_decode_attention(&dev, 4, 2, 16, 33, 0.5, Some(64));
    check_fused_decode_attention(&dev, 4, 2, 16, 5000, 0.5, Some(8192));
    // Multi-query attention: a single KV head shared by every head.
    check_fused_decode_attention(&dev, 4, 1, 16, 33, 0.5, None);
    // Non-divisible GQA: num_heads / num_kv_heads is not an integer, so the
    // `h * num_kv_heads / num_heads` grouping is uneven (heads 6/4 -> [0,0,1,2,2,3]).
    check_fused_decode_attention(&dev, 6, 4, 16, 33, 0.5, None);
    // Edge cases: empty and single-position caches (num_chunks 0 and 1).
    check_fused_decode_attention(&dev, 4, 2, 16, 0, 0.5, None);
    check_fused_decode_attention(&dev, 4, 2, 16, 1, 0.5, None);
}
fn check_fused_decode_attention(
    dev: &candle_core::Device,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    scale: f32,
    max_kv: Option<usize>,
) {
    // Deterministic pseudo-random data in [-1, 1] (keeps exp() bounded).
    fn prng(i: usize) -> f32 {
        let x =
            (i as u64).wrapping_mul(2654435761u64).wrapping_shr(11) as f32 / (1u64 << 21) as f32;
        x * 2.0 - 1.0
    }
    let q_data: Vec<f32> = (0..num_heads * head_dim).map(|i| prng(i + 1)).collect();
    let k_data: Vec<f32> = (0..num_kv_heads * kv_len * head_dim)
        .map(|i| prng(i + 1000))
        .collect();
    let v_data: Vec<f32> = (0..num_kv_heads * kv_len * head_dim)
        .map(|i| prng(i + 2000))
        .collect();
    let q = candle_core::Tensor::from_vec(q_data.clone(), (num_heads, head_dim), dev).unwrap();
    // The Vulkan decode cache is f16: the kernel loads K/V as f16 and
    // accumulates in f32. The tensors are f16, and the reference below
    // uses the same f16-rounded values.
    let k_data_f16: Vec<half::f16> = k_data.iter().map(|&x| half::f16::from_f32(x)).collect();
    let v_data_f16: Vec<half::f16> = v_data.iter().map(|&x| half::f16::from_f32(x)).collect();
    let k_ref: Vec<f32> = k_data_f16.iter().map(|&x| x.to_f32()).collect();
    let v_ref: Vec<f32> = v_data_f16.iter().map(|&x| x.to_f32()).collect();
    // With a pre-allocated cache the k/v rows are strided: allocate
    // (num_kv_heads, max_kv, head_dim) and take a narrow view of the
    // first kv_len rows (the tail padding must never be read).
    let (k, v) = match max_kv {
        None => {
            let k = candle_core::Tensor::from_vec(
                k_data_f16.clone(),
                (num_kv_heads, kv_len, head_dim),
                dev,
            )
            .unwrap();
            let v = candle_core::Tensor::from_vec(
                v_data_f16.clone(),
                (num_kv_heads, kv_len, head_dim),
                dev,
            )
            .unwrap();
            (k, v)
        }
        Some(max_kv) => {
            let mut k_full = k_data_f16.clone();
            let mut v_full = v_data_f16.clone();
            k_full.resize(num_kv_heads * max_kv * head_dim, half::f16::from_f32(0.0));
            v_full.resize(num_kv_heads * max_kv * head_dim, half::f16::from_f32(0.0));
            let k = candle_core::Tensor::from_vec(k_full, (num_kv_heads, max_kv, head_dim), dev)
                .unwrap()
                .narrow(1, 0, kv_len)
                .unwrap();
            let v = candle_core::Tensor::from_vec(v_full, (num_kv_heads, max_kv, head_dim), dev)
                .unwrap()
                .narrow(1, 0, kv_len)
                .unwrap();
            (k, v)
        }
    };
    let out = q
        .fused_decode_attention(&k, &v, scale, num_kv_heads)
        .unwrap();
    let out_cpu = out
        .to_device(&candle_core::Device::Cpu)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    // Decomposed f32 reference with the same GQA block grouping.
    let mut ref_out = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let g = h * num_kv_heads / num_heads;
        let mut scores = vec![0.0f32; kv_len];
        for j in 0..kv_len {
            let mut s = 0.0f32;
            for d in 0..head_dim {
                s += q_data[h * head_dim + d] * k_ref[g * kv_len * head_dim + j * head_dim + d];
            }
            scores[j] = s * scale;
        }
        let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
        let sum = exps.iter().sum::<f32>();
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for j in 0..kv_len {
                acc += probs[j] * v_ref[g * kv_len * head_dim + j * head_dim + d];
            }
            ref_out[h * head_dim + d] = acc;
        }
    }
    let max_err = out_cpu
        .iter()
        .flatten()
        .zip(ref_out.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "fused_decode_attention (kv_len {kv_len}) max abs error {max_err} (expected < 1e-4)"
    );
    tracing::debug!("Vulkan fused decode attention (kv_len {kv_len}) matches the f32 reference (max err {max_err})");
}

/// 16x16 f16 matmul (single tile, single K slab): the smallest shape
///
/// that reaches the cooperative-matrix GEMM path (or its probe-driven
///
/// fallback to the classic kernel).
#[test]
fn test_vulkan_matmul_f16_coopmat() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    // Path verification: only meaningful when the cooperative-matrix kernel
    // is actually selected (16-multiple dims); otherwise the tiled fallback
    // would pass here and mask a coopmat regression.
    let vdev = match &dev {
        candle_core::Device::Vulkan(v) => v,
        _ => unreachable!(),
    };
    if !vdev.coopmat_gemm_available(candle_core::DType::F16) {
        eprintln!("skipping: cooperative-matrix F16 GEMM not available on this device");
        return;
    }
    let cpu = candle_core::Device::Cpu;
    // Large enough to select the cooperative-matrix dispatch (see the
    // ~0.5 GFLOP threshold in the Vulkan matmul path).
    let m = 1024usize;
    let k = 1024usize;
    let n = 1024usize;
    let f: Vec<half::f16> = (0..(m * k))
        .map(|i| half::f16::from_f32(((i % 251) as f32) * 0.001 - 0.125))
        .collect();
    let g: Vec<half::f16> = (0..(k * n))
        .map(|i| half::f16::from_f32(((i % 241) as f32) * 0.001 - 0.120))
        .collect();
    let ag = candle_core::Tensor::new(f.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((m, k)))
        .unwrap();
    let ac = candle_core::Tensor::new(f.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((m, k)))
        .unwrap();
    let bg = candle_core::Tensor::new(g.as_slice(), &dev)
        .unwrap()
        .reshape(candle_core::Shape::from((k, n)))
        .unwrap();
    let bc = candle_core::Tensor::new(g.as_slice(), &cpu)
        .unwrap()
        .reshape(candle_core::Shape::from((k, n)))
        .unwrap();
    let gres = ag.clone().matmul(&bg).unwrap();
    let cres = ac.clone().matmul(&bc).unwrap();
    let gv: Vec<half::f16> = gres
        .to_vec2::<half::f16>()
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let cv: Vec<half::f16> = cres
        .to_vec2::<half::f16>()
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let bads: Vec<(usize, f32, f32)> = gv
        .iter()
        .zip(cv.iter())
        .enumerate()
        .filter(|(_, (a, b))| (a.to_f32() - b.to_f32()).abs() >= 0.05 * (1.0 + b.to_f32().abs()))
        .map(|(i, (a, b))| (i, a.to_f32(), b.to_f32()))
        .collect();
    let first: Vec<(usize, f32, f32)> = bads.iter().take(5).cloned().collect();
    assert!(
        bads.is_empty(),
        "16x16 f16 matmul: {} mismatches, first: {first:?}",
        bads.len()
    );
}

/// One affine case: builds the f32 data, the CPU f32 reference
///
/// (`lhs @ rhs + bias`), and the GPU f16/bf16 results.
fn affine_case(
    dev: &candle_core::Device,
    cpu: &candle_core::Device,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    transposed: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    use candle_core::Tensor;
    let lhs: Vec<f32> = (0..batch * m * k)
        .map(|i| ((i % 7) as f32) * 0.1 - 0.5)
        .collect();
    let rhs: Vec<f32> = (0..batch * k * n)
        .map(|i| ((i % 5) as f32) * 0.1 - 0.3)
        .collect();
    let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 1.0).collect();
    // CPU reference in f32.
    let lc = if batch == 1 {
        Tensor::new(lhs.as_slice(), cpu)
            .unwrap()
            .reshape((m, k))
            .unwrap()
    } else {
        Tensor::new(lhs.as_slice(), cpu)
            .unwrap()
            .reshape((batch, m, k))
            .unwrap()
    };
    // The CPU reference must use the same matrix the GPU sees: the
    // transposed cases build the rhs as a (.., n, k) storage viewed as
    // (.., k, n), so mirror that construction here.
    let rc = if batch == 1 {
        if transposed {
            Tensor::new(rhs.as_slice(), cpu)
                .unwrap()
                .reshape((n, k))
                .unwrap()
                .t()
                .unwrap()
        } else {
            Tensor::new(rhs.as_slice(), cpu)
                .unwrap()
                .reshape((k, n))
                .unwrap()
        }
    } else if transposed {
        Tensor::new(rhs.as_slice(), cpu)
            .unwrap()
            .reshape((batch, n, k))
            .unwrap()
            .t()
            .unwrap()
    } else {
        Tensor::new(rhs.as_slice(), cpu)
            .unwrap()
            .reshape((batch, k, n))
            .unwrap()
    };
    let bc = Tensor::new(bias.as_slice(), cpu).unwrap();
    let ref_out = lc.matmul(&rc).unwrap().broadcast_add(&bc).unwrap();
    let ref_v: Vec<f32> = match ref_out.dims().len() {
        2 => ref_out
            .to_vec2::<f32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect(),
        _ => ref_out
            .to_vec3::<f32>()
            .unwrap()
            .into_iter()
            .flatten()
            .flatten()
            .collect(),
    };
    // GPU in f16 and bf16.
    let run = |dt: candle_core::DType| -> Vec<f32> {
        let conv = |v: &Vec<f32>| match dt {
            candle_core::DType::F16 => Tensor::new(
                v.iter()
                    .map(|x| half::f16::from_f32(*x))
                    .collect::<Vec<_>>()
                    .as_slice(),
                dev,
            )
            .unwrap(),
            _ => Tensor::new(
                v.iter()
                    .map(|x| half::bf16::from_f32(*x))
                    .collect::<Vec<_>>()
                    .as_slice(),
                dev,
            )
            .unwrap(),
        };
        let lg = if batch == 1 {
            conv(&lhs).reshape((m, k)).unwrap()
        } else {
            conv(&lhs).reshape((batch, m, k)).unwrap()
        };
        let rg = match (batch == 1, transposed) {
            (true, false) => conv(&rhs).reshape((k, n)).unwrap(),
            (true, true) => conv(&rhs).reshape((n, k)).unwrap().t().unwrap(),
            (false, false) => conv(&rhs).reshape((batch, k, n)).unwrap(),
            (false, true) => conv(&rhs).reshape((batch, n, k)).unwrap().t().unwrap(),
        };
        let bg = conv(&bias);
        let out = lg.affine_matmul(&rg, &bg).unwrap();
        match dt {
            candle_core::DType::F16 => {
                let v: Vec<half::f16> = match out.dims().len() {
                    2 => out
                        .to_vec2::<half::f16>()
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .collect(),
                    _ => out
                        .to_vec3::<half::f16>()
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .collect(),
                };
                v.into_iter().map(|x| x.to_f32()).collect()
            }
            _ => {
                let v: Vec<half::bf16> = match out.dims().len() {
                    2 => out
                        .to_vec2::<half::bf16>()
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .collect(),
                    _ => out
                        .to_vec3::<half::bf16>()
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .collect(),
                };
                v.into_iter().map(|x| x.to_f32()).collect()
            }
        }
    };
    let f16_v = run(candle_core::DType::F16);
    let bf16_v = run(candle_core::DType::BF16);
    (f16_v, bf16_v, ref_v)
}

#[test]
fn test_vulkan_affine_matmul() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    // (m, n, k, batch, rhs-transposed)
    let cases: Vec<(usize, usize, usize, usize, bool)> = vec![
        (16, 8, 16, 1, true),
        (16, 8, 16, 2, true),
        (16, 16, 32, 2, true),
        (17, 16, 32, 1, true),
        (17, 16, 32, 2, true),
    ];
    for (m, n, k, batch, transposed) in cases.iter().copied() {
        let (f16_v, bf16_v, ref_v) = affine_case(&dev, &cpu, m, n, k, batch, transposed);
        let label = format!("m={} n={} k={} b={} rt={}", m, n, k, batch, transposed);
        let f16_bad: Vec<(usize, f32, f32)> = f16_v
            .iter()
            .zip(ref_v.iter())
            .enumerate()
            .filter(|(_, (a, b))| (*a - *b).abs() >= 0.05 * (1.0 + b.abs()))
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(
            f16_bad.is_empty(),
            "f16 affine_matmul {label}: {} mismatches, first: {f16_bad:?}",
            f16_bad.len()
        );
        let bf16_bad: Vec<(usize, f32, f32)> = bf16_v
            .iter()
            .zip(ref_v.iter())
            .enumerate()
            .filter(|(_, (a, b))| (*a - *b).abs() >= 0.1 + 0.05 * b.abs())
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(
            bf16_bad.is_empty(),
            "bf16 affine_matmul {label}: {} mismatches, first: {bf16_bad:?}",
            bf16_bad.len()
        );
    }
}

#[test]
fn test_vulkan_argsort() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    // 3 rows x 64 cols, with duplicates (ties) to exercise the stable
    // (value, index) ordering that must match the CPU reference.
    let cols = 64usize;
    let rows = 3usize;
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let x = ((i % cols) as f32) * 0.37 - 5.0;
            (x * 3.0).round() / 3.0
        })
        .collect();
    let vg = candle_core::Tensor::new(vals.as_slice(), &dev)
        .unwrap()
        .reshape((rows, cols))
        .unwrap();
    let vc = candle_core::Tensor::new(vals.as_slice(), &cpu)
        .unwrap()
        .reshape((rows, cols))
        .unwrap();
    for asc in [true, false] {
        let gidx = vg.arg_sort_last_dim(asc).unwrap();
        let cidx = vc.arg_sort_last_dim(asc).unwrap();
        let g: Vec<u32> = gidx
            .to_vec2::<u32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let c: Vec<u32> = cidx
            .to_vec2::<u32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(g, c, "argsort asc={asc} indices differ from CPU");
    }
}

/// Direct storage-method coverage for the fused norm kernels
/// (`fused_add_rms_norm`, `fused_post_norm_add`); the Tensor-level fused
/// methods dispatch to these on f32 Vulkan tensors.
#[test]
fn test_vulkan_fused_rms_norm_kernels() {
    (*INIT);
    let Some(dev) = device() else { return };
    let vd = dev.as_vulkan_device().unwrap();
    let n_rows = 5usize;
    let n = 129usize;
    let eps = 1e-5f64;
    let x: Vec<f32> = (0..n_rows * n)
        .map(|i| ((i % 7) as f32) * 0.3 - 1.0)
        .collect();
    let h: Vec<f32> = (0..n_rows * n)
        .map(|i| ((i % 5) as f32) * 0.2 - 0.4)
        .collect();
    let alpha: Vec<f32> = (0..n).map(|i| 1.0 + ((i % 3) as f32) * 0.1).collect();
    let x_s = vd
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(x.clone()))
        .unwrap();
    let h_s = vd
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(h.clone()))
        .unwrap();
    let a_s = vd
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(alpha.clone()))
        .unwrap();
    let x_l = candle_core::Layout::contiguous((n_rows, n));
    let a_l = candle_core::Layout::contiguous(n);
    let as_f32 = |s: &candle_core::VulkanStorage| match s.to_cpu_storage().unwrap() {
        candle_core::CpuStorage::F32(v) => v,
        _ => panic!("expected F32"),
    };
    // residual = x + h; norm = RMSNorm(residual) * alpha
    let (residual, norm) = x_s
        .fused_add_rms_norm(&x_l, &h_s, &x_l, &a_s, &a_l, eps)
        .unwrap();
    let got_res = as_f32(&residual);
    let got_norm = as_f32(&norm);
    for i in 0..n_rows {
        let row = i * n;
        let mut sum2 = 0f64;
        for j in 0..n {
            let r = (x[row + j] + h[row + j]) as f64;
            sum2 += r * r;
            assert!((got_res[row + j] as f64 - r).abs() < 1e-4);
        }
        let m = (sum2 / n as f64 + eps).sqrt();
        for j in 0..n {
            let expected = got_res[row + j] as f64 / m * alpha[j] as f64;
            assert!(
                (got_norm[row + j] as f64 - expected).abs() < 2e-3 * (expected.abs() + 1.0),
                "fused_add_rms_norm row {i} col {j}: got {}, expected {expected}",
                got_norm[row + j]
            );
        }
    }
    // out = x + RMSNorm(h) * alpha
    let out = x_s
        .fused_post_norm_add(&x_l, &h_s, &x_l, &a_s, &a_l, eps)
        .unwrap();
    let got_out = as_f32(&out);
    for i in 0..n_rows {
        let row = i * n;
        let mut sum2 = 0f64;
        for j in 0..n {
            let v = h[row + j] as f64;
            sum2 += v * v;
        }
        let m = (sum2 / n as f64 + eps).sqrt();
        for j in 0..n {
            let expected = x[row + j] as f64 + h[row + j] as f64 / m * alpha[j] as f64;
            assert!(
                (got_out[row + j] as f64 - expected).abs() < 2e-3 * (expected.abs() + 1.0),
                "fused_post_norm_add row {i} col {j}: got {}, expected {expected}",
                got_out[row + j]
            );
        }
    }
}

/// Fused KV cache row append: f32 activation rows written into row `row`
/// of pre-allocated f16 caches, including a strided (pre-allocated) view.
#[test]
fn test_vulkan_kv_cache_append_rows() {
    (*INIT);
    let Some(dev) = device() else { return };
    let cpu = Device::Cpu;
    let (heads, max_len, dim) = (2usize, 5usize, 8usize);
    let k_data: Vec<f32> = (0..heads * dim).map(|i| i as f32 * 0.125 - 1.0).collect();
    let v_data: Vec<f32> = (0..heads * dim).map(|i| 1.0 - i as f32 * 0.0625).collect();
    let k = Tensor::from_vec(k_data.clone(), (heads, dim), &dev).unwrap();
    let v = Tensor::from_vec(v_data.clone(), (heads, dim), &dev).unwrap();
    let dst_k = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
    let dst_v = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
    let row = 2usize;
    k.kv_cache_append_rows(&v, &dst_k, &dst_v, row).unwrap();
    let got_k = dst_k
        .to_device(&cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let got_v = dst_v
        .to_device(&cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    for head in 0..heads {
        for r in 0..max_len {
            for col in 0..dim {
                let (exp_k, exp_v) = if r == row {
                    (
                        half::f16::from_f32(k_data[head * dim + col]).to_f32(),
                        half::f16::from_f32(v_data[head * dim + col]).to_f32(),
                    )
                } else {
                    (0.0, 0.0)
                };
                assert_eq!(
                    got_k[head][r][col], exp_k,
                    "k head {head} row {r} col {col}"
                );
                assert_eq!(
                    got_v[head][r][col], exp_v,
                    "v head {head} row {r} col {col}"
                );
            }
        }
    }
    // Strided view: narrow the row dim while keeping the full head stride.
    let view_k = dst_k.narrow(1, 0, 3).unwrap();
    let view_v = dst_v.narrow(1, 0, 3).unwrap();
    let k2 = Tensor::from_vec(vec![2.5f32; heads * dim], (heads, dim), &dev).unwrap();
    let v2 = Tensor::from_vec(vec![-1.5f32; heads * dim], (heads, dim), &dev).unwrap();
    k2.kv_cache_append_rows(&v2, &view_k, &view_v, 1).unwrap();
    let got_k2 = dst_k
        .to_device(&cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    for head in 0..heads {
        assert_eq!(
            got_k2[head][1],
            vec![half::f16::from_f32(2.5).to_f32(); dim],
            "strided k head {head}"
        );
        // The narrow view keeps the full head stride: head 1's row 1 lands
        // at offset max_len * dim + dim, not 3 * dim + dim.
        assert_eq!(
            got_k2[head][row],
            k_data[head * dim..(head + 1) * dim]
                .iter()
                .map(|&x| half::f16::from_f32(x).to_f32())
                .collect::<Vec<_>>(),
            "row {row} must be preserved for head {head}"
        );
    }
}

/// Dequantize test: for each `GgmlDType`, quantize a deterministic f32 tensor
/// on the CPU, dequantize on the CPU (the reference), then load the same raw
/// quantized bytes onto the Vulkan device and dequantize there. The two
/// dequantizations must agree. This validates all 15 Slang dequantize kernels.
#[test]
fn test_vulkan_dequantize_all_dtypes() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(vk_dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu_dev = candle_core::Device::Cpu;
    let dtypes: [candle_core::quantized::GgmlDType; 15] = [
        candle_core::quantized::GgmlDType::F32,
        candle_core::quantized::GgmlDType::F16,
        candle_core::quantized::GgmlDType::BF16,
        candle_core::quantized::GgmlDType::Q4_0,
        candle_core::quantized::GgmlDType::Q4_1,
        candle_core::quantized::GgmlDType::Q5_0,
        candle_core::quantized::GgmlDType::Q5_1,
        candle_core::quantized::GgmlDType::Q8_0,
        candle_core::quantized::GgmlDType::Q8_1,
        candle_core::quantized::GgmlDType::Q2K,
        candle_core::quantized::GgmlDType::Q3K,
        candle_core::quantized::GgmlDType::Q4K,
        candle_core::quantized::GgmlDType::Q5K,
        candle_core::quantized::GgmlDType::Q6K,
        candle_core::quantized::GgmlDType::Q8K,
    ];
    for dtype in dtypes {
        let tol = match dtype {
            candle_core::quantized::GgmlDType::F32
            | candle_core::quantized::GgmlDType::F16
            | candle_core::quantized::GgmlDType::BF16 => 0.0,
            _ => 1e-3,
        };
        let block = dtype.block_size();
        let n_blocks = 4usize;
        let elem_count = n_blocks * block;
        let base: Vec<f32> = (0..elem_count).map(|i| (i as f32) * 0.13 - 3.0).collect();
        let src = candle_core::Tensor::new(base.as_slice(), &cpu_dev).unwrap();
        let cpu_q = candle_core::quantized::QTensor::quantize(&src, dtype).unwrap();
        let ref_vals: Vec<f32> = cpu_q
            .dequantize(&cpu_dev)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let bytes = cpu_q.data().unwrap();
        let vk_storage =
            candle_core::quantized::QStorage::from_data(bytes, &vk_dev, dtype).unwrap();
        let vk_q = candle_core::quantized::QTensor::new(vk_storage, elem_count).unwrap();
        let vk_vals: Vec<f32> = vk_q
            .dequantize(&vk_dev)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(vk_vals.len(), ref_vals.len(), "{dtype:?} length mismatch");
        let max_diff = vk_vals
            .iter()
            .zip(ref_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= tol,
            "{dtype:?}: Vulkan dequantize max diff {max_diff} exceeds tolerance {tol}"
        );
        tracing::debug!("Vulkan device {gpu_id} dequantize {dtype:?} OK (max_diff={max_diff})");
    }
}

/// Quantized matmul (fwd) test: for each `GgmlDType`, quantize a `(n, k)`
/// weight matrix on the CPU, run the quantized matmul `x @ w^T` on Vulkan, and
/// compare against the CPU reference computed with the dequantized weights.
/// This validates `QVulkanStorage::fwd` for all 15 dtypes.
#[test]
fn test_vulkan_quantized_matmul() {
    use candle_core::Module;
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(vk_dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu_dev = candle_core::Device::Cpu;
    let dtypes: [candle_core::quantized::GgmlDType; 15] = [
        candle_core::quantized::GgmlDType::F32,
        candle_core::quantized::GgmlDType::F16,
        candle_core::quantized::GgmlDType::BF16,
        candle_core::quantized::GgmlDType::Q4_0,
        candle_core::quantized::GgmlDType::Q4_1,
        candle_core::quantized::GgmlDType::Q5_0,
        candle_core::quantized::GgmlDType::Q5_1,
        candle_core::quantized::GgmlDType::Q8_0,
        candle_core::quantized::GgmlDType::Q8_1,
        candle_core::quantized::GgmlDType::Q2K,
        candle_core::quantized::GgmlDType::Q3K,
        candle_core::quantized::GgmlDType::Q4K,
        candle_core::quantized::GgmlDType::Q5K,
        candle_core::quantized::GgmlDType::Q6K,
        candle_core::quantized::GgmlDType::Q8K,
    ];
    // (k, n) shapes: (256, 64) is a single quantized block per column;
    // k=1024 spans four blocks per column (multi-block indexing); n=1000 is
    // not a multiple of the 32-wide tile. m=1 exercises the fused
    // dequant+GEMM path (decode) for Q4_0 and Q4_K; m=4 exercises the
    // materialize-then-GEMM path.
    for &(k, n) in &[
        (256usize, 64usize),
        (1024usize, 64usize),
        (1024usize, 1024usize),
        (1024usize, 1000usize),
    ] {
        for m in [1usize, 4, 16, 17] {
            for dtype in dtypes {
                let w_vals: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.11 - 2.0).collect();
                let w_cpu = candle_core::Tensor::new(w_vals.as_slice(), &cpu_dev)
                    .unwrap()
                    .reshape((n, k))
                    .unwrap();
                let x_vals: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.17 - 1.0).collect();
                let x_cpu = candle_core::Tensor::new(x_vals.as_slice(), &cpu_dev)
                    .unwrap()
                    .reshape((m, k))
                    .unwrap();
                let w_q_cpu = candle_core::quantized::QTensor::quantize(&w_cpu, dtype).unwrap();
                let w_deq_cpu = w_q_cpu.dequantize(&cpu_dev).unwrap();
                let ref_t = x_cpu.matmul(&w_deq_cpu.t().unwrap()).unwrap();
                let ref_vals: Vec<f32> = ref_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let bytes = w_q_cpu.data().unwrap();
                let w_q_storage =
                    candle_core::quantized::QStorage::from_data(bytes, &vk_dev, dtype).unwrap();
                let w_q_vk = candle_core::quantized::QTensor::new(w_q_storage, (n, k)).unwrap();
                let qm = candle_core::quantized::QMatMul::from_qtensor(w_q_vk).unwrap();
                let x_vk = candle_core::Tensor::new(x_vals.as_slice(), &vk_dev)
                    .unwrap()
                    .reshape((m, k))
                    .unwrap();
                let out = qm.forward(&x_vk).unwrap();
                let out_vals: Vec<f32> = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert_eq!(
                    out_vals.len(),
                    ref_vals.len(),
                    "{dtype:?} matmul length mismatch"
                );
                let max_err = out_vals
                    .iter()
                    .zip(ref_vals.iter())
                    .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 1e-3,
                    "{dtype:?} m={m} k={k} n={n}: Vulkan quantized matmul max_err {max_err} exceeds 1e-3"
                );
                tracing::debug!(
                    "Vulkan device {gpu_id} quantized matmul {dtype:?} m={m} k={k} n={n} OK (max_err={max_err})"
                );
            }
        }
    }
}

/// Fused routed-MoE quantized GEMM: for each fused-MoE dtype, quantize a few
/// distinct (n, k) expert weight matrices, route (num_routes,) inputs to them,
/// run `QVulkanStorage::fused_moe_gemm`, and compare against the CPU reference
/// computed with the dequantized expert weights.
#[test]
fn test_vulkan_moe_gemm() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(vk_dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let vk_device = match &vk_dev {
        candle_core::Device::Vulkan(v) => v.clone(),
        _ => unreachable!(),
    };
    let cpu_dev = candle_core::Device::Cpu;
    let experts = 3usize;
    let n = 64usize;
    let k = 512usize; // multiple of the 256/32 block sizes across the dtypes
    let num_routes = 5usize;
    let dtypes = [
        candle_core::quantized::GgmlDType::Q2K,
        candle_core::quantized::GgmlDType::Q3K,
        candle_core::quantized::GgmlDType::Q4K,
        candle_core::quantized::GgmlDType::Q6K,
        candle_core::quantized::GgmlDType::Q8_0,
    ];
    for dtype in dtypes {
        // Distinct (n, k) f32 weights per expert; quantize each on the CPU and
        // concatenate the quantized bytes into the (experts, n, k) storage.
        let mut expert_deq: Vec<Vec<f32>> = Vec::new();
        let mut all_bytes: Vec<u8> = Vec::new();
        for e in 0..experts {
            let w: Vec<f32> = (0..n * k)
                .map(|i| i as f32 * 0.11 + e as f32 * 1.7 - 5.0)
                .collect();
            let w_t = candle_core::Tensor::new(w.as_slice(), &cpu_dev)
                .unwrap()
                .reshape((n, k))
                .unwrap();
            let q = candle_core::quantized::QTensor::quantize(&w_t, dtype).unwrap();
            expert_deq.push(
                q.dequantize(&cpu_dev)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
            all_bytes.extend_from_slice(&q.data().unwrap());
        }
        let lhs_vals: Vec<f32> = (0..num_routes * k).map(|i| i as f32 * 0.17 - 1.0).collect();
        let ids_vals: Vec<u32> = (0..num_routes)
            .map(|r| (r as u32 * 7919) % experts as u32)
            .collect();
        let q_storage = candle_core::quantized::QStorage::from_data(
            std::borrow::Cow::Owned(all_bytes),
            &vk_dev,
            dtype,
        )
        .unwrap();
        let candle_core::quantized::QStorage::Vulkan(moe) = q_storage else {
            panic!("expected Vulkan quantized storage");
        };
        let lhs = vk_device.storage_from_slice(&lhs_vals).unwrap();
        let ids = vk_device.storage_from_slice(&ids_vals).unwrap();
        let out = moe
            .fused_moe_gemm(&lhs, &ids, experts, n, k, num_routes)
            .unwrap();
        let out_vals = match out.to_cpu_storage().unwrap() {
            candle_core::CpuStorage::F32(v) => v,
            _ => panic!("fused moe gemm output must be f32"),
        };
        // CPU reference: out[r, j] = sum_i lhs[r, i] * W[ids[r], j, i].
        let mut ref_vals = vec![0.0f32; num_routes * n];
        for r in 0..num_routes {
            let e = ids_vals[r] as usize;
            let w = &expert_deq[e];
            for j in 0..n {
                let mut acc = 0.0;
                for i in 0..k {
                    acc += lhs_vals[r * k + i] * w[j * k + i];
                }
                ref_vals[r * n + j] = acc;
            }
        }
        assert_eq!(out_vals.len(), ref_vals.len(), "{dtype:?} length mismatch");
        let max_err = out_vals
            .iter()
            .zip(ref_vals.iter())
            .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-3,
            "{dtype:?}: Vulkan fused MoE GEMM max_err {max_err} exceeds 1e-3"
        );
        tracing::debug!("Vulkan device {gpu_id} fused MoE GEMM {dtype:?} OK (max_err={max_err})");
    }
}

/// Quantized embedding test: for each `GgmlDType`, quantize a `(rows, hidden)`
/// weight matrix on the CPU, gather rows on Vulkan via `QMatMul::embedding`,
/// and compare against the CPU reference (dequantized weights, index_select).
/// Covers both the multi-id (whole-matrix dequant + gather) and the single-id
/// (row-only dequant, decode) paths. Validates `QVulkanStorage::embedding` for
/// all 15 dtypes.
#[test]
fn test_vulkan_quantized_embedding() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(vk_dev) = candle_core::Device::new_vulkan(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu_dev = candle_core::Device::Cpu;
    let dtypes: [candle_core::quantized::GgmlDType; 15] = [
        candle_core::quantized::GgmlDType::F32,
        candle_core::quantized::GgmlDType::F16,
        candle_core::quantized::GgmlDType::BF16,
        candle_core::quantized::GgmlDType::Q4_0,
        candle_core::quantized::GgmlDType::Q4_1,
        candle_core::quantized::GgmlDType::Q5_0,
        candle_core::quantized::GgmlDType::Q5_1,
        candle_core::quantized::GgmlDType::Q8_0,
        candle_core::quantized::GgmlDType::Q8_1,
        candle_core::quantized::GgmlDType::Q2K,
        candle_core::quantized::GgmlDType::Q3K,
        candle_core::quantized::GgmlDType::Q4K,
        candle_core::quantized::GgmlDType::Q5K,
        candle_core::quantized::GgmlDType::Q6K,
        candle_core::quantized::GgmlDType::Q8K,
    ];
    let rows = 16usize;
    let hidden = 256usize;
    // Multi-id (prefill) exercises the whole-matrix dequant + gather path;
    // single-id (decode) exercises the row-only dequant fast path.
    let id_sets: [Vec<u32>; 4] = [vec![5, 11, 2, 15], vec![9], vec![0], vec![15]];
    for dtype in dtypes {
        let w_vals: Vec<f32> = (0..rows * hidden)
            .map(|i| (i as f32) * 0.07 - 2.0)
            .collect();
        let w_cpu = candle_core::Tensor::new(w_vals.as_slice(), &cpu_dev)
            .unwrap()
            .reshape((rows, hidden))
            .unwrap();
        let w_q_cpu = candle_core::quantized::QTensor::quantize(&w_cpu, dtype).unwrap();
        let w_deq_cpu = w_q_cpu.dequantize(&cpu_dev).unwrap();
        let bytes = w_q_cpu.data().unwrap();
        let w_q_storage =
            candle_core::quantized::QStorage::from_data(bytes, &vk_dev, dtype).unwrap();
        let w_q_vk = candle_core::quantized::QTensor::new(w_q_storage, (rows, hidden)).unwrap();
        let qm = candle_core::quantized::QMatMul::from_qtensor(w_q_vk).unwrap();
        for ids in &id_sets {
            let ids_cpu = candle_core::Tensor::new(&ids[..], &cpu_dev).unwrap();
            let ref_t = w_deq_cpu.index_select(&ids_cpu, 0).unwrap();
            let ref_vals: Vec<f32> = ref_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let ids_vk = candle_core::Tensor::new(&ids[..], &vk_dev).unwrap();
            let out = qm.embedding(&ids_vk).unwrap();
            let out_vals: Vec<f32> = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(
                out_vals.len(),
                ref_vals.len(),
                "{dtype:?} embedding length mismatch"
            );
            let max_err = out_vals
                .iter()
                .zip(ref_vals.iter())
                .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= 1e-5,
                "{dtype:?}: Vulkan quantized embedding max_err {max_err} exceeds 1e-5"
            );
            tracing::debug!(
                "Vulkan device {gpu_id} quantized embedding {dtype:?} ids={ids:?} OK (max_err={max_err})"
            );
        }
    }
}

#[test]
fn test_vulkan_dp4a_probe() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    // 256 packed u32: a[i] packs four i8 = i, b[i] packs i8 = (1,2,3,4).
    // dot4add_u8packed(a[i], b[i], 0) = i*1 + i*2 + i*3 + i*4 = 10*i. This
    // proves the VK_KHR_shader_integer_dot_product path (OpUDot,
    // PackedVectorFormat4x8Bit) actually compiles and runs on the device.
    let a_data: Vec<u32> = (0..256u32)
        .map(|i| i | (i << 8) | (i << 16) | (i << 24))
        .collect();
    let b_data: Vec<u32> = vec![1u32 | (2u32 << 8) | (3u32 << 16) | (4u32 << 24); 256];
    let a_storage = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::U32(a_data))
        .unwrap();
    let b_storage = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::U32(b_data))
        .unwrap();
    let out_storage = device
        .zeros_impl(&candle_core::Shape::from(256), candle_core::DType::U32)
        .unwrap();
    let a_buf = match a_storage.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::U32(b) => b.clone(),
        _ => panic!("expected U32 storage"),
    };
    let b_buf = match b_storage.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::U32(b) => b.clone(),
        _ => panic!("expected U32 storage"),
    };
    let out_buf = match out_storage.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::U32(b) => b.clone(),
        _ => panic!("expected U32 storage"),
    };
    let kernels = device.kernels();
    device
        .execute(move |cbb| {
            candle_vulkan_kernels::call_dp4a_probe_slang(cbb, &kernels, &a_buf, &b_buf, &out_buf)
                .map_err(|e| e.to_string())
        })
        .unwrap();
    let cpu = out_storage.to_cpu_storage().unwrap();
    let got = cpu.as_slice::<u32>().unwrap().to_vec();
    let expected: Vec<u32> = (0..256u32).map(|i| i * 10u32).collect();
    assert_eq!(got, expected, "dp4a probe result mismatch");
}

#[test]
fn test_vulkan_dp4a_q8_0_gemm() {
    (*INIT);
    let gpu_id = *GPU_ID;
    let Some(device) = VulkanDevice::new(gpu_id).ok() else {
        eprintln!("skipping: no Vulkan device available");
        return;
    };
    let cpu = candle_core::Device::Cpu;
    // Single-row lhs (decode), k = 64 (two Q8_0 blocks), n = 32 columns.
    let k = 64usize;
    let n = 32usize;
    let lhs: Vec<f32> = (0..k).map(|i| (i % 17) as f32 - 8.0).collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    // CPU reference: lhs @ dequant(Q8_0(W)).
    let lhs_cpu = candle_core::Tensor::new(lhs.as_slice(), &cpu)
        .unwrap()
        .reshape((1, k))
        .unwrap();
    let w_cpu = candle_core::Tensor::new(w.as_slice(), &cpu)
        .unwrap()
        .reshape((n, k))
        .unwrap();
    let w_q =
        candle_core::quantized::QTensor::quantize(&w_cpu, candle_core::quantized::GgmlDType::Q8_0)
            .unwrap();
    let w_deq = w_q.dequantize(&cpu).unwrap();
    let ref_t = lhs_cpu.matmul(&w_deq.t().unwrap()).unwrap();
    let ref_vals: Vec<f32> = ref_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let w_bytes = w_q.data().unwrap().to_vec();
    // DP4A path: quantize the lhs to i8, then the integer-dot GEMM.
    let lhs_s = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(lhs))
        .unwrap();
    let lhsq_s = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::U8(vec![0u8; k]))
        .unwrap();
    let scale_s = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(vec![0.0f32]))
        .unwrap();
    let w_s = device.upload_u8(&w_bytes).unwrap();
    let out_s = device
        .storage_from_cpu_storage(&candle_core::CpuStorage::F32(vec![0.0f32; n]))
        .unwrap();
    let lhs_b = match lhs_s.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
        _ => panic!("expected F32"),
    };
    let lhsq_b = match lhsq_s.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::U8(b) => b.clone(),
        _ => panic!("expected U8"),
    };
    let scale_b = match scale_s.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
        _ => panic!("expected F32"),
    };
    let out_b = match out_s.buffer() {
        candle_core::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
        _ => panic!("expected F32"),
    };
    let kernels = device.kernels();
    let qparams = candle_vulkan_kernels::UnaryParams {
        count: k as u64,
        extra: 0.0,
    };
    let gparams = candle_vulkan_kernels::push_constants::FusedQuantGemmParams {
        m: 1,
        n: n as u64,
        k: k as u64,
    };
    device
        .execute(move |cbb| {
            candle_vulkan_kernels::call_quantize_lhs_i8(
                cbb, &kernels, &lhs_b, &lhsq_b, &scale_b, &qparams,
            )
            .map_err(|e| e.to_string())?;
            candle_vulkan_kernels::call_fused_q8_0_gemm_dp4a(
                cbb, &kernels, &lhsq_b, &w_s, &scale_b, &out_b, &gparams, n,
            )
            .map_err(|e| e.to_string())?;
            Ok(())
        })
        .unwrap();
    let got_cpu = out_s.to_cpu_storage().unwrap();
    let got = got_cpu.as_slice::<f32>().unwrap();
    // The activation is quantized to i8, which adds a ~0.4% relative error
    // on top of the Q8_0 weight quantization; compare loosely.
    let bads: Vec<(usize, f32, f32)> = got
        .iter()
        .zip(ref_vals.iter())
        .enumerate()
        .filter(|(_, (a, b))| (*a - *b).abs() > 0.03 * (1.0 + b.abs()))
        .map(|(i, (a, b))| (i, *a, *b))
        .collect();
    assert!(
        bads.is_empty(),
        "dp4a q8_0 gemm: {} mismatches, first: {:?}",
        bads.len(),
        &bads[..bads.len().min(8)]
    );
}

/// Fused quantized gate/up GEMM + SiLU*mul epilogue: for every supported
/// decode dtype (and the fallback dtypes) quantize a concatenated
/// `(2 * inter, k)` gate/up weight, run `forward_gate_up_silu` on Vulkan and
/// compare against the dequantized CPU reference `silu(gate) * up`. Also
/// checks the multi-row (prefill) fallback.
#[test]
fn test_vulkan_fused_gate_up_silu_gemm() {
    use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
    use candle_core::{DType, Device, Tensor};
    (*INIT);
    let Some(vk_dev) = device() else { return };
    let cpu_dev = Device::Cpu;
    let supported = [
        GgmlDType::Q4_0,
        GgmlDType::Q4K,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_0,
        GgmlDType::Q8_1,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8K,
    ];
    let fallback = [
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::BF16,
        GgmlDType::Q4_1,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
    ];
    let run_case = |dtype: GgmlDType, k: usize, inter: usize, m: usize, x_3d: bool| -> f32 {
        let n = 2 * inter;
        let w_vals: Vec<f32> = (0..n * k)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 25.0)
            .collect();
        let x_vals: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13) % 29) as f32 - 14.0) / 14.0)
            .collect();
        let w_cpu = Tensor::new(w_vals.as_slice(), &cpu_dev)
            .unwrap()
            .reshape((n, k))
            .unwrap();
        let x_shape: candle_core::Shape = if x_3d {
            (1, m, k).into()
        } else {
            (m, k).into()
        };
        let x_ref = Tensor::new(x_vals.as_slice(), &cpu_dev)
            .unwrap()
            .reshape((m, k))
            .unwrap();
        let w_q_cpu = QTensor::quantize(&w_cpu, dtype).unwrap();
        let w_deq = w_q_cpu.dequantize(&cpu_dev).unwrap();
        let gate_w = w_deq.narrow(0, 0, inter).unwrap();
        let up_w = w_deq.narrow(0, inter, inter).unwrap();
        let gate_ref = x_ref.matmul(&gate_w.t().unwrap()).unwrap();
        let up_ref = x_ref.matmul(&up_w.t().unwrap()).unwrap();
        let expected = gate_ref.silu().unwrap().mul(&up_ref).unwrap();
        let expected_vals = expected
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let bytes = w_q_cpu.data().unwrap();
        let storage = QStorage::from_data(bytes, &vk_dev, dtype).unwrap();
        let w_q_vk = QTensor::new(storage, (n, k)).unwrap();
        let qm = QMatMul::from_qtensor(w_q_vk).unwrap();
        let x_vk = Tensor::new(x_vals.as_slice(), &vk_dev)
            .unwrap()
            .reshape(x_shape)
            .unwrap();
        let out = qm.forward_gate_up_silu(&x_vk, inter).unwrap();
        let expected_dims: Vec<usize> = if x_3d {
            vec![1, m, inter]
        } else {
            vec![m, inter]
        };
        assert_eq!(out.shape().dims(), expected_dims.as_slice());
        let got_vals = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got_vals.len(), expected_vals.len());
        got_vals
            .iter()
            .zip(expected_vals.iter())
            .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
            .fold(0.0f32, f32::max)
    };
    for &(k, inter) in &[(256usize, 64usize), (256, 100), (512, 96)] {
        for dtype in supported.iter().chain(fallback.iter()).copied() {
            let max_err = run_case(dtype, k, inter, 1, true);
            let tol = 2e-3;
            assert!(
                max_err <= tol,
                "fused gate-up {dtype:?} k={k} inter={inter} decode max_err {max_err} exceeds {tol}"
            );
            tracing::debug!(
                "Vulkan device {} fused gate-up {dtype:?} k={k} inter={inter} decode OK (max_err={max_err})",
                *GPU_ID
            );
        }
    }
    // Prefill (m > 1) and 2D decode fallbacks.
    for dtype in [GgmlDType::Q4_0, GgmlDType::Q4K, GgmlDType::F32] {
        let max_err = run_case(dtype, 256, 64, 4, false);
        assert!(
            max_err <= 2e-3,
            "fused gate-up {dtype:?} prefill fallback max_err {max_err} exceeds 2e-3"
        );
        let max_err = run_case(dtype, 256, 64, 1, false);
        assert!(
            max_err <= 2e-3,
            "fused gate-up {dtype:?} 2D decode max_err {max_err} exceeds 2e-3"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn norm_rope_ref(
    rows: &[Vec<f32>],
    alpha: &[f32],
    eps: f32,
    cos: &[f32],
    sin: &[f32],
) -> Vec<Vec<f32>> {
    let d = alpha.len();
    let half = d / 2;
    rows.iter()
        .map(|row| {
            let sum2: f32 = row.iter().map(|v| v * v).sum();
            let m = (sum2 / d as f32 + eps).sqrt();
            let mut out = vec![0.0f32; d];
            for j in 0..half {
                let x1 = (row[j] / m) * alpha[j];
                let x2 = (row[j + half] / m) * alpha[j + half];
                out[j] = x1 * cos[j] - x2 * sin[j];
                out[j + half] = x1 * sin[j] + x2 * cos[j];
            }
            out
        })
        .collect()
}

fn round_to_dtype(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F16 => half::f16::from_f32(v).to_f32(),
        DType::BF16 => half::bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

/// Fused decode Q/K per-head RMSNorm + RoPE + F16 KV-cache row write: compare
/// the fused Vulkan outputs/cache rows against the unfused reference over
/// several head-count/head-dim configurations, positions/cache rows, input
/// dtypes and cache dtypes (f16 fused, f32 fallback).
#[test]
fn test_vulkan_fused_qk_norm_rope_decode() {
    use candle_core::{DType, Device, Tensor};
    (*INIT);
    let Some(vk_dev) = device() else { return };
    let cpu_dev = Device::Cpu;
    let eps = 1e-6f32;
    let max_len = 8usize;
    let positions = [(0usize, 0usize), (1, 2), (3, 4), (5, 6)];
    for &(q_heads, kv_heads, d) in &[
        (4usize, 2usize, 64usize),
        (8, 4, 128),
        (4, 4, 32),
        (6, 1, 64),
        (3, 2, 256),
    ] {
        let half = d / 2;
        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            let q_vals: Vec<f32> = (0..q_heads * d)
                .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) / 11.0)
                .collect();
            let k_vals: Vec<f32> = (0..kv_heads * d)
                .map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) / 9.0)
                .collect();
            let v_vals: Vec<f32> = (0..kv_heads * d)
                .map(|i| (((i * 7 + 1) % 17) as f32 - 8.0) / 8.0)
                .collect();
            let qa_vals: Vec<f32> = (0..d)
                .map(|i| 0.5 + (((i * 5) % 13) as f32) / 13.0)
                .collect();
            let ka_vals: Vec<f32> = (0..d)
                .map(|i| 0.75 + (((i * 3) % 11) as f32) / 11.0)
                .collect();
            let q_rounded = Tensor::new(q_vals.as_slice(), &cpu_dev)
                .unwrap()
                .reshape((q_heads, d))
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let k_rounded = Tensor::new(k_vals.as_slice(), &cpu_dev)
                .unwrap()
                .reshape((kv_heads, d))
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let v_rounded = Tensor::new(v_vals.as_slice(), &cpu_dev)
                .unwrap()
                .reshape((kv_heads, d))
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let qa_rounded = Tensor::new(qa_vals.as_slice(), &cpu_dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let ka_rounded = Tensor::new(ka_vals.as_slice(), &cpu_dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let q_f32 = q_rounded
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let k_f32 = k_rounded
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let v_f32 = v_rounded
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let qa_f32 = qa_rounded
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let ka_f32 = ka_rounded
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let q_vk = q_rounded.to_device(&vk_dev).unwrap();
            let k_vk = k_rounded.to_device(&vk_dev).unwrap();
            let v_vk = v_rounded.to_device(&vk_dev).unwrap();
            let qa_vk = qa_rounded.to_device(&vk_dev).unwrap();
            let ka_vk = ka_rounded.to_device(&vk_dev).unwrap();
            let tol = match dtype {
                DType::F32 => 1e-4,
                DType::F16 => 3e-3,
                DType::BF16 => 2e-2,
                _ => unreachable!(),
            };
            for &cache_dtype in &[DType::F16, DType::F32, DType::BF16] {
                let k_cache_cpu =
                    Tensor::zeros((kv_heads, max_len, d), cache_dtype, &cpu_dev).unwrap();
                let v_cache_cpu =
                    Tensor::zeros((kv_heads, max_len, d), cache_dtype, &cpu_dev).unwrap();
                let k_cache_vk = k_cache_cpu.to_device(&vk_dev).unwrap();
                let v_cache_vk = v_cache_cpu.to_device(&vk_dev).unwrap();
                let mut expected_k_rows: Vec<Vec<Vec<f32>>> =
                    vec![vec![vec![0.0f32; d]; max_len]; kv_heads];
                let mut expected_v_rows: Vec<Vec<Vec<f32>>> =
                    vec![vec![vec![0.0f32; d]; max_len]; kv_heads];
                for &(pos, cache_row) in &positions {
                    let cos_vals: Vec<f32> = (0..half)
                        .map(|j| (0.1 * ((pos + 1) as f32) * ((j + 1) as f32)).cos())
                        .collect();
                    let sin_vals: Vec<f32> = (0..half)
                        .map(|j| (0.1 * ((pos + 1) as f32) * ((j + 1) as f32)).sin())
                        .collect();
                    let cos_rounded = Tensor::new(cos_vals.as_slice(), &cpu_dev)
                        .unwrap()
                        .reshape((1, half))
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let sin_rounded = Tensor::new(sin_vals.as_slice(), &cpu_dev)
                        .unwrap()
                        .reshape((1, half))
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let cos_f32 = cos_rounded
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec2::<f32>()
                        .unwrap()
                        .remove(0);
                    let sin_f32 = sin_rounded
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec2::<f32>()
                        .unwrap()
                        .remove(0);
                    let cos_vk = cos_rounded.to_device(&vk_dev).unwrap();
                    let sin_vk = sin_rounded.to_device(&vk_dev).unwrap();
                    let (q_out, k_out) = q_vk
                        .fused_qk_norm_rope_decode(
                            &k_vk,
                            &v_vk,
                            &qa_vk,
                            &ka_vk,
                            eps,
                            &cos_vk,
                            &sin_vk,
                            &k_cache_vk,
                            &v_cache_vk,
                            cache_row,
                        )
                        .unwrap();
                    assert_eq!(q_out.dtype(), dtype);
                    assert_eq!(k_out.dtype(), dtype);
                    let q_ref = norm_rope_ref(&q_f32, &qa_f32, eps, &cos_f32, &sin_f32);
                    let k_ref = norm_rope_ref(&k_f32, &ka_f32, eps, &cos_f32, &sin_f32);
                    let q_got = q_out
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec2::<f32>()
                        .unwrap();
                    let k_got = k_out
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec2::<f32>()
                        .unwrap();
                    for h in 0..q_heads {
                        for j in 0..d {
                            let exp = round_to_dtype(q_ref[h][j], dtype);
                            assert!(
                                close(q_got[h][j], exp, tol),
                                "q_out {dtype:?}/{cache_dtype:?} ({q_heads},{kv_heads},{d}) pos {pos} head {h} col {j}: {} vs {exp}",
                                q_got[h][j]
                            );
                        }
                    }
                    for h in 0..kv_heads {
                        for j in 0..d {
                            let exp = round_to_dtype(k_ref[h][j], dtype);
                            assert!(
                                close(k_got[h][j], exp, tol),
                                "k_out {dtype:?}/{cache_dtype:?} ({q_heads},{kv_heads},{d}) pos {pos} head {h} col {j}: {} vs {exp}",
                                k_got[h][j]
                            );
                            expected_k_rows[h][cache_row][j] =
                                round_to_dtype(k_ref[h][j], cache_dtype);
                            expected_v_rows[h][cache_row][j] =
                                round_to_dtype(v_f32[h][j], cache_dtype);
                        }
                    }
                    let k_cache_got = k_cache_vk
                        .to_device(&cpu_dev)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec3::<f32>()
                        .unwrap();
                    let v_cache_got = v_cache_vk
                        .to_device(&cpu_dev)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec3::<f32>()
                        .unwrap();
                    for h in 0..kv_heads {
                        for r in 0..max_len {
                            for j in 0..d {
                                let exp_k = expected_k_rows[h][r][j];
                                let exp_v = expected_v_rows[h][r][j];
                                // f16 cache values can differ by one f16 ulp
                                // when the f32 reduction order lands on a
                                // rounding boundary.
                                let ctol = match cache_dtype {
                                    DType::F32 => 1e-4,
                                    DType::F16 => 2e-3,
                                    DType::BF16 => 2e-2,
                                    _ => unreachable!(),
                                };
                                assert!(
                                    close(k_cache_got[h][r][j], exp_k, ctol),
                                    "k_cache {dtype:?}/{cache_dtype:?} ({q_heads},{kv_heads},{d}) row {r} head {h} col {j}: {} vs {exp_k}",
                                    k_cache_got[h][r][j]
                                );
                                assert!(
                                    close(v_cache_got[h][r][j], exp_v, ctol),
                                    "v_cache {dtype:?}/{cache_dtype:?} ({q_heads},{kv_heads},{d}) row {r} head {h} col {j}: {} vs {exp_v}",
                                    v_cache_got[h][r][j]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Fused quantized lm_head + greedy argmax: compare `QMatMul::forward_argmax`
/// against the existing unfused Vulkan `forward` logits + `argmax(D::Minus1)`
/// path on the same device across the supported decode quant dtypes, fallback
/// dtypes, vocabulary sizes (including non-multiples of the 32-column tile and
/// the Qwen3/Gemma3 vocabulary sizes), shapes and strided-lhs offsets. Exact
/// tie and NaN behavior is checked separately against the same unfused path.
#[test]
fn test_vulkan_fused_lm_head_argmax() {
    use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
    use candle_core::{Device, Module, Tensor};
    (*INIT);
    let Some(vk_dev) = device() else { return };
    let cpu_dev = Device::Cpu;

    let make_case = |dtype: GgmlDType,
                     n: usize,
                     k: usize,
                     x_shape: &[usize],
                     x_vals: &[f32],
                     w_vals: &[f32]|
     -> (Vec<u32>, Vec<u32>) {
        let w_cpu = Tensor::new(w_vals, &cpu_dev)
            .unwrap()
            .reshape((n, k))
            .unwrap();
        let w_q = QTensor::quantize(&w_cpu, dtype).unwrap();
        let bytes = w_q.data().unwrap();
        let storage = QStorage::from_data(bytes, &vk_dev, dtype).unwrap();
        let w_q_vk = QTensor::new(storage, (n, k)).unwrap();
        let qm = QMatMul::from_qtensor(w_q_vk).unwrap();
        let x_vk = Tensor::new(x_vals, &vk_dev)
            .unwrap()
            .reshape(x_shape.to_vec())
            .unwrap();
        let fused = qm.forward_argmax(&x_vk).unwrap();
        let fused_vals = fused.flatten_all().unwrap().to_vec1::<u32>().unwrap();
        let logits = qm.forward(&x_vk).unwrap();
        let unfused = logits.argmax(candle_core::D::Minus1).unwrap();
        let unfused_vals = unfused.flatten_all().unwrap().to_vec1::<u32>().unwrap();
        (fused_vals, unfused_vals)
    };

    // Supported quantized decode dtypes across vocab sizes (including
    // non-multiples of the 32-column workgroup tile), 2D and 3D shapes.
    let supported: &[(GgmlDType, usize)] = &[
        (GgmlDType::Q4_0, 64),
        (GgmlDType::Q5_0, 64),
        (GgmlDType::Q5_1, 64),
        (GgmlDType::Q8_0, 64),
        (GgmlDType::Q8_1, 64),
        (GgmlDType::Q4K, 256),
        (GgmlDType::Q5K, 256),
        (GgmlDType::Q6K, 256),
        (GgmlDType::Q8K, 256),
    ];
    for &(dtype, k) in supported {
        for &n in &[1usize, 31, 32, 33, 100, 1000] {
            let w_vals: Vec<f32> = (0..n * k)
                .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 25.0)
                .collect();
            let x_vals: Vec<f32> = (0..k)
                .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) / 14.0)
                .collect();
            for (shape, expected_dims) in &[
                (vec![1usize, k], vec![1usize]),
                (vec![1usize, 1usize, k], vec![1usize, 1usize]),
            ] {
                let (fused, unfused) = make_case(dtype, n, k, shape.as_slice(), &x_vals, &w_vals);
                assert_eq!(
                    fused, unfused,
                    "{dtype:?} n={n} shape={shape:?}: fused vs unfused"
                );
                let fused_t = candle_core::Tensor::new(fused.as_slice(), &cpu_dev)
                    .unwrap()
                    .reshape(expected_dims.to_vec())
                    .unwrap();
                assert_eq!(fused_t.dims(), expected_dims.as_slice());
            }
        }
    }

    // Fallback dtypes/backends path (non-quantized-fused dtypes still use
    // forward + argmax).
    for &(dtype, k) in &[
        (GgmlDType::F32, 32),
        (GgmlDType::F16, 32),
        (GgmlDType::BF16, 32),
        (GgmlDType::Q4_1, 32),
        (GgmlDType::Q2K, 256),
        (GgmlDType::Q3K, 256),
    ] {
        let n = 33usize;
        let w_vals: Vec<f32> = (0..n * k)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) / 18.0)
            .collect();
        let x_vals: Vec<f32> = (0..k)
            .map(|i| (((i * 7 + 1) % 17) as f32 - 8.0) / 8.0)
            .collect();
        let (fused, unfused) = make_case(dtype, n, k, &[1, k], &x_vals, &w_vals);
        assert_eq!(fused, unfused, "{dtype:?} fallback fused vs unfused");
    }

    // Prefill / multi-row fallback: logits-returning path handles every row.
    {
        let (n, k, m) = (100usize, 64usize, 4usize);
        let w_vals: Vec<f32> = (0..n * k)
            .map(|i| (((i * 23 + 5) % 97) as f32 - 48.0) / 24.0)
            .collect();
        let x_vals: Vec<f32> = (0..m * k)
            .map(|i| (((i * 11 + 2) % 31) as f32 - 15.0) / 15.0)
            .collect();
        let (fused, unfused) = make_case(GgmlDType::Q4_0, n, k, &[1, m, k], &x_vals, &w_vals);
        assert_eq!(fused, unfused, "multi-row fallback fused vs unfused");
    }

    // Strided lhs layout (non-zero start offset, as in Qwen3's
    // last-hidden-row narrow).
    {
        let (n, k, dtype) = (100usize, 64usize, GgmlDType::Q4_0);
        let w_vals: Vec<f32> = (0..n * k)
            .map(|i| (((i * 29 + 13) % 89) as f32 - 44.0) / 22.0)
            .collect();
        let w_cpu = Tensor::new(w_vals.as_slice(), &cpu_dev)
            .unwrap()
            .reshape((n, k))
            .unwrap();
        let w_q = QTensor::quantize(&w_cpu, dtype).unwrap();
        let bytes = w_q.data().unwrap();
        let storage = QStorage::from_data(bytes, &vk_dev, dtype).unwrap();
        let qm = QMatMul::from_qtensor(QTensor::new(storage, (n, k)).unwrap()).unwrap();
        let x_rows: Vec<f32> = (0..2 * k)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) / 11.0)
            .collect();
        let x_big = Tensor::new(x_rows.as_slice(), &vk_dev)
            .unwrap()
            .reshape((1, 2, k))
            .unwrap();
        let x_last = x_big.narrow(1, 1, 1).unwrap();
        let fused_last = qm.forward_argmax(&x_last).unwrap();
        let logits_last = qm.forward(&x_last).unwrap();
        let unfused_last = logits_last.argmax(candle_core::D::Minus1).unwrap();
        assert_eq!(
            fused_last.flatten_all().unwrap().to_vec1::<u32>().unwrap(),
            unfused_last
                .flatten_all()
                .unwrap()
                .to_vec1::<u32>()
                .unwrap(),
            "strided lhs offset fused vs unfused"
        );
        let x_small = Tensor::new(&x_rows[k..], &vk_dev)
            .unwrap()
            .reshape((1, 1, k))
            .unwrap();
        let fused_small = qm.forward_argmax(&x_small).unwrap();
        assert_eq!(
            fused_last.flatten_all().unwrap().to_vec1::<u32>().unwrap(),
            fused_small.flatten_all().unwrap().to_vec1::<u32>().unwrap(),
            "strided lhs offset vs contiguous copy"
        );
    }

    // Exact ties (duplicate weight rows): fused must match the existing
    // Vulkan argmax reduction, including ties crossing the 256-thread
    // stride used by reduce_ops.slang.
    for &(tie_a, tie_b) in &[(5usize, 37usize), (100, 300)] {
        let (n, k, dtype) = (400usize, 32usize, GgmlDType::Q4_0);
        let mut w_vals = vec![0.0f32; n * k];
        for row in [tie_a, tie_b] {
            for j in 0..k {
                w_vals[row * k + j] = 1.0;
            }
        }
        let x_vals = vec![1.0f32; k];
        let (fused, unfused) = make_case(dtype, n, k, &[1, k], &x_vals, &w_vals);
        assert_eq!(
            fused, unfused,
            "tie rows ({tie_a},{tie_b}): fused {fused:?} vs unfused {unfused:?}"
        );
        if (tie_a, tie_b) == (5, 37) {
            assert_eq!(fused, vec![5u32], "earliest tie index");
        }
    }

    // NaN lhs: every logit is NaN; both paths choose index 0 (the argmax
    // sentinel index).
    {
        let (n, k) = (100usize, 64usize);
        let w_vals: Vec<f32> = (0..n * k)
            .map(|i| (((i * 17 + 1) % 43) as f32 - 21.0) / 21.0)
            .collect();
        let mut x_vals: Vec<f32> = (0..k)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) / 6.0)
            .collect();
        x_vals[0] = f32::NAN;
        let (fused, unfused) = make_case(GgmlDType::Q4_0, n, k, &[1, k], &x_vals, &w_vals);
        assert_eq!(fused, unfused, "NaN lhs fused vs unfused");
        assert_eq!(fused, vec![0u32], "NaN lhs argmax index");
        assert_eq!(unfused, vec![0u32], "NaN lhs unfused argmax index");
    }

    // Large vocabularies matching the quantized Qwen3 (151936) and Gemma3
    // (262144) output projections, using the dtypes typical for those
    // quantized models (small k keeps the test data compact).
    for &(dtype, n, k) in &[
        (GgmlDType::Q4_0, 151936usize, 32usize),
        (GgmlDType::Q8_0, 262144usize, 32usize),
        (GgmlDType::Q4K, 151936usize, 256usize),
    ] {
        let w_vals: Vec<f32> = (0..n * k)
            .map(|i| (((i * 7 + 3) % 257) as f32 - 128.0) / 128.0)
            .collect();
        let x_vals: Vec<f32> = (0..k)
            .map(|i| (((i * 5 + 1) % 29) as f32 - 14.0) / 14.0)
            .collect();
        let (fused, unfused) = make_case(dtype, n, k, &[1, k], &x_vals, &w_vals);
        assert_eq!(fused, unfused, "large vocab {n} {dtype:?} fused vs unfused");
    }
}

/// Fused multi-row KV cache append (`Tensor::kv_cache_append_rows_batch`):
/// f32 activations written into f16 caches (single- and multi-row, including
/// a strided cache view) match the f16 round-to-nearest reference, and the
/// f16/f16 same-dtype fallback path writes the right rows.
#[test]
fn test_vulkan_kv_rows_append_batch() {
    use candle_core::{DType, Device, Tensor};
    (*INIT);
    let Some(dev) = device() else { return };
    let cpu = Device::Cpu;
    let (heads, max_len, dim) = (3usize, 7usize, 16usize);
    let make_rows = |rows: usize, seed: f32| -> (Vec<f32>, Vec<f32>) {
        let k: Vec<f32> = (0..heads * rows * dim)
            .map(|i| ((i as f32 + seed) % 31.0 - 15.0) / 8.0)
            .collect();
        let v: Vec<f32> = (0..heads * rows * dim)
            .map(|i| -((i as f32 + seed * 3.0) % 29.0 - 14.0) / 7.0)
            .collect();
        (k, v)
    };
    let check = |got: &Tensor, src: &[f32], rows: usize, start: usize| {
        let got = got
            .to_device(&cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        for (h, head) in got.iter().enumerate() {
            for (r, row) in head.iter().enumerate() {
                for (c, &val) in row.iter().enumerate() {
                    let exp = if r >= start && r < start + rows {
                        let idx = (h * rows + (r - start)) * dim + c;
                        half::f16::from_f32(src[idx]).to_f32()
                    } else {
                        0.0
                    };
                    assert!(
                        (val - exp).abs() <= 1e-6,
                        "h={h} r={r} c={c}: got {val} expected {exp}"
                    );
                }
            }
        }
    };
    for &rows in &[1usize, 3usize] {
        let (k_vals, v_vals) = make_rows(rows, 2.0);
        let k = Tensor::from_vec(k_vals.clone(), (heads, rows, dim), &dev).unwrap();
        let v = Tensor::from_vec(v_vals.clone(), (heads, rows, dim), &dev).unwrap();
        let dst_k = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
        let dst_v = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
        k.kv_cache_append_rows_batch(&v, &dst_k, &dst_v, 2).unwrap();
        check(&dst_k, &k_vals, rows, 2);
        check(&dst_v, &v_vals, rows, 2);
    }
    // Strided cache view: narrowing the row dim keeps the full head stride.
    {
        let rows = 2usize;
        let (k_vals, v_vals) = make_rows(rows, 5.0);
        let k = Tensor::from_vec(k_vals.clone(), (heads, rows, dim), &dev).unwrap();
        let v = Tensor::from_vec(v_vals.clone(), (heads, rows, dim), &dev).unwrap();
        let dst_k = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
        let dst_v = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
        let view_k = dst_k.narrow(1, 0, 4).unwrap();
        let view_v = dst_v.narrow(1, 0, 4).unwrap();
        k.kv_cache_append_rows_batch(&v, &view_k, &view_v, 1)
            .unwrap();
        check(&dst_k, &k_vals, rows, 1);
        check(&dst_v, &v_vals, rows, 1);
    }
    // Fallback path (f16 source + f16 cache): contiguous slice_set.
    {
        let rows = 2usize;
        let (k_vals, v_vals) = make_rows(rows, 7.0);
        let k = Tensor::from_vec(k_vals.clone(), (heads, rows, dim), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let v = Tensor::from_vec(v_vals.clone(), (heads, rows, dim), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let dst_k = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
        let dst_v = Tensor::zeros((heads, max_len, dim), DType::F16, &dev).unwrap();
        k.kv_cache_append_rows_batch(&v, &dst_k, &dst_v, 3).unwrap();
        let got_k = dst_k
            .to_device(&cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        for (h, head) in got_k.iter().enumerate() {
            for r in 0..rows {
                for (c, &val) in head[3 + r].iter().enumerate() {
                    let idx = (h * rows + r) * dim + c;
                    let exp = half::f16::from_f32(k_vals[idx]).to_f32();
                    assert!((val - exp).abs() <= 1e-6);
                }
            }
        }
    }
}

/// Generic fallback for the fused residual/norm kernels: non-f32 Vulkan
/// tensors use the composed add + RMSNorm path and still return the right
/// dtype and values.
#[test]
fn test_vulkan_fused_rms_norm_fallback_f16() {
    use candle_core::{DType, Device, Tensor};
    (*INIT);
    let Some(dev) = device() else { return };
    let (rows, cols) = (3usize, 16usize);
    let x_vals: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 7) % 23) as f32 / 10.0 - 1.0)
        .collect();
    let h_vals: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 11) % 19) as f32 / 9.0 - 1.0)
        .collect();
    let a_vals: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 5) as f32 / 5.0).collect();
    let x_cpu = Tensor::new(x_vals.as_slice(), &Device::Cpu)
        .unwrap()
        .reshape((rows, cols))
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let h_cpu = Tensor::new(h_vals.as_slice(), &Device::Cpu)
        .unwrap()
        .reshape((rows, cols))
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let a_cpu = Tensor::new(a_vals.as_slice(), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let x_vk = x_cpu.to_device(&dev).unwrap();
    let h_vk = h_cpu.to_device(&dev).unwrap();
    let a_vk = a_cpu.to_device(&dev).unwrap();
    let eps = 1e-5f32;
    let (res_vk, norm_vk) = x_vk.fused_add_rms_norm(&h_vk, &a_vk, eps).unwrap();
    assert_eq!(res_vk.dtype(), DType::F16);
    assert_eq!(norm_vk.dtype(), DType::F16);
    let post_vk = x_vk.fused_post_norm_add(&h_vk, &a_vk, eps).unwrap();
    assert_eq!(post_vk.dtype(), DType::F16);
    let xf = x_cpu
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let hf = h_cpu
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let af = a_cpu
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let res_got = res_vk
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let norm_got = norm_vk
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let post_got = post_vk
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    for r in 0..rows {
        let sum2_h: f32 = hf[r].iter().map(|v| v * v).sum();
        let m_h = (sum2_h / cols as f32 + eps).sqrt();
        let mut res_row = vec![0.0f32; cols];
        for c in 0..cols {
            res_row[c] = half::f16::from_f32(xf[r][c] + hf[r][c]).to_f32();
        }
        let sum2: f32 = res_row.iter().map(|v| v * v).sum();
        let m = (sum2 / cols as f32 + eps).sqrt();
        for c in 0..cols {
            assert!(
                (res_got[r][c] - res_row[c]).abs() <= 2e-3 * (1.0 + res_row[c].abs()),
                "fused_add_rms_norm f16 fallback r={r} c={c}: got {} expected {}",
                res_got[r][c],
                res_row[c]
            );
            let exp_norm = res_row[c] / m * af[c];
            assert!(
                (norm_got[r][c] - exp_norm).abs() <= 1e-2 * (1.0 + exp_norm.abs()),
                "fused_add_rms_norm f16 fallback norm r={r} c={c}: got {} expected {exp_norm}",
                norm_got[r][c]
            );
            let exp_post = xf[r][c] + hf[r][c] / m_h * af[c];
            assert!(
                (post_got[r][c] - exp_post).abs() <= 1e-2 * (1.0 + exp_post.abs()),
                "fused_post_norm_add f16 fallback r={r} c={c}: got {} expected {exp_post}",
                post_got[r][c]
            );
        }
    }
}
