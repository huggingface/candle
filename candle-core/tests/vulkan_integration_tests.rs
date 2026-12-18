//! Integration tests for the Vulkan runtime and V1 kernels.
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
