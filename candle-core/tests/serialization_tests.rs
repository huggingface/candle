use candle_core::{DType, Result, Tensor};

struct TmpFile(std::path::PathBuf);

impl TmpFile {
    fn create(base: &str) -> TmpFile {
        let filename = std::env::temp_dir().join(format!(
            "candle-{}-{}-{:?}",
            base,
            std::process::id(),
            std::thread::current().id(),
        ));
        TmpFile(filename)
    }
}

impl std::convert::AsRef<std::path::Path> for TmpFile {
    fn as_ref(&self) -> &std::path::Path {
        self.0.as_path()
    }
}

impl Drop for TmpFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap()
    }
}

#[test]
fn npy() -> Result<()> {
    let npy = Tensor::read_npy("tests/test.npy")?;
    assert_eq!(
        npy.to_dtype(DType::U8)?.to_vec1::<u8>()?,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    );
    Ok(())
}

#[test]
fn npz() -> Result<()> {
    let npz = Tensor::read_npz("tests/test.npz")?;
    assert_eq!(npz.len(), 2);
    assert_eq!(npz[0].0, "x");
    assert_eq!(npz[1].0, "x_plus_one");
    assert_eq!(
        npz[1].1.to_dtype(DType::U8)?.to_vec1::<u8>()?,
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
    Ok(())
}

#[test]
fn safetensors() -> Result<()> {
    use candle_core::safetensors::Load;

    let tmp_file = TmpFile::create("st");
    let t = Tensor::arange(0f32, 24f32, &candle_core::Device::Cpu)?;
    t.save_safetensors("t", &tmp_file)?;
    // Load from file.
    let st = candle_core::safetensors::load(&tmp_file, &candle_core::Device::Cpu)?;
    let t2 = st.get("t").unwrap();
    let diff = (&t - t2)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    assert_eq!(diff, 0f32);
    // Load from bytes.
    let bytes = std::fs::read(tmp_file)?;
    let st = candle_core::safetensors::SliceSafetensors::new(&bytes)?;
    let t2 = st.get("t").unwrap().load(&candle_core::Device::Cpu);
    let diff = (&t - t2)?.abs()?.sum_all()?.to_vec0::<f32>()?;
    assert_eq!(diff, 0f32);
    Ok(())
}

fn check_load_dtype(source: DType, target: DType) -> Result<()> {
    let tmp = TmpFile::create(&format!("st-load-dtype-{source:?}-{target:?}"));
    let data = vec![-2.5f32, -1., -0.25, 0., 0.5, 1., 2.75, 10.];
    let t = Tensor::from_vec(data, (2, 4), &candle_core::Device::Cpu)?.to_dtype(source)?;
    t.save_safetensors("t", &tmp)?;
    let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(&tmp)? };
    let actual = st.load_dtype("t", target, &candle_core::Device::Cpu)?;
    let expected = st.load("t", &candle_core::Device::Cpu)?.to_dtype(target)?;
    assert_eq!(actual.dtype(), target);
    assert_eq!(actual.shape(), expected.shape());
    let actual = actual
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let expected = expected
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "{source:?} -> {target:?} max difference {max_diff}"
    );
    Ok(())
}

#[test]
fn safetensors_load_dtype() -> Result<()> {
    for source in [DType::BF16, DType::F16, DType::F32] {
        for target in [DType::BF16, DType::F16, DType::F32] {
            check_load_dtype(source, target)?;
        }
    }
    Ok(())
}

fn sub_byte_storage_bytes(tensor: &Tensor, dtype: DType) -> Result<Vec<u8>> {
    use candle_core::backend::BackendStorage;

    let (storage, _layout) = tensor.storage_and_layout();
    let cpu = match &*storage {
        candle_core::Storage::Cpu(cpu) => cpu,
        _ => candle_core::bail!("expected cpu storage"),
    };
    let cpu = cpu.to_cpu_storage()?;
    let bytes = match (dtype, &cpu) {
        (DType::F6E2M3, candle_core::CpuStorage::F6E2M3(data)) => {
            data.iter().map(|v| v.to_bits()).collect()
        }
        (DType::F6E3M2, candle_core::CpuStorage::F6E3M2(data)) => {
            data.iter().map(|v| v.to_bits()).collect()
        }
        (DType::F4, candle_core::CpuStorage::F4(data)) => {
            data.iter().map(|v| v.to_bits()).collect()
        }
        (DType::F8E8M0, candle_core::CpuStorage::F8E8M0(data)) => {
            data.iter().map(|v| v.to_bits()).collect()
        }
        _ => candle_core::bail!("unexpected storage for {dtype:?}"),
    };
    Ok(bytes)
}

#[test]
fn sub_byte_raw_roundtrip() -> Result<()> {
    let cases = [
        (DType::F4, (0u8..16).collect::<Vec<_>>()),
        (DType::F6E2M3, (0u8..64).collect::<Vec<_>>()),
        (DType::F6E3M2, (0u8..64).collect::<Vec<_>>()),
        (DType::F8E8M0, (0u8..=u8::MAX).collect::<Vec<_>>()),
    ];
    for (dtype, bytes) in cases {
        let tensor =
            Tensor::from_raw_buffer(&bytes, dtype, &[bytes.len()], &candle_core::Device::Cpu)?;
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(tensor.dims(), &[bytes.len()]);
        assert_eq!(sub_byte_storage_bytes(&tensor, dtype)?, bytes);
    }
    Ok(())
}

#[test]
fn sub_byte_safetensors_roundtrip() -> Result<()> {
    use candle_core::safetensors::Load;
    use safetensors::tensor::{SafeTensors, TensorView};

    let cases = [
        (DType::F4, (0u8..16).collect::<Vec<_>>(), 32),
        (DType::F6E2M3, (0u8..48).collect::<Vec<_>>(), 64),
        (DType::F6E3M2, (0u8..48).collect::<Vec<_>>(), 64),
        (DType::F8E8M0, (0u8..=u8::MAX).collect::<Vec<_>>(), 256),
    ];
    for (dtype, bytes, elem_count) in cases {
        let st_dtype = match dtype {
            DType::F6E2M3 => safetensors::tensor::Dtype::F6_E2M3,
            DType::F6E3M2 => safetensors::tensor::Dtype::F6_E3M2,
            DType::F4 => safetensors::tensor::Dtype::F4,
            DType::F8E8M0 => safetensors::tensor::Dtype::F8_E8M0,
            _ => unreachable!(),
        };
        let view = TensorView::new(st_dtype, vec![elem_count], &bytes)?;
        let buffer = safetensors::tensor::serialize([("t", view)], None)?;
        let st = SafeTensors::deserialize(&buffer)?;
        let tensor = st.tensor("t")?.load(&candle_core::Device::Cpu)?;
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(sub_byte_storage_bytes(&tensor, dtype)?, bytes);
    }
    Ok(())
}
