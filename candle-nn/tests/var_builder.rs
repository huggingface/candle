use candle::{DType, Device, Result, Tensor};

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
        let _ = std::fs::remove_file(&self.0);
    }
}

fn assert_close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    let a = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let b = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(max_diff < 1e-6, "max difference {max_diff}");
    Ok(())
}

#[test]
fn var_builder_mmaped_safetensors_load_dtype() -> Result<()> {
    let tmp = TmpFile::create("vb-load-dtype");
    let t = Tensor::from_vec(
        vec![-2.5f32, -1., -0.25, 0., 0.5, 1., 2.75, 10.],
        (2, 4),
        &Device::Cpu,
    )?
    .to_dtype(DType::BF16)?;
    t.save_safetensors("t", &tmp)?;

    let st = unsafe { candle::safetensors::MmapedSafetensors::new(&tmp)? };
    let vb = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(&[&tmp], DType::F16, &Device::Cpu)?
    };

    let expected = st.load_dtype("t", DType::F16, &Device::Cpu)?;
    assert_close(&vb.get((2, 4), "t")?, &expected)?;
    assert_close(&vb.get_unchecked("t")?, &expected)?;

    let expected = st.load_dtype("t", DType::F32, &Device::Cpu)?;
    assert_close(&vb.get_unchecked_dtype("t", DType::F32)?, &expected)?;
    Ok(())
}
