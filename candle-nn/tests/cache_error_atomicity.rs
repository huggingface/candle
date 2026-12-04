use candle::{DType, Device, Result, Tensor};
use candle_nn::kv_cache::{ConcatKvCache, KvCache, RotatingCache, RotatingKvCache};

fn rows(data: &[f32], width: usize) -> Result<Tensor> {
    Tensor::from_slice(data, (data.len() / width, width), &Device::Cpu)
}

#[test]
fn preallocated_pair_can_retry_after_rejecting_value() -> Result<()> {
    let mut cache = KvCache::new(0, 4);
    let key = rows(&[1., 2.], 2)?;
    let value = rows(&[10., 20., 30.], 3)?;
    cache.append(&key, &value)?;

    let next_key = rows(&[3., 4.], 2)?;
    let next_value = rows(&[40., 50., 60.], 3)?;
    assert!(cache
        .append(&next_key, &next_value.to_dtype(DType::U32)?)
        .is_err());
    assert_eq!(cache.k_cache().current_seq_len(), 1);
    assert_eq!(cache.v_cache().current_seq_len(), 1);

    let (keys, values) = cache.append(&next_key, &next_value)?;
    assert_eq!(keys.to_vec2::<f32>()?, vec![vec![1., 2.], vec![3., 4.]]);
    assert_eq!(
        values.to_vec2::<f32>()?,
        vec![vec![10., 20., 30.], vec![40., 50., 60.]]
    );
    Ok(())
}

#[test]
fn rotating_pair_does_not_overwrite_keys_if_value_is_rejected() -> Result<()> {
    let mut cache = RotatingKvCache::new(0, 2);
    cache.append(
        &rows(&[1., 2., 3., 4.], 2)?,
        &rows(&[10., 20., 30., 40.], 2)?,
    )?;

    assert!(cache
        .append(&rows(&[5., 6.], 2)?, &rows(&[50., 60., 70.], 3)?)
        .is_err());
    assert_eq!(cache.k_cache().current_seq_len(), 2);
    assert_eq!(cache.v_cache().current_seq_len(), 2);
    assert_eq!(cache.k_cache().offset(), 0);
    assert_eq!(cache.v_cache().offset(), 0);
    assert_eq!(
        cache.k()?.unwrap().to_vec2::<f32>()?,
        vec![vec![1., 2.], vec![3., 4.]]
    );
    Ok(())
}

#[test]
fn rotating_cache_keeps_length_if_append_fails() -> Result<()> {
    let mut cache = RotatingCache::new(0, 2);
    cache.append(&rows(&[1., 2.], 2)?)?;

    assert!(cache.append(&rows(&[3., 4., 5.], 3)?).is_err());
    assert_eq!(cache.current_seq_len(), 1);
    assert_eq!(cache.offset(), 1);
    Ok(())
}

#[test]
fn concat_pair_keeps_both_tensors_if_value_is_rejected() -> Result<()> {
    let mut cache = ConcatKvCache::new(0);
    cache.append(&rows(&[1., 2.], 2)?, &rows(&[10., 20.], 2)?)?;

    assert!(cache
        .append(&rows(&[3., 4.], 2)?, &rows(&[30., 40., 50.], 3)?)
        .is_err());
    assert_eq!(cache.k().unwrap().to_vec2::<f32>()?, vec![vec![1., 2.]]);
    assert_eq!(cache.v().unwrap().to_vec2::<f32>()?, vec![vec![10., 20.]]);
    Ok(())
}
