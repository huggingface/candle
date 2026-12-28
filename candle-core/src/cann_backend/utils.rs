use float8::F8E4M3 as f8e4m3;
use half::{bf16, f16};
use velta_cann::{DType as CannDType, Scalar as CannScalar};

use super::cann_msg;
use crate::scalar::Scalar;
use crate::{CpuStorage, DType, Error, Result};

pub(super) fn elem_byte_size(dtype: DType, op: &'static str) -> Result<usize> {
    match dtype {
        DType::U8 | DType::F8E4M3 => Ok(1),
        DType::I16 | DType::BF16 | DType::F16 => Ok(2),
        DType::U32 | DType::I32 | DType::F32 => Ok(4),
        DType::I64 | DType::F64 => Ok(8),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
            Err(Error::UnsupportedDTypeForOp(dtype, op))
        }
    }
}

pub(super) fn checked_byte_len(count: usize, dtype: DType) -> Result<usize> {
    let bytes_per = match dtype {
        DType::U8 | DType::F8E4M3 | DType::F8E8M0 | DType::F6E2M3 | DType::F6E3M2 => 1,
        DType::I16 | DType::BF16 | DType::F16 => 2,
        DType::U32 | DType::I32 | DType::F32 => 4,
        DType::I64 | DType::F64 => 8,
        DType::F4 => count.div_ceil(2),
    };
    if dtype == DType::F4 {
        return Ok(bytes_per);
    }
    count
        .checked_mul(bytes_per)
        .ok_or_else(|| cann_msg(format!("byte length overflow for {count} x {dtype:?}")))
}

pub(super) fn to_cann_dtype(dtype: DType, op: &'static str) -> Result<CannDType> {
    match dtype {
        DType::U8 => Ok(CannDType::U8),
        DType::U32 => Ok(CannDType::U32),
        DType::I16 => Ok(CannDType::I16),
        DType::I32 => Ok(CannDType::I32),
        DType::I64 => Ok(CannDType::I64),
        DType::BF16 => Ok(CannDType::BF16),
        DType::F16 => Ok(CannDType::F16),
        DType::F32 => Ok(CannDType::F32),
        DType::F64 => Ok(CannDType::F64),
        DType::F8E4M3 => Ok(CannDType::F8E4M3FN),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
            Err(Error::UnsupportedDTypeForOp(dtype, op))
        }
    }
}

pub(super) fn candle_scalar_to_cann(val: Scalar) -> Result<CannScalar> {
    Ok(match val {
        Scalar::U8(v) => CannScalar::U8(v),
        Scalar::U32(v) => CannScalar::U32(v),
        Scalar::I16(v) => CannScalar::I16(v),
        Scalar::I32(v) => CannScalar::I32(v),
        Scalar::I64(v) => CannScalar::I64(v),
        Scalar::BF16(v) => CannScalar::BF16Bits(v.to_bits()),
        Scalar::F16(v) => CannScalar::F16Bits(v.to_bits()),
        Scalar::F32(v) => CannScalar::F32(v),
        Scalar::F64(v) => CannScalar::F64(v),
        Scalar::F8E4M3(_) => return Err(Error::UnsupportedDTypeForOp(DType::F8E4M3, "scalar")),
    })
}

pub(super) fn float_scalar_for_dtype(dtype: DType, val: f64) -> CannScalar {
    match dtype {
        DType::F64 => CannScalar::F64(val),
        DType::F16 => CannScalar::F16Bits(f16::from_f64(val).to_bits()),
        DType::BF16 => CannScalar::BF16Bits(bf16::from_f64(val).to_bits()),
        DType::I64 => CannScalar::I64(val as i64),
        DType::I32 => CannScalar::I32(val as i32),
        DType::I16 => CannScalar::I16(val as i16),
        DType::U32 => CannScalar::U32(val as u32),
        DType::U8 => CannScalar::U8(val as u8),
        _ => CannScalar::F32(val as f32),
    }
}

pub(super) fn dims_to_i64(dims: &[usize]) -> Vec<i64> {
    if dims.is_empty() {
        vec![1]
    } else {
        dims.iter().map(|&d| d as i64).collect()
    }
}

pub(super) fn required_storage_elems(shape: &[i64], strides: &[i64]) -> usize {
    let mut max_idx = 0usize;
    for (&d, &s) in shape.iter().zip(strides.iter()) {
        if d > 0 && s > 0 {
            max_idx = max_idx.saturating_add(((d - 1) as usize).saturating_mul(s as usize));
        }
    }
    max_idx.saturating_add(1)
}

pub(super) fn cpu_storage_to_bytes(src: &CpuStorage) -> Result<(Vec<u8>, usize, DType)> {
    Ok(match src {
        CpuStorage::U8(v) => (v.clone(), v.len(), DType::U8),
        CpuStorage::U32(v) => {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::U32)
        }
        CpuStorage::I16(v) => {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::I16)
        }
        CpuStorage::I32(v) => {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::I32)
        }
        CpuStorage::I64(v) => {
            let mut b = Vec::with_capacity(v.len() * 8);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::I64)
        }
        CpuStorage::BF16(v) => {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::BF16)
        }
        CpuStorage::F16(v) => {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::F16)
        }
        CpuStorage::F32(v) => {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::F32)
        }
        CpuStorage::F64(v) => {
            let mut b = Vec::with_capacity(v.len() * 8);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (b, v.len(), DType::F64)
        }
        CpuStorage::F8E4M3(v) => (v.iter().map(|x| x.to_bits()).collect(), v.len(), DType::F8E4M3),
        CpuStorage::F6E2M3(v) => (v.clone(), v.len(), DType::F6E2M3),
        CpuStorage::F6E3M2(v) => (v.clone(), v.len(), DType::F6E3M2),
        CpuStorage::F4(v) => (v.clone(), v.len(), DType::F4),
        CpuStorage::F8E8M0(v) => (v.clone(), v.len(), DType::F8E8M0),
    })
}

pub(super) fn bytes_to_cpu_storage(bytes: Vec<u8>, dtype: DType) -> CpuStorage {
    match dtype {
        DType::U8 => CpuStorage::U8(bytes),
        DType::U32 => CpuStorage::U32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect(),
        ),
        DType::I16 => CpuStorage::I16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect(),
        ),
        DType::I32 => CpuStorage::I32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect(),
        ),
        DType::I64 => CpuStorage::I64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect(),
        ),
        DType::BF16 => CpuStorage::BF16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c))
                .collect(),
        ),
        DType::F16 => CpuStorage::F16(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect(),
        ),
        DType::F32 => CpuStorage::F32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
        ),
        DType::F64 => CpuStorage::F64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect(),
        ),
        DType::F8E4M3 => CpuStorage::F8E4M3(bytes.into_iter().map(f8e4m3::from_bits).collect()),
        DType::F6E2M3 => CpuStorage::F6E2M3(bytes),
        DType::F6E3M2 => CpuStorage::F6E3M2(bytes),
        DType::F4 => CpuStorage::F4(bytes),
        DType::F8E8M0 => CpuStorage::F8E8M0(bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_len_and_overflow_checks() {
        assert_eq!(checked_byte_len(0, DType::F32).unwrap(), 0);
        assert_eq!(checked_byte_len(3, DType::BF16).unwrap(), 6);
        assert_eq!(checked_byte_len(5, DType::F4).unwrap(), 3);
        assert!(checked_byte_len(usize::MAX, DType::F64).is_err());
    }

    #[test]
    fn dims_and_strided_span_calculation() {
        assert_eq!(dims_to_i64(&[]), vec![1]);
        assert_eq!(dims_to_i64(&[2, 3, 4]), vec![2, 3, 4]);
        assert_eq!(required_storage_elems(&[2, 3], &[4, 1]), 7);
        assert_eq!(required_storage_elems(&[2, 3], &[0, 1]), 3);
    }

    #[test]
    fn cpu_storage_byte_roundtrip() {
        let src = CpuStorage::F32(vec![-1.5, 0.0, 2.25]);
        let (bytes, count, dtype) = cpu_storage_to_bytes(&src).unwrap();
        assert_eq!(count, 3);
        assert_eq!(dtype, DType::F32);
        match bytes_to_cpu_storage(bytes, dtype) {
            CpuStorage::F32(vals) => assert_eq!(vals, vec![-1.5, 0.0, 2.25]),
            other => panic!("unexpected storage: {other:?}"),
        }
    }

    #[test]
    fn dtype_mapping_rejects_unsupported_fp_variants() {
        assert_eq!(to_cann_dtype(DType::U32, "test").unwrap(), CannDType::U32);
        assert_eq!(
            to_cann_dtype(DType::F8E4M3, "test").unwrap(),
            CannDType::F8E4M3FN
        );
        assert!(to_cann_dtype(DType::F4, "test").is_err());
        assert!(elem_byte_size(DType::F8E8M0, "test").is_err());
    }

    #[test]
    fn scalar_conversion_preserves_integer_and_float_dtypes() {
        assert!(matches!(
            float_scalar_for_dtype(DType::I64, 1.0),
            CannScalar::I64(1)
        ));
        assert!(matches!(
            candle_scalar_to_cann(Scalar::U32(42)).unwrap(),
            CannScalar::U32(42)
        ));
        assert!(candle_scalar_to_cann(Scalar::F8E4M3(f8e4m3::from_f32(1.0))).is_err());
    }
}
