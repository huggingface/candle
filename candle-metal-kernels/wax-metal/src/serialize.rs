//! Byte encoding for [`LoweredKernel`].

use crate::launch::{Launch, LoweredKernel, SecondaryDispatch};

// TODO: Switch to serialization library.

/// Format version stamped during encoding, checked during decoding. Bump when layout changes.
const FORMAT: u32 = 0x7761_7804;

fn put_format(v: &mut Vec<u8>) {
    put_u32(v, FORMAT);
}

fn take_format(raw: &[u8]) -> Option<&[u8]> {
    let (tag, rest) = get_u32(raw)?;
    (tag == FORMAT).then_some(rest)
}

impl LoweredKernel {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.metallib.len() + 256);
        put_format(&mut v);
        put_bytes(&mut v, self.entry.as_bytes());
        put_launch(&mut v, &self.launch);
        put_u64(&mut v, self.scratch_bytes as u64);
        put_scalars(&mut v, &self.scalar_args);
        put_u32(&mut v, self.constants.len() as u32);
        for &(i, val) in &self.constants {
            put_u32(&mut v, i);
            put_u32(&mut v, val as u32);
        }
        match &self.second {
            None => v.push(0),
            Some(s) => {
                v.push(1);
                put_bytes(&mut v, s.entry.as_bytes());
                put_launch(&mut v, &s.launch);
                put_scalars(&mut v, &s.scalar_args);
            }
        }
        put_bytes(&mut v, &self.metallib);
        v
    }

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        let raw = take_format(raw)?;
        let (entry, rest) = get_string(raw)?;
        let (launch, rest) = get_launch(rest)?;
        let (scratch_bytes, rest) = get_u64(rest)?;
        let (scalar_args, rest) = get_scalars(rest)?;
        let (n_const, mut rest) = get_u32(rest)?;
        let mut constants = Vec::with_capacity(n_const as usize);
        for _ in 0..n_const {
            let (i, r) = get_u32(rest)?;
            let (val, r) = get_u32(r)?;
            constants.push((i, val as i32));
            rest = r;
        }
        let (&tag, rest) = rest.split_first()?;
        let (second, rest) = match tag {
            0 => (None, rest),
            1 => {
                let (entry, rest) = get_string(rest)?;
                let (launch, rest) = get_launch(rest)?;
                let (scalar_args, rest) = get_scalars(rest)?;
                (
                    Some(SecondaryDispatch {
                        entry,
                        launch,
                        scalar_args,
                    }),
                    rest,
                )
            }
            _ => return None,
        };
        Some(LoweredKernel {
            metallib: get_bytes(rest)?.0.to_vec(),
            entry,
            launch,
            scratch_bytes: scratch_bytes as usize,
            scalar_args,
            constants,
            second,
        })
    }
}

impl crate::gemm::GemmArtifact {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.metallib.len() + 128);
        put_format(&mut v);
        put_bytes(&mut v, self.entry.as_bytes());
        put_u32(&mut v, self.threads.unwrap_or(0) as u32);
        put_u32(&mut v, self.tile.0 as u32);
        put_u32(&mut v, self.tile.1 as u32);
        put_u32(&mut v, self.gemv_per_block.unwrap_or(0) as u32);
        for list in [&self.scalars, &self.constants] {
            put_u32(&mut v, list.len() as u32);
            for p in list {
                put_u32(&mut v, p.param as u32);
                put_u32(&mut v, p.dim as u32);
                v.push(match p.role {
                    crate::lower::ScalarRole::Extent => 0,
                    crate::lower::ScalarRole::Stride => 1,
                    crate::lower::ScalarRole::ViewExtent => 2,
                });
                put_bytes(&mut v, p.symbol.as_deref().unwrap_or("").as_bytes());
            }
        }
        put_bytes(&mut v, &self.metallib);
        v
    }

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        let raw = take_format(raw)?;
        let (entry, rest) = get_string(raw)?;
        let (threads, rest) = get_u32(rest)?;
        let (bm, rest) = get_u32(rest)?;
        let (bn, rest) = get_u32(rest)?;
        let (per, mut rest) = get_u32(rest)?;
        let mut lists: Vec<Vec<crate::lower::PromotedScalar>> = Vec::with_capacity(2);
        for _ in 0..2 {
            let (n, r) = get_u32(rest)?;
            rest = r;
            let mut out = Vec::with_capacity(n as usize);
            for _ in 0..n {
                let (param, r) = get_u32(rest)?;
                let (dim, r) = get_u32(r)?;
                let (&role, r) = r.split_first()?;
                let (sym, r) = get_string(r)?;
                rest = r;
                out.push(crate::lower::PromotedScalar {
                    param: if param == u32::MAX {
                        usize::MAX
                    } else {
                        param as usize
                    },
                    dim: if dim == u32::MAX {
                        usize::MAX
                    } else {
                        dim as usize
                    },
                    // Unknown tag is an unknown kernel. Refused.
                    role: match role {
                        0 => crate::lower::ScalarRole::Extent,
                        1 => crate::lower::ScalarRole::Stride,
                        2 => crate::lower::ScalarRole::ViewExtent,
                        _ => return None,
                    },
                    symbol: (!sym.is_empty()).then_some(sym),
                });
            }
            lists.push(out);
        }
        let constants = lists.pop()?;
        let scalars = lists.pop()?;
        Some(crate::gemm::GemmArtifact {
            metallib: get_bytes(rest)?.0.to_vec(),
            entry,
            threads: (threads > 0).then_some(threads as usize),
            tile: (bm as usize, bn as usize),
            scalars,
            constants,
            gemv_per_block: (per > 0).then_some(per as usize),
        })
    }
}

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_bytes(v: &mut Vec<u8>, b: &[u8]) {
    put_u64(v, b.len() as u64);
    v.extend_from_slice(b);
}
/// Widened to `u64` for compatibility.
fn put_launch(v: &mut Vec<u8>, l: &Launch) {
    for x in [
        l.grid.0,
        l.grid.1,
        l.grid.2,
        l.threadgroup.0,
        l.threadgroup.1,
        l.threadgroup.2,
    ] {
        put_u64(v, x as u64);
    }
}
fn put_scalars(v: &mut Vec<u8>, s: &[i32]) {
    put_u32(v, s.len() as u32);
    for &x in s {
        put_u32(v, x as u32);
    }
}

fn get_bytes(raw: &[u8]) -> Option<(&[u8], &[u8])> {
    let (len, rest) = raw.split_first_chunk::<8>()?;
    rest.split_at_checked(u64::from_le_bytes(*len) as usize)
}

fn get_u32(raw: &[u8]) -> Option<(u32, &[u8])> {
    let (b, rest) = raw.split_first_chunk::<4>()?;
    Some((u32::from_le_bytes(*b), rest))
}

fn get_u64(raw: &[u8]) -> Option<(u64, &[u8])> {
    let (b, rest) = raw.split_first_chunk::<8>()?;
    Some((u64::from_le_bytes(*b), rest))
}

fn get_string(raw: &[u8]) -> Option<(String, &[u8])> {
    let (b, rest) = get_bytes(raw)?;
    Some((String::from_utf8(b.to_vec()).ok()?, rest))
}

fn get_launch(raw: &[u8]) -> Option<(Launch, &[u8])> {
    let mut v = [0usize; 6];
    let mut rest = raw;
    for slot in &mut v {
        let (x, r) = get_u64(rest)?;
        *slot = x as usize;
        rest = r;
    }
    Some((Launch::new((v[0], v[1], v[2]), (v[3], v[4], v[5])), rest))
}

fn get_scalars(raw: &[u8]) -> Option<(Vec<i32>, &[u8])> {
    let (n, mut rest) = get_u32(raw)?;
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let (v, r) = get_u32(rest)?;
        out.push(v as i32);
        rest = r;
    }
    Some((out, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(tag: u8) -> LoweredKernel {
        LoweredKernel {
            metallib: vec![tag; 64],
            entry: "gemm".into(),
            launch: Launch::new((7, 1, 1), (256, 1, 1)),
            scratch_bytes: 1024,
            scalar_args: vec![3, -4],
            constants: vec![(0, 2048), (7, -1)],
            second: Some(SecondaryDispatch {
                entry: "reduce".into(),
                launch: Launch::new((2, 3, 4), (32, 1, 1)),
                scalar_args: vec![9],
            }),
        }
    }

    #[test]
    fn kernel_round_trips_correctly() {
        let k = kernel(0xAB);
        let got = LoweredKernel::from_bytes(&k.to_bytes()).expect("decodes");
        assert_eq!(got.metallib, k.metallib);
        assert_eq!(got.entry, k.entry);
        assert_eq!(got.launch, k.launch);
        assert_eq!(got.scratch_bytes, k.scratch_bytes);
        assert_eq!(got.scalar_args, k.scalar_args);
        assert_eq!(got.constants, k.constants);
        let (a, b) = (got.second.unwrap(), k.second.unwrap());
        assert_eq!(
            (a.entry, a.launch, a.scalar_args),
            (b.entry, b.launch, b.scalar_args)
        );
    }

    #[test]
    fn kernel_with_empty_fields_round_trips_correctly() {
        let mut k = kernel(3);
        k.second = None;
        k.scalar_args.clear();
        let got = LoweredKernel::from_bytes(&k.to_bytes()).expect("decodes");
        assert!(got.second.is_none());
        assert!(got.scalar_args.is_empty());
    }

    #[test]
    fn truncation_is_none_not_panic() {
        let blob = kernel(2).to_bytes();
        for n in 0..blob.len() {
            assert!(
                LoweredKernel::from_bytes(&blob[..n]).is_none(),
                "truncated to {n} decoded"
            );
        }
    }

    #[test]
    fn corrupt_length_prefix_is_none_not_large_allocation() {
        let mut blob = kernel(4).to_bytes();
        blob[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(LoweredKernel::from_bytes(&blob).is_none());
    }
}

#[cfg(test)]
mod artifact_tests {
    use crate::gemm::GemmArtifact;
    use crate::lower::{PromotedScalar, ScalarRole};

    #[test]
    fn every_scalar_role_survives_the_round_trip() {
        let scalars: Vec<PromotedScalar> = [
            ScalarRole::Extent,
            ScalarRole::Stride,
            ScalarRole::ViewExtent,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, role)| PromotedScalar {
            param: i,
            dim: i + 1,
            role,
            symbol: (role == ScalarRole::ViewExtent).then(|| "n".to_string()),
        })
        .collect();
        let art = GemmArtifact {
            metallib: vec![9u8; 32],
            entry: "gemv".into(),
            threads: Some(256),
            tile: (1, 32),
            scalars: scalars.clone(),
            constants: vec![PromotedScalar {
                param: usize::MAX,
                dim: usize::MAX,
                role: ScalarRole::ViewExtent,
                symbol: Some("n".to_string()),
            }],
            gemv_per_block: Some(8),
        };
        let back = GemmArtifact::from_bytes(&art.to_bytes()).expect("decodes");
        assert_eq!(back.scalars, scalars);
        assert_eq!(back.constants[0].role, ScalarRole::ViewExtent);
        assert_eq!(back.constants[0].symbol.as_deref(), Some("n"));
        assert_eq!(back.constants[0].param, usize::MAX);
        assert_eq!(back.gemv_per_block, Some(8));
    }
}

#[cfg(test)]
mod format_tests {
    use super::FORMAT;
    use crate::gemm::GemmArtifact;
    use crate::lower::{PromotedScalar, ScalarRole};

    fn artifact() -> GemmArtifact {
        GemmArtifact {
            metallib: vec![7u8; 48],
            entry: "gemv".into(),
            threads: Some(512),
            tile: (1, 32),
            scalars: vec![PromotedScalar {
                param: 0,
                dim: 1,
                role: ScalarRole::ViewExtent,
                symbol: Some("n".to_string()),
            }],
            constants: Vec::new(),
            gemv_per_block: Some(32),
        }
    }

    #[test]
    fn entry_from_another_layout_is_refused() {
        let good = artifact().to_bytes();
        assert!(GemmArtifact::from_bytes(&good).is_some());
        let mut older = good.clone();
        older.drain(4 + 4 + 4 + 4 + 4..4 + 4 + 4 + 4 + 4 + 4);
        assert!(GemmArtifact::from_bytes(&older).is_none() || older[..4] != good[..4]);
        let mut wrong_stamp = good.clone();
        wrong_stamp[..4].copy_from_slice(&(FORMAT ^ 1).to_le_bytes());
        assert!(GemmArtifact::from_bytes(&wrong_stamp).is_none());
    }

    #[test]
    fn lowered_kernel_carries_the_stamp() {
        let k = crate::launch::LoweredKernel {
            metallib: vec![3u8; 16],
            entry: "gemm".into(),
            launch: crate::Launch::new((2, 1, 1), (32, 1, 1)),
            scratch_bytes: 0,
            scalar_args: vec![5],
            constants: vec![(0, 7)],
            second: None,
        };
        let mut b = k.to_bytes();
        assert!(crate::launch::LoweredKernel::from_bytes(&b).is_some());
        b[0] ^= 0xff;
        assert!(crate::launch::LoweredKernel::from_bytes(&b).is_none());
    }
}
