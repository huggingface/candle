//! x86 repacked quantized kernels: weights tiled [n/16][k-blocks][16 rows] so one
//! vpdpbusd (AVX512-VNNI) produces 16 output columns for 4 k-values per instruction.
//! Activations are BlockQ8K rows; q2k/q4k/q6k quants are unsigned so vpdpbusd applies
//! directly with the min/offset terms corrected through the q8k bsums, while q3k (+4)
//! and q8_0 (+128) weights are stored with an unsigned offset and the same correction.

use super::k_quants::{BlockQ2K, BlockQ3K, BlockQ4K, BlockQ6K, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::{GgmlType, QuantizedType};
use half::f16;

pub(crate) const TILE_N: usize = 16;

// One k-superblock (256 values) for 16 output rows.
#[repr(C)]
pub(crate) struct TileQ2K {
    pub(crate) d: [f32; TILE_N],
    pub(crate) dmin: [f32; TILE_N],
    // per-subblock-pair (8) per-row (16) [sa, sb]: low nibble = scale (0..15), high nibble = min (0..15)
    pub(crate) scales: [[[u8; 2]; TILE_N]; 8],
    // 2-bit packed: [subblock (16)][row (16)][4 bytes];
    // byte j = q[16*sub+j] | q[16*sub+j+4] << 2 | q[16*sub+j+8] << 4 | q[16*sub+j+12] << 6
    pub(crate) qs: [u8; QK_K / 16 * TILE_N * 4],
}

#[repr(C)]
pub(crate) struct TileQ3K {
    pub(crate) d: [f32; TILE_N],
    // per-subblock-pair (8) per-row (16) signed 6-bit scales (-32..=31) for [sa, sb]
    pub(crate) scales: [[[i8; 2]; TILE_N]; 8],
    // nibble-packed +4 offset 3-bit values (0..=7; real value is v - 4):
    // [k8-group (32)][row (16)][4 bytes]; byte j = q[8g+j] | q[8g+j+4] << 4
    pub(crate) qs: [u8; QK_K / 8 * TILE_N * 4],
}

#[repr(C)]
pub(crate) struct TileQ4K {
    // per-subblock (8) per-row (16) effective scales/mins, pre-unpacked from the 6-bit fields
    pub(crate) scales: [[f32; TILE_N]; 8],
    pub(crate) mins: [[f32; TILE_N]; 8],
    // nibble-packed: [k8-group (32)][row (16)][4 bytes]; byte j = q[8g+j] | q[8g+j+4] << 4
    pub(crate) qs: [u8; QK_K / 8 * TILE_N * 4],
}

#[repr(C)]
pub(crate) struct TileQ6K {
    pub(crate) scales: [[f32; TILE_N]; 16],
    // raw 6-bit values as u8 (0..63; real value is v - 32): [k4-group (64)][row (16)][4 bytes]
    pub(crate) qs: [u8; QK_K / 4 * TILE_N * 4],
}

// One 32-value block group for 16 rows of q8_0 weights, stored offset by +128.
#[repr(C)]
pub(crate) struct TileQ8_0 {
    pub(crate) d: [f16; TILE_N],
    pub(crate) qs: [u8; QK8_0 * TILE_N],
}

pub(crate) enum PackedX86 {
    Q2K(Vec<TileQ2K>),
    Q3K(Vec<TileQ3K>),
    Q4K(Vec<TileQ4K>),
    Q6K(Vec<TileQ6K>),
    Q8_0(Vec<TileQ8_0>),
}

pub(crate) fn select(dtype: super::GgmlDType, m: usize, n: usize, k: usize) -> bool {
    use super::GgmlDType as D;
    let Some(lv) = level() else {
        return false;
    };
    if k == 0 || !n.is_multiple_of(TILE_N) || !k.is_multiple_of(QK_K) {
        return false;
    }
    match dtype {
        D::Q2K | D::Q4K => true,
        // Keep Q3K/Q6K GEMV on compact weights; expanded tiles cost bandwidth
        // without reuse across multiple activation rows.
        D::Q3K | D::Q6K => m > 1,
        // pure avx2 maddubs overflows on the +128 u8 range; q8_0 needs real dpbusd
        D::Q8_0 => lv != X86Level::Avx2,
        _ => false,
    }
}

fn q2k_blocks(storage: &dyn QuantizedType) -> &[BlockQ2K] {
    let data = storage.storage_size_in_bytes();
    let ptr = storage.as_ptr() as *const BlockQ2K;
    unsafe { std::slice::from_raw_parts(ptr, data / std::mem::size_of::<BlockQ2K>()) }
}
fn q3k_blocks(storage: &dyn QuantizedType) -> &[BlockQ3K] {
    let data = storage.storage_size_in_bytes();
    let ptr = storage.as_ptr() as *const BlockQ3K;
    unsafe { std::slice::from_raw_parts(ptr, data / std::mem::size_of::<BlockQ3K>()) }
}
fn q4k_blocks(storage: &dyn QuantizedType) -> &[BlockQ4K] {
    let data = storage.storage_size_in_bytes();
    let ptr = storage.as_ptr() as *const BlockQ4K;
    unsafe { std::slice::from_raw_parts(ptr, data / std::mem::size_of::<BlockQ4K>()) }
}
fn q6k_blocks(storage: &dyn QuantizedType) -> &[BlockQ6K] {
    let data = storage.storage_size_in_bytes();
    let ptr = storage.as_ptr() as *const BlockQ6K;
    unsafe { std::slice::from_raw_parts(ptr, data / std::mem::size_of::<BlockQ6K>()) }
}
fn q8_0_blocks(storage: &dyn QuantizedType) -> &[BlockQ8_0] {
    let data = storage.storage_size_in_bytes();
    let ptr = storage.as_ptr() as *const BlockQ8_0;
    unsafe { std::slice::from_raw_parts(ptr, data / std::mem::size_of::<BlockQ8_0>()) }
}

// ggml's 6-bit scale/min unpack for q4k/q5k superblocks.
fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

pub(crate) fn pack_q2k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = q2k_blocks(storage);
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ2K> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ2K {
                d: [0.0; TILE_N],
                dmin: [0.0; TILE_N],
                scales: [[[0; 2]; TILE_N]; 8],
                qs: [0; QK_K / 16 * TILE_N * 4],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                tile.d[r] = blk.d.to_f32();
                tile.dmin[r] = blk.dmin.to_f32();
                for sub2 in 0..8 {
                    tile.scales[sub2][r] = [blk.scales[sub2 * 2], blk.scales[sub2 * 2 + 1]];
                }
                let mut vals = [0u8; QK_K];
                for c in 0..2 {
                    for s in 0..4 {
                        let shift = s * 2;
                        for l in 0..32 {
                            vals[c * 128 + s * 32 + l] = (blk.qs[c * 32 + l] >> shift) & 3;
                        }
                    }
                }
                for sub in 0..16 {
                    let base = sub * 16;
                    for j in 0..4 {
                        tile.qs[(sub * TILE_N + r) * 4 + j] = vals[base + j]
                            | (vals[base + j + 4] << 2)
                            | (vals[base + j + 8] << 4)
                            | (vals[base + j + 12] << 6);
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q2K(out)
}

pub(crate) fn pack_q3k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let blocks = q3k_blocks(storage);
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ3K> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ3K {
                d: [0.0; TILE_N],
                scales: [[[0; 2]; TILE_N]; 8],
                qs: [0; QK_K / 8 * TILE_N * 4],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                tile.d[r] = blk.d.to_f32();
                let mut auxs = [
                    u32::from_le_bytes([
                        blk.scales[0],
                        blk.scales[1],
                        blk.scales[2],
                        blk.scales[3],
                    ]),
                    u32::from_le_bytes([
                        blk.scales[4],
                        blk.scales[5],
                        blk.scales[6],
                        blk.scales[7],
                    ]),
                    u32::from_le_bytes([
                        blk.scales[8],
                        blk.scales[9],
                        blk.scales[10],
                        blk.scales[11],
                    ]),
                    0u32,
                ];
                let tmp = auxs[2];
                auxs[2] = ((auxs[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
                auxs[3] = ((auxs[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
                auxs[0] = (auxs[0] & KMASK2) | ((tmp & KMASK1) << 4);
                auxs[1] = (auxs[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
                let mut sc = [0i8; 16];
                for (i, aux) in auxs.iter().enumerate() {
                    let bytes = aux.to_le_bytes();
                    for j in 0..4 {
                        sc[i * 4 + j] = (bytes[j] as i8).wrapping_sub(32);
                    }
                }
                for sub2 in 0..8 {
                    tile.scales[sub2][r] = [sc[sub2 * 2], sc[sub2 * 2 + 1]];
                }
                // q3k: low 2 bits in qs, sign bit in hmask; store offset by +4 (0..=7)
                let mut vals = [0u8; QK_K];
                let mut hbit = 1u8;
                for c in 0..2 {
                    for s in 0..4 {
                        let shift = s * 2;
                        for j in 0..32 {
                            let lo2 = (blk.qs[c * 32 + j] >> shift) & 3;
                            let hi1 = if blk.hmask[j] & hbit != 0 { 4 } else { 0 };
                            vals[c * 128 + s * 32 + j] = lo2 | hi1;
                        }
                        hbit = hbit.wrapping_shl(1);
                    }
                }
                for g in 0..QK_K / 8 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] =
                            vals[g * 8 + j] | (vals[g * 8 + j + 4] << 4);
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q3K(out)
}

pub(crate) fn pack_q4k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = q4k_blocks(storage);
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ4K> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ4K {
                scales: [[0.0; TILE_N]; 8],
                mins: [[0.0; TILE_N]; 8],
                qs: [0; QK_K / 8 * TILE_N * 4],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                let d = blk.d.to_f32();
                let dmin = blk.dmin.to_f32();
                for sub in 0..8 {
                    let (sc, mn) = get_scale_min_k4(sub, &blk.scales);
                    tile.scales[sub][r] = d * sc as f32;
                    tile.mins[sub][r] = dmin * mn as f32;
                }
                // q4k qs: 32-byte chunks c hold values [c*64, c*64+32) in the low nibbles
                // and [c*64+32, c*64+64) in the high nibbles
                let mut vals = [0u8; QK_K];
                for c in 0..4 {
                    for j in 0..32 {
                        let byte = blk.qs[c * 32 + j];
                        vals[c * 64 + j] = byte & 0x0F;
                        vals[c * 64 + 32 + j] = byte >> 4;
                    }
                }
                for g in 0..QK_K / 8 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] =
                            vals[g * 8 + j] | (vals[g * 8 + j + 4] << 4);
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q4K(out)
}

pub(crate) fn pack_q6k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = q6k_blocks(storage);
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ6K> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ6K {
                scales: [[0.0; TILE_N]; 16],
                qs: [0; QK_K / 4 * TILE_N * 4],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                let d = blk.d.to_f32();
                for sub in 0..16 {
                    tile.scales[sub][r] = d * blk.scales[sub] as f32;
                }
                // q6k: ql 128 bytes (low 4 bits), qh 64 bytes (high 2 bits), in 128-value halves
                let mut vals = [0u8; QK_K];
                for h in 0..2 {
                    let ql = &blk.ql[h * 64..];
                    let qh = &blk.qh[h * 32..];
                    for j in 0..32 {
                        vals[h * 128 + j] = (ql[j] & 0x0F) | ((qh[j] & 3) << 4);
                        vals[h * 128 + j + 32] = (ql[j + 32] & 0x0F) | (((qh[j] >> 2) & 3) << 4);
                        vals[h * 128 + j + 64] = (ql[j] >> 4) | (((qh[j] >> 4) & 3) << 4);
                        vals[h * 128 + j + 96] = (ql[j + 32] >> 4) | (((qh[j] >> 6) & 3) << 4);
                    }
                }
                for g in 0..QK_K / 4 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] = vals[g * 4 + j];
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q6K(out)
}

pub(crate) fn pack_q8_0(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = q8_0_blocks(storage);
    let kb = k / QK8_0;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ8_0> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ8_0 {
                d: [f16::ZERO; TILE_N],
                qs: [0; QK8_0 * TILE_N],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                tile.d[r] = blk.d;
                for g in 0..QK8_0 / 4 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] = (blk.qs[g * 4 + j] as i16 + 128) as u8;
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q8_0(out)
}

#[cfg(target_arch = "x86_64")]
mod kernels {
    use super::*;
    use core::arch::x86_64::*;

    // acc[m][16] f32 for up to MT activation rows against one 16-row weight tile
    pub(crate) const MAX_MT: usize = 4;

    #[inline(always)]
    unsafe fn bcast4(act: &[i8], off: usize) -> __m512i {
        _mm512_set1_epi32(std::ptr::read_unaligned(act.as_ptr().add(off) as *const i32))
    }

    // q2k: one superblock tile against `mt` q8k activation blocks. 2-bit weights are
    // unpacked in subblock pairs and scaled via integer madd_epi16 (|isum_sub| <= 6144 < 32768),
    // leaving a single fma pair per superblock.
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q2k_tile(tile: &TileQ2K, acts: &[&BlockQ8K], acc: &mut [[__m512; 1]]) {
        let mask2 = _mm512_set1_epi8(0x03);
        let lo16 = _mm512_set1_epi32(0xFFFF);
        let lo4_256 = _mm256_set1_epi8(0x0F);
        let mut isum_tot = [_mm512_setzero_si512(); MAX_MT];
        let mut min_tot = [_mm512_setzero_si512(); MAX_MT];
        for sub2 in 0..8 {
            let sa = sub2 * 2;
            let sb = sa + 1;
            let wa = _mm512_loadu_si512(tile.qs.as_ptr().add(sa * TILE_N * 4) as *const _);
            let wb = _mm512_loadu_si512(tile.qs.as_ptr().add(sb * TILE_N * 4) as *const _);
            let qa0 = _mm512_and_si512(wa, mask2);
            let qa1 = _mm512_and_si512(_mm512_srli_epi16(wa, 2), mask2);
            let qa2 = _mm512_and_si512(_mm512_srli_epi16(wa, 4), mask2);
            let qa3 = _mm512_and_si512(_mm512_srli_epi16(wa, 6), mask2);
            let qb0 = _mm512_and_si512(wb, mask2);
            let qb1 = _mm512_and_si512(_mm512_srli_epi16(wb, 2), mask2);
            let qb2 = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask2);
            let qb3 = _mm512_and_si512(_mm512_srli_epi16(wb, 6), mask2);
            let mut isum_a = [_mm512_setzero_si512(); MAX_MT];
            let mut isum_b = [_mm512_setzero_si512(); MAX_MT];
            for (m, act) in acts.iter().enumerate() {
                let off_a = sa * 16;
                let off_b = sb * 16;
                isum_a[m] = _mm512_dpbusd_epi32(isum_a[m], qa0, bcast4(&act.qs, off_a));
                isum_b[m] = _mm512_dpbusd_epi32(isum_b[m], qb0, bcast4(&act.qs, off_b));
                isum_a[m] = _mm512_dpbusd_epi32(isum_a[m], qa1, bcast4(&act.qs, off_a + 4));
                isum_b[m] = _mm512_dpbusd_epi32(isum_b[m], qb1, bcast4(&act.qs, off_b + 4));
                isum_a[m] = _mm512_dpbusd_epi32(isum_a[m], qa2, bcast4(&act.qs, off_a + 8));
                isum_b[m] = _mm512_dpbusd_epi32(isum_b[m], qb2, bcast4(&act.qs, off_b + 8));
                isum_a[m] = _mm512_dpbusd_epi32(isum_a[m], qa3, bcast4(&act.qs, off_a + 12));
                isum_b[m] = _mm512_dpbusd_epi32(isum_b[m], qb3, bcast4(&act.qs, off_b + 12));
            }
            let raw_sc = _mm256_loadu_si256(tile.scales[sub2].as_ptr() as *const _);
            let sc_ab = _mm512_cvtepu8_epi16(_mm256_and_si256(raw_sc, lo4_256));
            let mn_ab =
                _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(raw_sc, 4), lo4_256));
            for (m, act) in acts.iter().enumerate() {
                let isum_ab = _mm512_or_si512(
                    _mm512_and_si512(isum_a[m], lo16),
                    _mm512_slli_epi32(isum_b[m], 16),
                );
                isum_tot[m] = _mm512_add_epi32(isum_tot[m], _mm512_madd_epi16(isum_ab, sc_ab));
                let bsum_ab = _mm512_set1_epi32(std::ptr::read_unaligned(
                    act.bsums.as_ptr().add(sa) as *const i32,
                ));
                min_tot[m] = _mm512_add_epi32(min_tot[m], _mm512_madd_epi16(mn_ab, bsum_ab));
            }
        }
        let d = _mm512_loadu_ps(tile.d.as_ptr());
        let dmin = _mm512_loadu_ps(tile.dmin.as_ptr());
        for (m, act) in acts.iter().enumerate() {
            let dall = _mm512_set1_ps(act.d);
            acc[m][0] = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(isum_tot[m]),
                _mm512_mul_ps(d, dall),
                acc[m][0],
            );
            acc[m][0] = _mm512_fnmadd_ps(
                _mm512_cvtepi32_ps(min_tot[m]),
                _mm512_mul_ps(dmin, dall),
                acc[m][0],
            );
        }
    }

    // q3k: weights are stored offset by +4 (0..=7). Subtract 4 * bsum per 16-value subblock
    // (|signed_dot| <= 8192 < 32768), scale pairs via madd_epi16, then apply one fma.
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q3k_tile(tile: &TileQ3K, acts: &[&BlockQ8K], acc: &mut [[__m512; 1]]) {
        let mask = _mm512_set1_epi8(0x0F_u8 as i8);
        let lo16 = _mm512_set1_epi32(0xFFFF);
        let mut isum_tot = [_mm512_setzero_si512(); MAX_MT];
        for sub2 in 0..8 {
            let sa = sub2 * 2;
            let sb = sa + 1;
            let mut isum_a = [_mm512_setzero_si512(); MAX_MT];
            let mut isum_b = [_mm512_setzero_si512(); MAX_MT];
            for g8 in 0..2 {
                let ga = sa * 2 + g8;
                let gb = sb * 2 + g8;
                let wa = _mm512_loadu_si512(tile.qs.as_ptr().add(ga * TILE_N * 4) as *const _);
                let wb = _mm512_loadu_si512(tile.qs.as_ptr().add(gb * TILE_N * 4) as *const _);
                let lo_a = _mm512_and_si512(wa, mask);
                let hi_a = _mm512_and_si512(_mm512_srli_epi16(wa, 4), mask);
                let lo_b = _mm512_and_si512(wb, mask);
                let hi_b = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask);
                for (m, act) in acts.iter().enumerate() {
                    isum_a[m] =
                        _mm512_dpbusd_epi32(isum_a[m], lo_a, bcast4(&act.qs, sa * 16 + g8 * 8));
                    isum_b[m] =
                        _mm512_dpbusd_epi32(isum_b[m], lo_b, bcast4(&act.qs, sb * 16 + g8 * 8));
                    isum_a[m] =
                        _mm512_dpbusd_epi32(isum_a[m], hi_a, bcast4(&act.qs, sa * 16 + g8 * 8 + 4));
                    isum_b[m] =
                        _mm512_dpbusd_epi32(isum_b[m], hi_b, bcast4(&act.qs, sb * 16 + g8 * 8 + 4));
                }
            }
            let sc_ab =
                _mm512_cvtepi8_epi16(_mm256_loadu_si256(tile.scales[sub2].as_ptr() as *const _));
            for (m, act) in acts.iter().enumerate() {
                let da = _mm512_sub_epi32(isum_a[m], _mm512_set1_epi32(4 * act.bsums[sa] as i32));
                let db = _mm512_sub_epi32(isum_b[m], _mm512_set1_epi32(4 * act.bsums[sb] as i32));
                let dab = _mm512_or_si512(_mm512_and_si512(da, lo16), _mm512_slli_epi32(db, 16));
                isum_tot[m] = _mm512_add_epi32(isum_tot[m], _mm512_madd_epi16(dab, sc_ab));
            }
        }
        let d = _mm512_loadu_ps(tile.d.as_ptr());
        for (m, act) in acts.iter().enumerate() {
            acc[m][0] = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(isum_tot[m]),
                _mm512_mul_ps(d, _mm512_set1_ps(act.d)),
                acc[m][0],
            );
        }
    }

    // q4k: one superblock tile against `mt` q8k activation blocks. Subblocks are
    // processed in pairs with independent integer accumulators to break the dpbusd
    // latency chain when mt is small (decode gemv).
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q4k_tile(tile: &TileQ4K, acts: &[&BlockQ8K], acc: &mut [[__m512; 1]]) {
        let mask = _mm512_set1_epi8(0x0F_u8 as i8);
        for sub2 in 0..4 {
            let sa = sub2 * 2;
            let sb = sa + 1;
            let mut isum_a = [_mm512_setzero_si512(); MAX_MT];
            let mut isum_b = [_mm512_setzero_si512(); MAX_MT];
            for g4 in 0..4 {
                let ga = sa * 4 + g4;
                let gb = sb * 4 + g4;
                let wa = _mm512_loadu_si512(tile.qs.as_ptr().add(ga * TILE_N * 4) as *const _);
                let wb = _mm512_loadu_si512(tile.qs.as_ptr().add(gb * TILE_N * 4) as *const _);
                let lo_a = _mm512_and_si512(wa, mask);
                let hi_a = _mm512_and_si512(_mm512_srli_epi16(wa, 4), mask);
                let lo_b = _mm512_and_si512(wb, mask);
                let hi_b = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask);
                for (m, act) in acts.iter().enumerate() {
                    isum_a[m] =
                        _mm512_dpbusd_epi32(isum_a[m], lo_a, bcast4(&act.qs, sa * 32 + g4 * 8));
                    isum_a[m] =
                        _mm512_dpbusd_epi32(isum_a[m], hi_a, bcast4(&act.qs, sa * 32 + g4 * 8 + 4));
                    isum_b[m] =
                        _mm512_dpbusd_epi32(isum_b[m], lo_b, bcast4(&act.qs, sb * 32 + g4 * 8));
                    isum_b[m] =
                        _mm512_dpbusd_epi32(isum_b[m], hi_b, bcast4(&act.qs, sb * 32 + g4 * 8 + 4));
                }
            }
            for (sub, isum) in [(sa, &isum_a), (sb, &isum_b)] {
                let scale = _mm512_loadu_ps(tile.scales[sub].as_ptr());
                let min = _mm512_loadu_ps(tile.mins[sub].as_ptr());
                for (m, act) in acts.iter().enumerate() {
                    let dall = act.d;
                    let f = _mm512_cvtepi32_ps(isum[m]);
                    acc[m][0] =
                        _mm512_fmadd_ps(f, _mm512_mul_ps(scale, _mm512_set1_ps(dall)), acc[m][0]);
                    let bsum = (act.bsums[sub * 2] as i32 + act.bsums[sub * 2 + 1] as i32) as f32;
                    acc[m][0] = _mm512_fnmadd_ps(min, _mm512_set1_ps(dall * bsum), acc[m][0]);
                }
            }
        }
    }

    // q6k: values are v-32; vpdpbusd on raw u6 then subtract 32 * bsum per 16-value subblock.
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q6k_tile(tile: &TileQ6K, acts: &[&BlockQ8K], acc: &mut [[__m512; 1]]) {
        for sub in 0..16 {
            let mut isum = [_mm512_setzero_si512(); MAX_MT];
            // subblock = 16 k-values = 4 k4-groups
            for g4 in 0..4 {
                let g = sub * 4 + g4;
                let w = _mm512_loadu_si512(tile.qs.as_ptr().add(g * TILE_N * 4) as *const _);
                for (m, act) in acts.iter().enumerate() {
                    let a = bcast4(&act.qs, sub * 16 + g4 * 4);
                    isum[m] = _mm512_dpbusd_epi32(isum[m], w, a);
                }
            }
            let scale = _mm512_loadu_ps(tile.scales[sub].as_ptr());
            for (m, act) in acts.iter().enumerate() {
                let dall = act.d;
                let bsum = act.bsums[sub] as f32;
                let f = _mm512_sub_ps(_mm512_cvtepi32_ps(isum[m]), _mm512_set1_ps(32.0 * bsum));
                acc[m][0] =
                    _mm512_fmadd_ps(f, _mm512_mul_ps(scale, _mm512_set1_ps(dall)), acc[m][0]);
            }
        }
    }

    // q8_0 (+128 offset weights), two 32-value block groups per call with independent
    // integer accumulators so the dpbusd latency chain never serializes at small m.
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q8_0_tile2(
        t0: &TileQ8_0,
        t1: &TileQ8_0,
        acts: &[&BlockQ8K],
        sub32: usize,
        acc: &mut [[__m512; 1]],
    ) {
        let mut isum_a = [_mm512_setzero_si512(); MAX_MT];
        let mut isum_b = [_mm512_setzero_si512(); MAX_MT];
        for g4 in 0..8 {
            let wa = _mm512_loadu_si512(t0.qs.as_ptr().add(g4 * TILE_N * 4) as *const _);
            let wb = _mm512_loadu_si512(t1.qs.as_ptr().add(g4 * TILE_N * 4) as *const _);
            for (m, act) in acts.iter().enumerate() {
                isum_a[m] =
                    _mm512_dpbusd_epi32(isum_a[m], wa, bcast4(&act.qs, sub32 * 32 + g4 * 4));
                isum_b[m] =
                    _mm512_dpbusd_epi32(isum_b[m], wb, bcast4(&act.qs, (sub32 + 1) * 32 + g4 * 4));
            }
        }
        for (blk, isum, tile) in [(sub32, &isum_a, t0), (sub32 + 1, &isum_b, t1)] {
            let dw = _mm512_cvtph_ps(_mm256_loadu_si256(tile.d.as_ptr() as *const _));
            for (m, act) in acts.iter().enumerate() {
                let bsum = (act.bsums[blk * 2] as i32 + act.bsums[blk * 2 + 1] as i32) as f32;
                let f = _mm512_sub_ps(_mm512_cvtepi32_ps(isum[m]), _mm512_set1_ps(128.0 * bsum));
                acc[m][0] = _mm512_fmadd_ps(f, _mm512_mul_ps(dw, _mm512_set1_ps(act.d)), acc[m][0]);
            }
        }
    }
}

// Full matmul over the packed tiles: lhs is m rows already quantized to BlockQ8K,
// parallelized over (m-tiles x n-tiles) on the barrier pool by the caller's chunker.
// Per-unit bodies live in #[target_feature] fns so intrinsics inline under portable
// (target-cpu=generic) release builds; closures cannot carry the attribute.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_unit_512(
    packed: &PackedX86,
    lhs_q: &[BlockQ8K],
    kb: usize,
    nt: usize,
    m0: usize,
    mt: usize,
    dst_ptr: *mut f32,
    n: usize,
) {
    use core::arch::x86_64::*;
    let mut act_refs: [&BlockQ8K; kernels::MAX_MT] = [&lhs_q[m0 * kb]; kernels::MAX_MT];
    let mut acc = [[_mm512_setzero_ps(); 1]; kernels::MAX_MT];
    for b in 0..kb {
        for (i, a) in act_refs.iter_mut().enumerate().take(mt) {
            *a = &lhs_q[(m0 + i) * kb + b];
        }
        match packed {
            PackedX86::Q2K(tiles) => {
                kernels::q2k_tile(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q3K(tiles) => {
                kernels::q3k_tile(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q4K(tiles) => {
                kernels::q4k_tile(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q6K(tiles) => {
                kernels::q6k_tile(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q8_0(tiles) => {
                // q8_0 tiles cover 32 k-values each; 8 tiles per q8k superblock
                for s in (0..8).step_by(2) {
                    kernels::q8_0_tile2(
                        &tiles[nt * (kb * 8) + b * 8 + s],
                        &tiles[nt * (kb * 8) + b * 8 + s + 1],
                        &act_refs[..mt],
                        s,
                        &mut acc,
                    );
                }
            }
        }
    }
    for (i, row) in acc[..mt].iter().enumerate() {
        _mm512_storeu_ps(dst_ptr.add((m0 + i) * n + nt * TILE_N), row[0]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_unit_256(
    packed: &PackedX86,
    lhs_q: &[BlockQ8K],
    kb: usize,
    nt: usize,
    m0: usize,
    mt: usize,
    dst_ptr: *mut f32,
    n: usize,
    vnni: bool,
) {
    use core::arch::x86_64::*;
    let mut act_refs: [&BlockQ8K; kernels::MAX_MT] = [&lhs_q[m0 * kb]; kernels::MAX_MT];
    let mut acc = [[_mm256_setzero_ps(); 2]; kernels::MAX_MT];
    for b in 0..kb {
        for (i, a) in act_refs.iter_mut().enumerate().take(mt) {
            *a = &lhs_q[(m0 + i) * kb + b];
        }
        match packed {
            PackedX86::Q2K(tiles) => {
                let t = &tiles[nt * kb + b];
                if vnni {
                    kernels256::q2k_tile_avxvnni(t, &act_refs[..mt], &mut acc)
                } else {
                    kernels256::q2k_tile_avx2(t, &act_refs[..mt], &mut acc)
                }
            }
            PackedX86::Q3K(tiles) => {
                let t = &tiles[nt * kb + b];
                if vnni {
                    kernels256::q3k_tile_avxvnni(t, &act_refs[..mt], &mut acc)
                } else {
                    kernels256::q3k_tile_avx2(t, &act_refs[..mt], &mut acc)
                }
            }
            PackedX86::Q4K(tiles) => {
                let t = &tiles[nt * kb + b];
                if vnni {
                    kernels256::q4k_tile_avxvnni(t, &act_refs[..mt], &mut acc)
                } else {
                    kernels256::q4k_tile_avx2(t, &act_refs[..mt], &mut acc)
                }
            }
            PackedX86::Q6K(tiles) => {
                let t = &tiles[nt * kb + b];
                if vnni {
                    kernels256::q6k_tile_avxvnni(t, &act_refs[..mt], &mut acc)
                } else {
                    kernels256::q6k_tile_avx2(t, &act_refs[..mt], &mut acc)
                }
            }
            PackedX86::Q8_0(tiles) => {
                for s in (0..8).step_by(2) {
                    kernels256::q8_0_tile2_avxvnni(
                        &tiles[nt * (kb * 8) + b * 8 + s],
                        &tiles[nt * (kb * 8) + b * 8 + s + 1],
                        &act_refs[..mt],
                        s,
                        &mut acc,
                    );
                }
            }
        }
    }
    for (i, row) in acc[..mt].iter().enumerate() {
        _mm256_storeu_ps(dst_ptr.add((m0 + i) * n + nt * TILE_N), row[0]);
        _mm256_storeu_ps(dst_ptr.add((m0 + i) * n + nt * TILE_N + 8), row[1]);
    }
}

pub(crate) fn matmul_tiles(
    packed: &PackedX86,
    lhs_q: &[BlockQ8K],
    m: usize,
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let lv = level().expect("select() gated");
        let kb = k / QK_K;
        let n_tiles = n / TILE_N;
        let mt_step = kernels::MAX_MT;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let total_units = n_tiles * m.div_ceil(mt_step);
        let m_units = m.div_ceil(mt_step);
        crate::utils::barrier_pool().execute_chunked(total_units, |range| {
            let dst_ptr = dst_ptr as *mut f32;
            for unit in range {
                let nt = unit / m_units;
                let m0 = (unit % m_units) * mt_step;
                let mt = (m - m0).min(mt_step);
                unsafe {
                    if lv == X86Level::Avx512Vnni {
                        matmul_unit_512(packed, lhs_q, kb, nt, m0, mt, dst_ptr, n);
                    } else {
                        matmul_unit_256(
                            packed,
                            lhs_q,
                            kb,
                            nt,
                            m0,
                            mt,
                            dst_ptr,
                            n,
                            lv == X86Level::AvxVnni,
                        );
                    }
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (packed, lhs_q, m, k, n, dst);
        unreachable!("x86 repack kernels on non-x86 arch");
    }
}

pub(crate) fn pack(
    dtype: super::GgmlDType,
    storage: &dyn QuantizedType,
    n: usize,
    k: usize,
) -> PackedX86 {
    use super::GgmlDType as D;
    match dtype {
        D::Q2K => pack_q2k(storage, n, k),
        D::Q3K => pack_q3k(storage, n, k),
        D::Q4K => pack_q4k(storage, n, k),
        D::Q6K => pack_q6k(storage, n, k),
        D::Q8_0 => pack_q8_0(storage, n, k),
        _ => unreachable!("select() gates dtypes"),
    }
}

// Quantize lhs rows to BlockQ8K, parallelizing only when there are multiple rows.
pub(crate) fn quantize_lhs(lhs: &[f32], m: usize, k: usize) -> Vec<BlockQ8K> {
    let kb = k / QK_K;
    let mut out = vec![BlockQ8K::zeros(); m * kb];
    if m == 1 {
        BlockQ8K::from_float(&lhs[..k], &mut out);
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    crate::utils::barrier_pool().execute_chunked(m, |range| {
        let out_ptr = out_ptr as *mut BlockQ8K;
        for r in range {
            let row = &lhs[r * k..(r + 1) * k];
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * kb), kb) };
            BlockQ8K::from_float(row, dst);
        }
    });
    out
}

// Fused multi-projection gemv: one lhs quantization and one barrier region across
// all projections sharing the same activations (qkv, gate/up). 512-bit only; the
// per-unit body reuses matmul_unit_512 so intrinsics inline in portable builds.
pub(crate) fn gemv_fused(
    parts: &[(&PackedX86, usize)],
    lhs_q: &[BlockQ8K],
    m: usize,
    k: usize,
    dsts: &mut [Vec<f32>],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let kb = k / QK_K;
        let mt_step = kernels::MAX_MT;
        let m_units = m.div_ceil(mt_step);
        // (n, dst ptr, unit offset)
        let mut metas: Vec<(usize, usize, usize)> = Vec::with_capacity(parts.len());
        let mut total = 0usize;
        for (i, (_p, n)) in parts.iter().enumerate() {
            metas.push((*n, dsts[i].as_mut_ptr() as usize, total));
            total += (n / TILE_N) * m_units;
        }
        let parts_ref = parts;
        crate::utils::barrier_pool().execute_chunked(total, |range| {
            for unit in range {
                let pi = metas
                    .iter()
                    .rposition(|(_n, _d, off)| unit >= *off)
                    .unwrap();
                let (n, dst_ptr, off) = metas[pi];
                let local = unit - off;
                let nt = local / m_units;
                let m0 = (local % m_units) * mt_step;
                let mt = (m - m0).min(mt_step);
                unsafe {
                    matmul_unit_512(
                        parts_ref[pi].0,
                        lhs_q,
                        kb,
                        nt,
                        m0,
                        mt,
                        dst_ptr as *mut f32,
                        n,
                    );
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (parts, lhs_q, m, k, dsts);
        unreachable!("x86 repack kernels on non-x86 arch");
    }
}

// AMX-int8 path for large-m (prefill) q4k matmuls: weights unpacked to i8 in tile
// layout (B tile = 8 rows x 64 bytes = 32k x 16n VNNI-paired), activations repacked
// per 16-row block, tdpbssd accumulating 16x16 i32 per 32-k subblock so the q4k
// per-subblock scales apply exactly.
#[repr(C)]
pub(crate) struct TileQ4KAmx {
    pub(crate) scales: [[f32; TILE_N]; 8],
    pub(crate) mins: [[f32; TILE_N]; 8],
    // [subblock (8)][k4-row (8)][16 cols * 4 k] unsigned 4-bit values as i8
    pub(crate) qs: [u8; QK_K * TILE_N],
}

pub(crate) fn amx_available() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        // forced downlevel testing must exercise the 256-bit paths end to end
        if level() != Some(X86Level::Avx512Vnni) {
            return false;
        }
        // is_x86_feature_detected!("amx-int8") is unstable; read CPUID leaf 7 directly
        #[cfg(target_arch = "x86_64")]
        let has_amx = {
            // SAFETY: CPUID is available on every x86_64 CPU, and leaf 7 only
            // reads feature flags. `__cpuid_count` is an `unsafe fn` before
            // Rust 1.94 and safe from 1.94, hence the `allow`.
            #[allow(unused_unsafe)]
            let info = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
            info.edx & (1 << 25) != 0 && info.edx & (1 << 24) != 0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let has_amx = false;
        if !has_amx {
            return false;
        }
        // Linux gates AMX tile state behind a per-process permission request; other
        // OSes would need their own enablement, so AMX stays off there.
        #[cfg(target_os = "linux")]
        {
            const ARCH_REQ_XCOMP_PERM: i32 = 0x1023;
            const XFEATURE_XTILEDATA: u64 = 18;
            let r = unsafe {
                libc::syscall(
                    libc::SYS_arch_prctl,
                    ARCH_REQ_XCOMP_PERM,
                    XFEATURE_XTILEDATA,
                )
            };
            r == 0
        }
        #[cfg(not(target_os = "linux"))]
        false
    })
}

pub(crate) fn pack_q4k_amx(storage: &dyn QuantizedType, n: usize, k: usize) -> Vec<TileQ4KAmx> {
    let blocks = q4k_blocks(storage);
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ4KAmx> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ4KAmx {
                scales: [[0.0; TILE_N]; 8],
                mins: [[0.0; TILE_N]; 8],
                qs: [0; QK_K * TILE_N],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                let d = blk.d.to_f32();
                let dmin = blk.dmin.to_f32();
                for sub in 0..8 {
                    let (sc, mn) = get_scale_min_k4(sub, &blk.scales);
                    tile.scales[sub][r] = d * sc as f32;
                    tile.mins[sub][r] = dmin * mn as f32;
                }
                let mut vals = [0u8; QK_K];
                for c in 0..4 {
                    for j in 0..32 {
                        let byte = blk.qs[c * 32 + j];
                        vals[c * 64 + j] = byte & 0x0F;
                        vals[c * 64 + 32 + j] = byte >> 4;
                    }
                }
                for sub in 0..8 {
                    for krow in 0..8 {
                        for j in 0..4 {
                            tile.qs[((sub * 8 + krow) * TILE_N + r) * 4 + j] =
                                vals[sub * 32 + krow * 4 + j];
                        }
                    }
                }
            }
            out.push(tile);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod amx {
    use super::*;
    use core::arch::x86_64::*;

    #[repr(C, align(64))]
    struct TileCfg {
        palette: u8,
        start_row: u8,
        _rsvd: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    // tmm0 = C (16x16 i32), tmm1 = A (16 x 32 i8), tmm2 = B (8 x 64 i8)
    unsafe fn configure() {
        let mut cfg = TileCfg {
            palette: 1,
            start_row: 0,
            _rsvd: [0; 14],
            colsb: [0; 16],
            rows: [0; 16],
        };
        const _: () = assert!(std::mem::size_of::<TileCfg>() == 64);
        // tmm0-3: C (16x16 i32); tmm4-5: A (16x32 i8); tmm6-7: B (8x64 i8)
        for t in 0..4 {
            cfg.colsb[t] = 64;
            cfg.rows[t] = 16;
        }
        for t in 4..6 {
            cfg.colsb[t] = 32;
            cfg.rows[t] = 16;
        }
        for t in 6..8 {
            cfg.colsb[t] = 64;
            cfg.rows[t] = 8;
        }
        core::arch::asm!(
            "ldtilecfg [{cfg}]",
            cfg = in(reg) &cfg,
            options(nostack)
        );
    }

    thread_local! {
        static AMX_READY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn ensure_configured() {
        AMX_READY.with(|f| {
            if !f.get() {
                unsafe { configure() };
                f.set(true);
            }
        });
    }

    // One (m16-block, n-tile) product over the full k range.
    // a_pack: [kb][8 subs][16 rows * 32 bytes]; returns via dst rows of n floats.
    // 32m x 32n macro-tile: 4 C tiles per (2 A, 2 B) loads so tdp throughput is not
    // gated on tile loads. a_pack holds 32 m-rows (two 16-row halves interleaved by sub).
    #[target_feature(enable = "avx512f,avx512bw")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn q4k_m32(
        tiles: &[TileQ4KAmx],
        nt0: usize,
        n_tiles: usize,
        kb: usize,
        a_pack: &[i8],
        acts: &[&[BlockQ8K]],
        mt: usize,
        dst: *mut f32,
        n: usize,
    ) {
        ensure_configured();
        let two_n = nt0 + 1 < n_tiles;
        let mut c_scratch = [0i32; 4 * 16 * 16];
        let mut facc = [0f32; 32 * 32];
        let a_half = kb * 8 * 16 * 32;
        unsafe {
            for b in 0..kb {
                let t0 = &tiles[nt0 * kb + b];
                let t1 = &tiles[(nt0 + two_n as usize) * kb + b];
                for sub in 0..8 {
                    let a0 = a_pack.as_ptr().add((b * 8 + sub) * 16 * 32);
                    let a1 = a_pack.as_ptr().add(a_half + (b * 8 + sub) * 16 * 32);
                    let b0 = t0.qs.as_ptr().add(sub * 8 * TILE_N * 4);
                    let b1 = t1.qs.as_ptr().add(sub * 8 * TILE_N * 4);
                    core::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        "tilezero tmm3",
                        "tileloadd tmm4, [{a0} + {sa}*1]",
                        "tileloadd tmm6, [{b0} + {sb}*1]",
                        "tdpbssd tmm0, tmm4, tmm6",
                        "tileloadd tmm7, [{b1} + {sb}*1]",
                        "tdpbssd tmm1, tmm4, tmm7",
                        "tileloadd tmm5, [{a1} + {sa}*1]",
                        "tdpbssd tmm2, tmm5, tmm6",
                        "tdpbssd tmm3, tmm5, tmm7",
                        "tilestored [{c} + {sc}*1], tmm0",
                        "tilestored [{c} + {sc}*1 + 1024], tmm1",
                        "tilestored [{c} + {sc}*1 + 2048], tmm2",
                        "tilestored [{c} + {sc}*1 + 3072], tmm3",
                        a0 = in(reg) a0,
                        a1 = in(reg) a1,
                        b0 = in(reg) b0,
                        b1 = in(reg) b1,
                        c = in(reg) c_scratch.as_mut_ptr(),
                        sa = in(reg) 32usize,
                        sb = in(reg) 64usize,
                        sc = in(reg) 64usize,
                        options(nostack)
                    );
                    for half in 0..2 {
                        let rows = if half == 0 {
                            mt.min(16)
                        } else {
                            mt.saturating_sub(16)
                        };
                        if rows == 0 {
                            continue;
                        }
                        for ntl in 0..1 + two_n as usize {
                            let tile = if ntl == 0 { t0 } else { t1 };
                            let scale = _mm512_loadu_ps(tile.scales[sub].as_ptr());
                            let min = _mm512_loadu_ps(tile.mins[sub].as_ptr());
                            let cbase = (half * 2 + ntl) * 256;
                            for mi in 0..rows {
                                let act = &acts[half * 16 + mi][b];
                                let dall = act.d;
                                let ci = _mm512_loadu_si512(
                                    c_scratch.as_ptr().add(cbase + mi * 16) as *const _,
                                );
                                let cf = _mm512_cvtepi32_ps(ci);
                                let fo = (half * 16 + mi) * 32 + ntl * 16;
                                let f = _mm512_loadu_ps(facc.as_ptr().add(fo));
                                let bsum = (act.bsums[sub * 2] as i32
                                    + act.bsums[sub * 2 + 1] as i32)
                                    as f32;
                                let f = _mm512_fmadd_ps(
                                    cf,
                                    _mm512_mul_ps(scale, _mm512_set1_ps(dall)),
                                    f,
                                );
                                let f = _mm512_fnmadd_ps(min, _mm512_set1_ps(dall * bsum), f);
                                _mm512_storeu_ps(facc.as_mut_ptr().add(fo), f);
                            }
                        }
                    }
                }
            }
            let n_cols = 16 * (1 + two_n as usize);
            for mi in 0..mt {
                std::ptr::copy_nonoverlapping(
                    facc.as_ptr().add(mi * 32),
                    dst.add(mi * n + nt0 * TILE_N),
                    n_cols,
                );
            }
        }
    }
}

// AMX matmul: m >= 32, q4k only. acts are per-row BlockQ8K slices.
pub(crate) fn matmul_amx_q4k(
    tiles: &[TileQ4KAmx],
    lhs_q: &[BlockQ8K],
    m: usize,
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let kb = k / QK_K;
        let n_tiles = n / TILE_N;
        let m_blocks = m.div_ceil(32);
        let dst_ptr = dst.as_mut_ptr() as usize;
        let lhs_ref = lhs_q;
        crate::utils::barrier_pool().execute_chunked(m_blocks, |range| {
            let dst_ptr = dst_ptr as *mut f32;
            // per-thread activation repack buffer (two 16-row halves), reused across n
            let a_half = kb * 8 * 16 * 32;
            let mut a_pack = vec![0i8; 2 * a_half];
            let mut act_rows: Vec<&[BlockQ8K]> = Vec::with_capacity(32);
            for mb in range {
                let m0 = mb * 32;
                let mt = (m - m0).min(32);
                act_rows.clear();
                for i in 0..mt {
                    act_rows.push(&lhs_ref[(m0 + i) * kb..(m0 + i + 1) * kb]);
                }
                a_pack.fill(0);
                for (i, row) in act_rows.iter().enumerate() {
                    let base = (i / 16) * a_half;
                    let r = i % 16;
                    for b in 0..kb {
                        let qs = &row[b].qs;
                        for sub in 0..8 {
                            let dst_off = base + ((b * 8 + sub) * 16 + r) * 32;
                            a_pack[dst_off..dst_off + 32]
                                .copy_from_slice(&qs[sub * 32..sub * 32 + 32]);
                        }
                    }
                }
                let mut nt = 0;
                while nt < n_tiles {
                    unsafe {
                        amx::q4k_m32(
                            tiles,
                            nt,
                            n_tiles,
                            kb,
                            &a_pack,
                            &act_rows,
                            mt,
                            dst_ptr.add(m0 * n),
                            n,
                        )
                    };
                    nt += 2;
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tiles, lhs_q, m, k, n, dst);
        unreachable!()
    }
}

// 256-bit kernel tier for CPUs without AVX512: AVX-VNNI (vpdpbusd ymm) or pure AVX2
// (maddubs+madd, safe for the u4/u6 x i8 operand ranges). Same tile layout, each
// 16-column group processed as two ymm halves.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum X86Level {
    Avx512Vnni,
    AvxVnni,
    Avx2,
}

pub(crate) fn level() -> Option<X86Level> {
    use std::sync::OnceLock;
    static LEVEL: OnceLock<Option<X86Level>> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let force_avx2 = std::env::var("MISTRALRS_FORCE_AVX2").as_deref() == Ok("1");
        let force_vnni = std::env::var("MISTRALRS_FORCE_AVXVNNI").as_deref() == Ok("1");
        if !force_avx2
            && !force_vnni
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
        {
            return Some(X86Level::Avx512Vnni);
        }
        if !force_avx2
            && (force_vnni || is_x86_feature_detected!("avxvnni"))
            && is_x86_feature_detected!("avx2")
        {
            return Some(X86Level::AvxVnni);
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Some(X86Level::Avx2);
        }
        None
    })
}

#[cfg(target_arch = "x86_64")]
mod kernels256 {
    use super::kernels::MAX_MT;
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn bcast4_256(act: &[i8], off: usize) -> __m256i {
        _mm256_set1_epi32(std::ptr::read_unaligned(act.as_ptr().add(off) as *const i32))
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dp_vnni(acc: __m256i, w_u8: __m256i, a_i8: __m256i) -> __m256i {
        _mm256_dpbusd_avx_epi32(acc, w_u8, a_i8)
    }

    // dpbusd stand-in for pure AVX2: maddubs (u8 x i8 -> i16 pairs) then madd against ones.
    #[target_feature(enable = "avx2")]
    unsafe fn dp_avx2(acc: __m256i, w_u8: __m256i, a_i8: __m256i) -> __m256i {
        let prod16 = _mm256_maddubs_epi16(w_u8, a_i8);
        _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, _mm256_set1_epi16(1)))
    }

    macro_rules! q2k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ2K,
                acts: &[&BlockQ8K],
                acc: &mut [[__m256; 2]],
            ) {
                let mask2 = _mm256_set1_epi8(0x03);
                let lo16 = _mm256_set1_epi32(0xFFFF);
                let lo4 = _mm_set1_epi8(0x0F);
                let mut isum_tot = [[_mm256_setzero_si256(); 2]; MAX_MT];
                let mut min_tot = [[_mm256_setzero_si256(); 2]; MAX_MT];
                for sub2 in 0..8 {
                    let sa = sub2 * 2;
                    let sb = sa + 1;
                    let mut isum_a = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    let mut isum_b = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    for h in 0..2 {
                        let wa = _mm256_loadu_si256(
                            tile.qs.as_ptr().add(sa * TILE_N * 4 + h * 32) as *const _
                        );
                        let wb = _mm256_loadu_si256(
                            tile.qs.as_ptr().add(sb * TILE_N * 4 + h * 32) as *const _
                        );
                        let qa0 = _mm256_and_si256(wa, mask2);
                        let qa1 = _mm256_and_si256(_mm256_srli_epi16(wa, 2), mask2);
                        let qa2 = _mm256_and_si256(_mm256_srli_epi16(wa, 4), mask2);
                        let qa3 = _mm256_and_si256(_mm256_srli_epi16(wa, 6), mask2);
                        let qb0 = _mm256_and_si256(wb, mask2);
                        let qb1 = _mm256_and_si256(_mm256_srli_epi16(wb, 2), mask2);
                        let qb2 = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask2);
                        let qb3 = _mm256_and_si256(_mm256_srli_epi16(wb, 6), mask2);
                        for (m, act) in acts.iter().enumerate() {
                            let off_a = sa * 16;
                            let off_b = sb * 16;
                            isum_a[m][h] = $dp(isum_a[m][h], qa0, bcast4_256(&act.qs, off_a));
                            isum_b[m][h] = $dp(isum_b[m][h], qb0, bcast4_256(&act.qs, off_b));
                            isum_a[m][h] = $dp(isum_a[m][h], qa1, bcast4_256(&act.qs, off_a + 4));
                            isum_b[m][h] = $dp(isum_b[m][h], qb1, bcast4_256(&act.qs, off_b + 4));
                            isum_a[m][h] = $dp(isum_a[m][h], qa2, bcast4_256(&act.qs, off_a + 8));
                            isum_b[m][h] = $dp(isum_b[m][h], qb2, bcast4_256(&act.qs, off_b + 8));
                            isum_a[m][h] = $dp(isum_a[m][h], qa3, bcast4_256(&act.qs, off_a + 12));
                            isum_b[m][h] = $dp(isum_b[m][h], qb3, bcast4_256(&act.qs, off_b + 12));
                        }
                    }
                    for h in 0..2 {
                        let raw_sc =
                            _mm_loadu_si128(tile.scales[sub2].as_ptr().add(h * 8) as *const _);
                        let sc_ab = _mm256_cvtepu8_epi16(_mm_and_si128(raw_sc, lo4));
                        let mn_ab =
                            _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(raw_sc, 4), lo4));
                        for (m, act) in acts.iter().enumerate() {
                            let isum_ab = _mm256_or_si256(
                                _mm256_and_si256(isum_a[m][h], lo16),
                                _mm256_slli_epi32(isum_b[m][h], 16),
                            );
                            isum_tot[m][h] =
                                _mm256_add_epi32(isum_tot[m][h], _mm256_madd_epi16(isum_ab, sc_ab));
                            let bsum_ab = _mm256_set1_epi32(std::ptr::read_unaligned(
                                act.bsums.as_ptr().add(sa) as *const i32,
                            ));
                            min_tot[m][h] =
                                _mm256_add_epi32(min_tot[m][h], _mm256_madd_epi16(mn_ab, bsum_ab));
                        }
                    }
                }
                for h in 0..2 {
                    let d = _mm256_loadu_ps(tile.d.as_ptr().add(h * 8));
                    let dmin = _mm256_loadu_ps(tile.dmin.as_ptr().add(h * 8));
                    for (m, act) in acts.iter().enumerate() {
                        let dall = _mm256_set1_ps(act.d);
                        acc[m][h] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(isum_tot[m][h]),
                            _mm256_mul_ps(d, dall),
                            acc[m][h],
                        );
                        acc[m][h] = _mm256_fnmadd_ps(
                            _mm256_cvtepi32_ps(min_tot[m][h]),
                            _mm256_mul_ps(dmin, dall),
                            acc[m][h],
                        );
                    }
                }
            }
        };
    }
    q2k_tile_256!(q2k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q2k_tile_256!(q2k_tile_avx2, dp_avx2, "avx2,fma");

    macro_rules! q3k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ3K,
                acts: &[&BlockQ8K],
                acc: &mut [[__m256; 2]],
            ) {
                let mask = _mm256_set1_epi8(0x0F_u8 as i8);
                let lo16 = _mm256_set1_epi32(0xFFFF);
                let mut isum_tot = [[_mm256_setzero_si256(); 2]; MAX_MT];
                for sub2 in 0..8 {
                    let sa = sub2 * 2;
                    let sb = sa + 1;
                    let mut isum_a = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    let mut isum_b = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    for g8 in 0..2 {
                        let ga = sa * 2 + g8;
                        let gb = sb * 2 + g8;
                        for h in 0..2 {
                            let wa = _mm256_loadu_si256(
                                tile.qs.as_ptr().add(ga * TILE_N * 4 + h * 32) as *const _,
                            );
                            let wb = _mm256_loadu_si256(
                                tile.qs.as_ptr().add(gb * TILE_N * 4 + h * 32) as *const _,
                            );
                            let lo_a = _mm256_and_si256(wa, mask);
                            let hi_a = _mm256_and_si256(_mm256_srli_epi16(wa, 4), mask);
                            let lo_b = _mm256_and_si256(wb, mask);
                            let hi_b = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask);
                            for (m, act) in acts.iter().enumerate() {
                                isum_a[m][h] =
                                    $dp(isum_a[m][h], lo_a, bcast4_256(&act.qs, sa * 16 + g8 * 8));
                                isum_b[m][h] =
                                    $dp(isum_b[m][h], lo_b, bcast4_256(&act.qs, sb * 16 + g8 * 8));
                                isum_a[m][h] = $dp(
                                    isum_a[m][h],
                                    hi_a,
                                    bcast4_256(&act.qs, sa * 16 + g8 * 8 + 4),
                                );
                                isum_b[m][h] = $dp(
                                    isum_b[m][h],
                                    hi_b,
                                    bcast4_256(&act.qs, sb * 16 + g8 * 8 + 4),
                                );
                            }
                        }
                    }
                    for h in 0..2 {
                        let sc_ab = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            tile.scales[sub2].as_ptr().add(h * 8) as *const _,
                        ));
                        for (m, act) in acts.iter().enumerate() {
                            let da = _mm256_sub_epi32(
                                isum_a[m][h],
                                _mm256_set1_epi32(4 * act.bsums[sa] as i32),
                            );
                            let db = _mm256_sub_epi32(
                                isum_b[m][h],
                                _mm256_set1_epi32(4 * act.bsums[sb] as i32),
                            );
                            let dab = _mm256_or_si256(
                                _mm256_and_si256(da, lo16),
                                _mm256_slli_epi32(db, 16),
                            );
                            isum_tot[m][h] =
                                _mm256_add_epi32(isum_tot[m][h], _mm256_madd_epi16(dab, sc_ab));
                        }
                    }
                }
                for h in 0..2 {
                    let d = _mm256_loadu_ps(tile.d.as_ptr().add(h * 8));
                    for (m, act) in acts.iter().enumerate() {
                        acc[m][h] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(isum_tot[m][h]),
                            _mm256_mul_ps(d, _mm256_set1_ps(act.d)),
                            acc[m][h],
                        );
                    }
                }
            }
        };
    }
    q3k_tile_256!(q3k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q3k_tile_256!(q3k_tile_avx2, dp_avx2, "avx2,fma");

    macro_rules! q4k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ4K,
                acts: &[&BlockQ8K],
                acc: &mut [[__m256; 2]],
            ) {
                let mask = _mm256_set1_epi8(0x0F_u8 as i8);
                for sub in 0..8 {
                    let mut isum = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    for g4 in 0..4 {
                        let g = sub * 4 + g4;
                        for h in 0..2 {
                            let w = _mm256_loadu_si256(
                                tile.qs.as_ptr().add(g * TILE_N * 4 + h * 32) as *const _,
                            );
                            let lo = _mm256_and_si256(w, mask);
                            let hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask);
                            for (m, act) in acts.iter().enumerate() {
                                let a_lo = bcast4_256(&act.qs, sub * 32 + g4 * 8);
                                let a_hi = bcast4_256(&act.qs, sub * 32 + g4 * 8 + 4);
                                isum[m][h] = $dp(isum[m][h], lo, a_lo);
                                isum[m][h] = $dp(isum[m][h], hi, a_hi);
                            }
                        }
                    }
                    for h in 0..2 {
                        let scale = _mm256_loadu_ps(tile.scales[sub].as_ptr().add(h * 8));
                        let min = _mm256_loadu_ps(tile.mins[sub].as_ptr().add(h * 8));
                        for (m, act) in acts.iter().enumerate() {
                            let dall = act.d;
                            let f = _mm256_cvtepi32_ps(isum[m][h]);
                            acc[m][h] = _mm256_fmadd_ps(
                                f,
                                _mm256_mul_ps(scale, _mm256_set1_ps(dall)),
                                acc[m][h],
                            );
                            let bsum =
                                (act.bsums[sub * 2] as i32 + act.bsums[sub * 2 + 1] as i32) as f32;
                            acc[m][h] =
                                _mm256_fnmadd_ps(min, _mm256_set1_ps(dall * bsum), acc[m][h]);
                        }
                    }
                }
            }
        };
    }
    q4k_tile_256!(q4k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q4k_tile_256!(q4k_tile_avx2, dp_avx2, "avx2,fma");

    macro_rules! q6k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ6K,
                acts: &[&BlockQ8K],
                acc: &mut [[__m256; 2]],
            ) {
                for sub in 0..16 {
                    let mut isum = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    for g4 in 0..4 {
                        let g = sub * 4 + g4;
                        for h in 0..2 {
                            let w = _mm256_loadu_si256(
                                tile.qs.as_ptr().add(g * TILE_N * 4 + h * 32) as *const _,
                            );
                            for (m, act) in acts.iter().enumerate() {
                                let a = bcast4_256(&act.qs, sub * 16 + g4 * 4);
                                isum[m][h] = $dp(isum[m][h], w, a);
                            }
                        }
                    }
                    for h in 0..2 {
                        let scale = _mm256_loadu_ps(tile.scales[sub].as_ptr().add(h * 8));
                        for (m, act) in acts.iter().enumerate() {
                            let dall = act.d;
                            let bsum = act.bsums[sub] as f32;
                            let f = _mm256_sub_ps(
                                _mm256_cvtepi32_ps(isum[m][h]),
                                _mm256_set1_ps(32.0 * bsum),
                            );
                            acc[m][h] = _mm256_fmadd_ps(
                                f,
                                _mm256_mul_ps(scale, _mm256_set1_ps(dall)),
                                acc[m][h],
                            );
                        }
                    }
                }
            }
        };
    }
    q6k_tile_256!(q6k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q6k_tile_256!(q6k_tile_avx2, dp_avx2, "avx2,fma");

    // q8_0 needs true dpbusd (u8 range overflows maddubs' i16 pairs), so vnni only.
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub(crate) unsafe fn q8_0_tile2_avxvnni(
        t0: &TileQ8_0,
        t1: &TileQ8_0,
        acts: &[&BlockQ8K],
        sub32: usize,
        acc: &mut [[__m256; 2]],
    ) {
        let mut isum_a = [[_mm256_setzero_si256(); 2]; MAX_MT];
        let mut isum_b = [[_mm256_setzero_si256(); 2]; MAX_MT];
        for g4 in 0..8 {
            for h in 0..2 {
                let wa =
                    _mm256_loadu_si256(t0.qs.as_ptr().add(g4 * TILE_N * 4 + h * 32) as *const _);
                let wb =
                    _mm256_loadu_si256(t1.qs.as_ptr().add(g4 * TILE_N * 4 + h * 32) as *const _);
                for (m, act) in acts.iter().enumerate() {
                    isum_a[m][h] = _mm256_dpbusd_avx_epi32(
                        isum_a[m][h],
                        wa,
                        bcast4_256(&act.qs, sub32 * 32 + g4 * 4),
                    );
                    isum_b[m][h] = _mm256_dpbusd_avx_epi32(
                        isum_b[m][h],
                        wb,
                        bcast4_256(&act.qs, (sub32 + 1) * 32 + g4 * 4),
                    );
                }
            }
        }
        for (blk, isum, tile) in [(sub32, &isum_a, t0), (sub32 + 1, &isum_b, t1)] {
            for h in 0..2 {
                let dw = _mm256_cvtph_ps(_mm_loadu_si128(tile.d.as_ptr().add(h * 8) as *const _));
                for (m, act) in acts.iter().enumerate() {
                    let bsum = (act.bsums[blk * 2] as i32 + act.bsums[blk * 2 + 1] as i32) as f32;
                    let f =
                        _mm256_sub_ps(_mm256_cvtepi32_ps(isum[m][h]), _mm256_set1_ps(128.0 * bsum));
                    acc[m][h] =
                        _mm256_fmadd_ps(f, _mm256_mul_ps(dw, _mm256_set1_ps(act.d)), acc[m][h]);
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::quantized::GgmlDType;

    fn run_packed_against_unopt<T: GgmlType<VecDotType = BlockQ8K>>(
        dtype: GgmlDType,
        blocks: &[T],
        acts: &[BlockQ8K],
        n: usize,
        k: usize,
        m: usize,
    ) {
        let kb = k / QK_K;
        let storage: &dyn QuantizedType = &blocks.to_vec();
        let packed = pack(dtype, storage, n, k);

        let mut expected = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                expected[row * n + col] = T::vec_dot_unopt(
                    k,
                    &blocks[col * kb..(col + 1) * kb],
                    &acts[row * kb..(row + 1) * kb],
                );
            }
        }

        let check_tier = |label: &str, run_fn: &dyn Fn(&mut [f32])| {
            let mut got = vec![0.0f32; m * n];
            run_fn(&mut got);
            for i in 0..got.len() {
                let diff = (got[i] - expected[i]).abs();
                let scale = expected[i].abs().max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "{dtype:?} {label} m={m} idx={i}: got={} expected={} diff={diff}",
                    got[i],
                    expected[i]
                );
            }
        };

        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
        {
            check_tier("avx512vnni", &|dst| {
                for nt in 0..n / TILE_N {
                    let mut m0 = 0;
                    while m0 < m {
                        let mt = (m - m0).min(kernels::MAX_MT);
                        unsafe {
                            matmul_unit_512(&packed, acts, kb, nt, m0, mt, dst.as_mut_ptr(), n);
                        }
                        m0 += mt;
                    }
                }
            });
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            check_tier("avx2", &|dst| {
                for nt in 0..n / TILE_N {
                    let mut m0 = 0;
                    while m0 < m {
                        let mt = (m - m0).min(kernels::MAX_MT);
                        unsafe {
                            matmul_unit_256(
                                &packed,
                                acts,
                                kb,
                                nt,
                                m0,
                                mt,
                                dst.as_mut_ptr(),
                                n,
                                false,
                            );
                        }
                        m0 += mt;
                    }
                }
            });
            if is_x86_feature_detected!("avxvnni") {
                check_tier("avxvnni", &|dst| {
                    for nt in 0..n / TILE_N {
                        let mut m0 = 0;
                        while m0 < m {
                            let mt = (m - m0).min(kernels::MAX_MT);
                            unsafe {
                                matmul_unit_256(
                                    &packed,
                                    acts,
                                    kb,
                                    nt,
                                    m0,
                                    mt,
                                    dst.as_mut_ptr(),
                                    n,
                                    true,
                                );
                            }
                            m0 += mt;
                        }
                    }
                });
            }
        }
    }

    #[test]
    fn q2k_and_q3k_tiles_match_unopt_including_extremes() {
        let (n, k) = (32usize, 512usize);
        let kb = k / QK_K;

        let mut w_f32 = vec![0.0f32; n * k];
        for (i, v) in w_f32.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(2654435761) >> 16) as i16) as f32 / 16384.0;
        }
        let mut q2_blocks = vec![BlockQ2K::zeros(); n * kb];
        let mut q3_blocks = vec![BlockQ3K::zeros(); n * kb];
        BlockQ2K::from_float(&w_f32, &mut q2_blocks);
        BlockQ3K::from_float(&w_f32, &mut q3_blocks);

        for m in [1usize, 2, 3, 4, 5, 7] {
            let mut a_f32 = vec![0.0f32; m * k];
            for (i, v) in a_f32.iter_mut().enumerate() {
                *v = (((i + m * 17).wrapping_mul(2246822519) >> 16) as i16) as f32 / 16384.0;
            }
            let acts = quantize_lhs(&a_f32, m, k);
            run_packed_against_unopt(GgmlDType::Q2K, &q2_blocks, &acts, n, k, m);
            run_packed_against_unopt(GgmlDType::Q3K, &q3_blocks, &acts, n, k, m);
        }

        // Worst-case extreme magnitudes to verify zero i16/i32 overflow in madd_epi16 paths
        let mut extreme_acts = vec![BlockQ8K::zeros(); 2 * kb];
        for (idx, act) in extreme_acts.iter_mut().enumerate() {
            act.d = 0.25;
            let val: i8 = if idx % 2 == 0 { -128 } else { 127 };
            act.qs.fill(val);
            act.bsums.fill(16 * val as i16);
        }
        let mut extreme_q2 = vec![BlockQ2K::zeros(); TILE_N * kb];
        for blk in &mut extreme_q2 {
            blk.d = f16::from_f32(0.5);
            blk.dmin = f16::from_f32(0.5);
            blk.scales.fill(0xFF);
            blk.qs.fill(0xFF);
        }
        run_packed_against_unopt(GgmlDType::Q2K, &extreme_q2, &extreme_acts, TILE_N, k, 2);

        let mut extreme_q3 = vec![BlockQ3K::zeros(); TILE_N * kb];
        for (i, blk) in extreme_q3.iter_mut().enumerate() {
            blk.d = f16::from_f32(0.5);
            // All-zero scales -> decoded scale = -32; all-0xFF scales -> decoded scale = +31
            blk.scales.fill(if i % 2 == 0 { 0x00 } else { 0xFF });
            blk.qs.fill(if i % 2 == 0 { 0x00 } else { 0xFF });
            blk.hmask.fill(if i % 2 == 0 { 0x00 } else { 0xFF });
        }
        run_packed_against_unopt(GgmlDType::Q3K, &extreme_q3, &extreme_acts, TILE_N, k, 2);
    }
}
