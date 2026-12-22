//! x86 repacked quantized kernels: weights tiled [n/16][k-blocks][16 rows] so one
//! vpdpbusd (AVX512-VNNI) produces 16 output columns for 4 k-values per instruction.
//! Activations are BlockQ8K rows; q4k/q6k quants are unsigned so vpdpbusd applies
//! directly with the min/offset terms corrected through the q8k bsums, and q8_0
//! weights are stored offset by +128 with the same correction.

use super::k_quants::{BlockQ6K, BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use super::{GgmlType, QuantizedType};
use half::f16;

pub(crate) const TILE_N: usize = 16;

struct SyncMutPtr<T>(*mut T);

impl<T> Clone for SyncMutPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SyncMutPtr<T> {}

unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    unsafe fn add(self, count: usize) -> *mut T {
        self.0.add(count)
    }
}

#[inline]
fn should_parallelize(work_items: usize, min_items: usize) -> bool {
    work_items >= min_items && rayon::current_thread_index().is_none()
}

// One k-superblock (256 values) for 16 output rows in lossless 1.00x layout (2,304 B = 16 x 144 B):
// stores the exact 256 bytes of GGUF f16/6-bit headers transposed across the 16 SIMD lanes
// alongside the 2,048-byte nibble-packed weights, unpacking scales/mins and AMX i8 tiles on the fly.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct TileQ4K {
    pub(crate) d: [f16; TILE_N],
    pub(crate) dmin: [f16; TILE_N],
    pub(crate) scales: [[u8; TILE_N]; 12],
    // nibble-packed: [k8-group (32)][row (16)][4 bytes]; byte j = q[8g+j] | q[8g+j+4] << 4
    pub(crate) qs: [u8; QK_K / 8 * TILE_N * 4],
}

const _: () = assert!(std::mem::size_of::<TileQ4K>() == 2304);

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
    Q4K(Vec<TileQ4K>),
    Q6K(Vec<TileQ6K>),
    Q8_0(Vec<TileQ8_0>),
}

pub(crate) fn select(dtype: super::GgmlDType, m: usize, n: usize, k: usize) -> bool {
    use super::GgmlDType as D;
    let Some(lv) = level() else {
        return false;
    };
    if n == 0 || k == 0 || !n.is_multiple_of(TILE_N) || !k.is_multiple_of(QK_K) {
        return false;
    }
    match dtype {
        D::Q4K => true,
        // Keep Q6K GEMV on compact weights; expanded tiles cost bandwidth
        // without reuse across multiple activation rows.
        D::Q6K => m > 1,
        // pure avx2 maddubs overflows on the +128 u8 range; q8_0 needs real dpbusd
        D::Q8_0 => lv != X86Level::Avx2,
        _ => false,
    }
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

const Q4K_BLOCK_BYTES: usize = std::mem::size_of::<super::k_quants::BlockQ4K>();

unsafe fn pack_q4k_tile_group_into(raw: &[u8], kb: usize, t: usize, out_ptr: *mut TileQ4K) {
    for b in 0..kb {
        let tile = out_ptr.add(b);
        let d_ptr = std::ptr::addr_of_mut!((*tile).d) as *mut f16;
        let dmin_ptr = std::ptr::addr_of_mut!((*tile).dmin) as *mut f16;
        let scales_ptr = std::ptr::addr_of_mut!((*tile).scales) as *mut u8;
        let qs_ptr = std::ptr::addr_of_mut!((*tile).qs) as *mut u8;
        for r in 0..TILE_N {
            let off = ((t * TILE_N + r) * kb + b) * Q4K_BLOCK_BYTES;
            let blk = &raw[off..off + Q4K_BLOCK_BYTES];
            *d_ptr.add(r) = f16::from_le_bytes([blk[0], blk[1]]);
            *dmin_ptr.add(r) = f16::from_le_bytes([blk[2], blk[3]]);
            for s in 0..12 {
                *scales_ptr.add(s * TILE_N + r) = blk[4 + s];
            }
            let qs = &blk[16..144];
            // q4k qs: 32-byte chunks c hold values [c*64, c*64+32) in the low nibbles
            // and [c*64+32, c*64+64) in the high nibbles; each 8-value group g = sub*4 + g4
            // comes directly from chunk c = sub / 2 at offset (g4 * 8).
            for sub in 0..8 {
                let c = sub / 2;
                let shift = (sub % 2) * 4;
                for g4 in 0..4 {
                    let g = sub * 4 + g4;
                    let src_base = c * 32 + g4 * 8;
                    let dst_base = (g * TILE_N + r) * 4;
                    for j in 0..4 {
                        let lo = (qs[src_base + j] >> shift) & 0x0F;
                        let hi = (qs[src_base + j + 4] >> shift) & 0x0F;
                        *qs_ptr.add(dst_base + j) = lo | (hi << 4);
                    }
                }
            }
        }
    }
}

pub(crate) fn pack_q4k_from_raw_bytes(
    raw: &[u8],
    n: usize,
    k: usize,
) -> crate::Result<Vec<TileQ4K>> {
    if n == 0 || k == 0 || !n.is_multiple_of(TILE_N) || !k.is_multiple_of(QK_K) {
        crate::bail!("invalid q4k repack dimensions ({n}, {k})");
    }
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let total_tiles = n_tiles
        .checked_mul(kb)
        .ok_or_else(|| crate::Error::Msg("q4k tile count overflow".into()))?;
    let expected_bytes = total_tiles
        .checked_mul(std::mem::size_of::<TileQ4K>())
        .ok_or_else(|| crate::Error::Msg("q4k byte size overflow".into()))?;
    if raw.len() != expected_bytes {
        crate::bail!(
            "q4k storage size mismatch for shape ({n}, {k}): got {} bytes, expected {expected_bytes}",
            raw.len()
        );
    }
    let mut out: Vec<TileQ4K> = Vec::with_capacity(total_tiles);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    if !should_parallelize(total_tiles, 64) {
        for t in 0..n_tiles {
            unsafe { pack_q4k_tile_group_into(raw, kb, t, out_ptr.add(t * kb)) };
        }
    } else {
        crate::utils::barrier_pool().execute_static(n_tiles, move |range| {
            let out_ptr = out_ptr;
            for t in range {
                unsafe { pack_q4k_tile_group_into(raw, kb, t, out_ptr.add(t * kb)) };
            }
        });
    }
    // SAFETY: every tile in `0..n_tiles * kb` was initialized above.
    unsafe { out.set_len(total_tiles) };
    Ok(out)
}

pub(crate) fn pack_q4k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let raw =
        unsafe { std::slice::from_raw_parts(storage.as_ptr(), storage.storage_size_in_bytes()) };
    PackedX86::Q4K(
        pack_q4k_from_raw_bytes(raw, n, k).expect("select() and check_shape() validated q4k size"),
    )
}

#[inline]
fn tile_row_scale_min(tile: &TileQ4K, r: usize, sub: usize) -> (u8, u8) {
    if sub < 4 {
        (tile.scales[sub][r] & 0x3F, tile.scales[sub + 4][r] & 0x3F)
    } else {
        (
            (tile.scales[sub + 4][r] & 0x0F) | ((tile.scales[sub - 4][r] >> 6) << 4),
            (tile.scales[sub + 4][r] >> 4) | ((tile.scales[sub][r] >> 6) << 4),
        )
    }
}

#[inline]
unsafe fn dequantize_tile_row_ptr(tile: &TileQ4K, r: usize, dst: *mut f32) {
    let d = tile.d[r].to_f32();
    let min = tile.dmin[r].to_f32();
    for sub in 0..8 {
        let (sc, m) = tile_row_scale_min(tile, r, sub);
        let d_sub = d * (sc as f32);
        let m_sub = min * (m as f32);
        for g4 in 0..4 {
            let g = sub * 4 + g4;
            let src_base = (g * TILE_N + r) * 4;
            let dst_base = sub * 32 + g4 * 8;
            for j in 0..4 {
                let packed = tile.qs[src_base + j];
                *dst.add(dst_base + j) = d_sub * ((packed & 0x0F) as f32) - m_sub;
                *dst.add(dst_base + j + 4) = d_sub * ((packed >> 4) as f32) - m_sub;
            }
        }
    }
}

#[inline]
unsafe fn unpack_tile_row_to_raw_ptr(tile: &TileQ4K, r: usize, dst: *mut u8) {
    std::ptr::copy_nonoverlapping(tile.d[r].to_le_bytes().as_ptr(), dst, 2);
    std::ptr::copy_nonoverlapping(tile.dmin[r].to_le_bytes().as_ptr(), dst.add(2), 2);
    for (s, row_scales) in tile.scales.iter().enumerate() {
        *dst.add(4 + s) = row_scales[r];
    }
    for c in 0..4 {
        let sub_lo = 2 * c;
        let sub_hi = 2 * c + 1;
        for g4 in 0..4 {
            let g_lo = sub_lo * 4 + g4;
            let g_hi = sub_hi * 4 + g4;
            let base_lo = (g_lo * TILE_N + r) * 4;
            let base_hi = (g_hi * TILE_N + r) * 4;
            let out_base = 16 + c * 32 + g4 * 8;
            for j in 0..4 {
                let p_lo = tile.qs[base_lo + j];
                let p_hi = tile.qs[base_hi + j];
                *dst.add(out_base + j) = (p_lo & 0x0F) | ((p_hi & 0x0F) << 4);
                *dst.add(out_base + j + 4) = (p_lo >> 4) | (p_hi & 0xF0);
            }
        }
    }
}

/// Unified 1.00x CPU storage for 2D Q4_K weight matrices (`n % 16 == 0, k % 256 == 0`):
/// replaces `Vec<BlockQ4K>` + `PackedCache.x86` + `PackedCache.x86_amx` with a single
/// lossless `Vec<TileQ4K>` allocation of identical byte size (4.50 bits/weight).
pub(crate) struct RepackedQ4KX86 {
    n: usize,
    k: usize,
    packed: PackedX86,
}

impl RepackedQ4KX86 {
    pub(crate) fn from_raw_bytes(raw: &[u8], n: usize, k: usize) -> crate::Result<Self> {
        Ok(Self {
            n,
            k,
            packed: PackedX86::Q4K(pack_q4k_from_raw_bytes(raw, n, k)?),
        })
    }

    pub(crate) fn from_quantized_storage(
        storage: &dyn QuantizedType,
        n: usize,
        k: usize,
    ) -> crate::Result<Self> {
        let raw = unsafe {
            std::slice::from_raw_parts(storage.as_ptr(), storage.storage_size_in_bytes())
        };
        Self::from_raw_bytes(raw, n, k)
    }

    /// Stream-packs a 2D Q4_K tensor directly from a GGUF reader into `Vec<TileQ4K>` using
    /// a bounded row-chunk buffer (~4.5 MiB at `k = 4096`) to avoid holding a duplicate
    /// full-tensor `Vec<u8>` buffer alongside the packed allocation.
    pub(crate) fn read_from_gguf<R: std::io::Read>(
        reader: &mut R,
        n: usize,
        k: usize,
    ) -> crate::Result<Self> {
        if n == 0 || k == 0 || !n.is_multiple_of(TILE_N) || !k.is_multiple_of(QK_K) {
            crate::bail!("invalid q4k repack dimensions ({n}, {k})");
        }
        let kb = k / QK_K;
        let n_tiles = n / TILE_N;
        let total_tiles = n_tiles
            .checked_mul(kb)
            .ok_or_else(|| crate::Error::Msg("q4k tile count overflow".into()))?;
        let tile_bytes = kb
            .checked_mul(std::mem::size_of::<TileQ4K>())
            .ok_or_else(|| crate::Error::Msg("q4k tile row byte size overflow".into()))?;

        const TARGET_CHUNK_BYTES: usize = 4 * 1024 * 1024;
        let chunk_tiles = (TARGET_CHUNK_BYTES / tile_bytes).max(1);
        let buf_tiles = n_tiles.min(chunk_tiles);
        let buf_bytes = buf_tiles
            .checked_mul(tile_bytes)
            .ok_or_else(|| crate::Error::Msg("q4k chunk buffer size overflow".into()))?;
        let mut chunk_buf = vec![0u8; buf_bytes];
        let mut out: Vec<TileQ4K> = Vec::with_capacity(total_tiles);
        let out_ptr = SyncMutPtr(out.as_mut_ptr());

        let mut t0 = 0usize;
        while t0 < n_tiles {
            let count = (n_tiles - t0).min(chunk_tiles);
            let raw_chunk = &mut chunk_buf[..count * tile_bytes];
            reader.read_exact(raw_chunk)?;
            if !should_parallelize(count * kb, 64) {
                for local_t in 0..count {
                    unsafe {
                        pack_q4k_tile_group_into(
                            raw_chunk,
                            kb,
                            local_t,
                            out_ptr.add((t0 + local_t) * kb),
                        );
                    }
                }
            } else {
                let raw_ref: &[u8] = raw_chunk;
                crate::utils::barrier_pool().execute_static(count, move |range| {
                    let out_ptr = out_ptr;
                    for local_t in range {
                        unsafe {
                            pack_q4k_tile_group_into(
                                raw_ref,
                                kb,
                                local_t,
                                out_ptr.add((t0 + local_t) * kb),
                            );
                        }
                    }
                });
            }
            t0 += count;
        }
        // SAFETY: every tile in `0..n_tiles * kb` was initialized after successful reads.
        unsafe { out.set_len(total_tiles) };
        Ok(Self {
            n,
            k,
            packed: PackedX86::Q4K(out),
        })
    }

    pub(crate) fn packed(&self) -> &PackedX86 {
        &self.packed
    }

    pub(crate) fn tiles(&self) -> &[TileQ4K] {
        match &self.packed {
            PackedX86::Q4K(t) => t,
            _ => unreachable!(),
        }
    }

    pub(crate) fn storage_size_in_bytes(&self) -> usize {
        std::mem::size_of_val(self.tiles())
    }

    pub(crate) fn matmul_f32(
        &self,
        mkn: (usize, usize, usize),
        lhs: &[f32],
        dst: &mut [f32],
    ) -> crate::Result<()> {
        let (m, k, n) = mkn;
        if k != self.k || n != self.n {
            crate::bail!(
                "RepackedQ4KX86 shape mismatch: got mkn={mkn:?}, expected n={}, k={}",
                self.n,
                self.k
            );
        }
        let needed_lhs = m
            .checked_mul(self.k)
            .ok_or_else(|| crate::Error::Msg("lhs size overflow".into()))?;
        if lhs.len() < needed_lhs {
            crate::bail!("lhs too small: {} < {needed_lhs}", lhs.len());
        }
        let needed_dst = m
            .checked_mul(self.n)
            .ok_or_else(|| crate::Error::Msg("dst size overflow".into()))?;
        if dst.len() < needed_dst {
            crate::bail!("dst too small: {} < {needed_dst}", dst.len());
        }
        if m == 0 {
            return Ok(());
        }
        let lhs_q = quantize_lhs(&lhs[..needed_lhs], m, self.k);
        if m >= 16 && amx_available() {
            matmul_amx_q4k(
                self.tiles(),
                &lhs_q,
                m,
                self.k,
                self.n,
                &mut dst[..needed_dst],
            );
        } else {
            matmul_tiles(
                &self.packed,
                &lhs_q,
                m,
                self.k,
                self.n,
                &mut dst[..needed_dst],
            );
        }
        Ok(())
    }

    pub(crate) fn embedding(
        &self,
        ids: &[u32],
        rows: usize,
        hidden: usize,
    ) -> crate::Result<crate::CpuStorage> {
        if rows != self.n || hidden != self.k {
            crate::bail!(
                "RepackedQ4KX86 embedding shape mismatch: ({rows}, {hidden}) vs ({}, {})",
                self.n,
                self.k
            );
        }
        let out_elems = ids
            .len()
            .checked_mul(hidden)
            .ok_or_else(|| crate::Error::Msg("embedding output size overflow".into()))?;
        let kb = self.k / QK_K;
        let tiles = self.tiles();
        let mut out = vec![0.0f32; out_elems];
        for (out_row, &row_id) in ids.iter().enumerate() {
            let row = row_id as usize;
            if row >= rows {
                crate::bail!("embedding id {row} is out of range for {rows} rows");
            }
            let t = row / TILE_N;
            let r = row % TILE_N;
            let dst_row = &mut out[out_row * hidden..(out_row + 1) * hidden];
            for b in 0..kb {
                unsafe {
                    dequantize_tile_row_ptr(
                        &tiles[t * kb + b],
                        r,
                        dst_row.as_mut_ptr().add(b * QK_K),
                    );
                }
            }
        }
        Ok(crate::CpuStorage::F32(out))
    }

    pub(crate) fn dequantize(&self, elem_count: usize) -> crate::Result<crate::CpuStorage> {
        let expected = self
            .n
            .checked_mul(self.k)
            .ok_or_else(|| crate::Error::Msg("dequantize size overflow".into()))?;
        if elem_count != expected {
            crate::bail!("RepackedQ4KX86 dequantize elem_count {elem_count} != {expected}");
        }
        let kb = self.k / QK_K;
        let n_tiles = self.n / TILE_N;
        let k = self.k;
        let tiles = self.tiles();
        let mut ys: Vec<f32> = Vec::with_capacity(elem_count);
        let ys_ptr = SyncMutPtr(ys.as_mut_ptr());

        let deq_tile_group = |t: usize, base_ptr: SyncMutPtr<f32>| {
            // Iterate superblocks in the outer loop so each 2,304 B TileQ4K stays hot in L1D
            // while scattering its 16 rows into contiguous 256-float output slices.
            for b in 0..kb {
                let tile = &tiles[t * kb + b];
                for r in 0..TILE_N {
                    let row = t * TILE_N + r;
                    unsafe {
                        dequantize_tile_row_ptr(tile, r, base_ptr.add(row * k + b * QK_K));
                    }
                }
            }
        };

        if !should_parallelize(n_tiles * kb, 64) {
            for t in 0..n_tiles {
                deq_tile_group(t, ys_ptr);
            }
        } else {
            crate::utils::barrier_pool().execute_static(n_tiles, move |range| {
                let ys_ptr = ys_ptr;
                for t in range {
                    deq_tile_group(t, ys_ptr);
                }
            });
        }
        // SAFETY: every `(row, b)` slice of length `QK_K` in `0..n * k` was initialized above.
        unsafe { ys.set_len(elem_count) };
        Ok(crate::CpuStorage::F32(ys))
    }

    pub(crate) fn raw_data(&self) -> Vec<u8> {
        let kb = self.k / QK_K;
        let n_tiles = self.n / TILE_N;
        let tiles = self.tiles();
        let total_bytes = self.storage_size_in_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(total_bytes);
        let out_ptr = SyncMutPtr(out.as_mut_ptr());

        let unpack_group = |t: usize, base_ptr: SyncMutPtr<u8>| {
            for b in 0..kb {
                let tile = &tiles[t * kb + b];
                for r in 0..TILE_N {
                    let row = t * TILE_N + r;
                    let off = (row * kb + b) * Q4K_BLOCK_BYTES;
                    unsafe { unpack_tile_row_to_raw_ptr(tile, r, base_ptr.add(off)) };
                }
            }
        };

        if !should_parallelize(n_tiles * kb, 64) {
            for t in 0..n_tiles {
                unpack_group(t, out_ptr);
            }
        } else {
            crate::utils::barrier_pool().execute_static(n_tiles, move |range| {
                let out_ptr = out_ptr;
                for t in range {
                    unpack_group(t, out_ptr);
                }
            });
        }
        // SAFETY: every 144-byte GGUF block in `0..total_bytes` was written above.
        unsafe { out.set_len(total_bytes) };
        out
    }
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

mod kernels {
    use super::*;
    use core::arch::x86_64::*;

    // acc[m][16] f32 for up to MT activation rows against one 16-row weight tile
    pub(crate) const MAX_MT: usize = 4;

    #[inline(always)]
    unsafe fn bcast4(act: &[i8], off: usize) -> __m512i {
        _mm512_set1_epi32(std::ptr::read_unaligned(act.as_ptr().add(off) as *const i32))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn unpack_scales_mins_512(tile: &TileQ4K) -> ([__m512; 8], [__m512; 8]) {
        let d = _mm512_cvtph_ps(_mm256_loadu_si256(tile.d.as_ptr() as *const _));
        let dmin = _mm512_cvtph_ps(_mm256_loadu_si256(tile.dmin.as_ptr() as *const _));
        let m3f = _mm512_set1_epi32(0x3F);
        let m0f = _mm512_set1_epi32(0x0F);
        let m30 = _mm512_set1_epi32(0x30);
        let mut scales = [_mm512_setzero_ps(); 8];
        let mut mins = [_mm512_setzero_ps(); 8];
        for j in 0..4 {
            let s_lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(tile.scales[j].as_ptr() as *const _));
            let m_lo =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(tile.scales[j + 4].as_ptr() as *const _));
            let sm_hi =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(tile.scales[j + 8].as_ptr() as *const _));

            let sc0 = _mm512_and_si512(s_lo, m3f);
            let mn0 = _mm512_and_si512(m_lo, m3f);
            let sc4 = _mm512_or_si512(
                _mm512_and_si512(sm_hi, m0f),
                _mm512_and_si512(_mm512_srli_epi32(s_lo, 2), m30),
            );
            let mn4 = _mm512_or_si512(
                _mm512_srli_epi32(sm_hi, 4),
                _mm512_and_si512(_mm512_srli_epi32(m_lo, 2), m30),
            );

            scales[j] = _mm512_mul_ps(d, _mm512_cvtepi32_ps(sc0));
            mins[j] = _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(mn0));
            scales[j + 4] = _mm512_mul_ps(d, _mm512_cvtepi32_ps(sc4));
            mins[j + 4] = _mm512_mul_ps(dmin, _mm512_cvtepi32_ps(mn4));
        }
        (scales, mins)
    }

    // q4k: one superblock tile against `mt` q8k activation blocks. Subblocks are
    // processed in pairs with independent integer accumulators to break the dpbusd
    // latency chain when mt is small (decode gemv).
    #[inline]
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q4k_tile(tile: &TileQ4K, acts: &[&BlockQ8K], acc: &mut [[__m512; 1]]) {
        let (scales, mins) = unpack_scales_mins_512(tile);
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
                let scale = scales[sub];
                let min = mins[sub];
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
    #[inline]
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
    #[inline]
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
// Per-unit bodies live in #[target_feature] fns matching each tier's exact feature set
// so intrinsics inline under portable (-C target-cpu=generic) release builds.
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

#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_unit_256_avxvnni(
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
    let mut acc = [[_mm256_setzero_ps(); 2]; kernels::MAX_MT];
    for b in 0..kb {
        for (i, a) in act_refs.iter_mut().enumerate().take(mt) {
            *a = &lhs_q[(m0 + i) * kb + b];
        }
        match packed {
            PackedX86::Q4K(tiles) => {
                kernels256::q4k_tile_avxvnni(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q6K(tiles) => {
                kernels256::q6k_tile_avxvnni(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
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

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_unit_256_avx2(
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
    let mut acc = [[_mm256_setzero_ps(); 2]; kernels::MAX_MT];
    for b in 0..kb {
        for (i, a) in act_refs.iter_mut().enumerate().take(mt) {
            *a = &lhs_q[(m0 + i) * kb + b];
        }
        match packed {
            PackedX86::Q4K(tiles) => {
                kernels256::q4k_tile_avx2(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q6K(tiles) => {
                kernels256::q6k_tile_avx2(&tiles[nt * kb + b], &act_refs[..mt], &mut acc)
            }
            PackedX86::Q8_0(_) => unreachable!("select() excludes Q8_0 on pure AVX2"),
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
    let lv = level().expect("select() gated");
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let mt_step = kernels::MAX_MT;
    let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
    let m_units = m.div_ceil(mt_step);
    let total_units = n_tiles * m_units;
    crate::utils::barrier_pool().execute_chunked(total_units, move |range| {
        let dst_ptr = dst_ptr;
        for unit in range {
            let nt = unit / m_units;
            let m0 = (unit % m_units) * mt_step;
            let mt = (m - m0).min(mt_step);
            unsafe {
                match lv {
                    X86Level::Avx512Vnni => {
                        matmul_unit_512(packed, lhs_q, kb, nt, m0, mt, dst_ptr.0, n);
                    }
                    X86Level::AvxVnni => {
                        matmul_unit_256_avxvnni(packed, lhs_q, kb, nt, m0, mt, dst_ptr.0, n);
                    }
                    X86Level::Avx2 => {
                        matmul_unit_256_avx2(packed, lhs_q, kb, nt, m0, mt, dst_ptr.0, n);
                    }
                }
            }
        }
    });
}

pub(crate) fn pack(
    dtype: super::GgmlDType,
    storage: &dyn QuantizedType,
    n: usize,
    k: usize,
) -> PackedX86 {
    use super::GgmlDType as D;
    match dtype {
        D::Q4K => pack_q4k(storage, n, k),
        D::Q6K => pack_q6k(storage, n, k),
        D::Q8_0 => pack_q8_0(storage, n, k),
        _ => unreachable!("select() gates dtypes"),
    }
}

// Quantize lhs rows to BlockQ8K, parallelizing only when there are multiple rows.
pub(crate) fn quantize_lhs(lhs: &[f32], m: usize, k: usize) -> Vec<BlockQ8K> {
    const _: () = assert!(std::mem::size_of::<BlockQ8K>() == 4 + QK_K + (QK_K / 16) * 2);
    let kb = k / QK_K;
    if m == 1 {
        let mut out = vec![BlockQ8K::zeros(); kb];
        BlockQ8K::from_float(&lhs[..k], &mut out);
        return out;
    }
    let total = m * kb;
    let mut out: Vec<BlockQ8K> = Vec::with_capacity(total);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    crate::utils::barrier_pool().execute_chunked(m, move |range| {
        let out_ptr = out_ptr;
        for r in range {
            let row = &lhs[r * k..(r + 1) * k];
            let dst = unsafe {
                let row_ptr = out_ptr.add(r * kb);
                // Initialize backing bytes (BlockQ8K is POD with zero padding; all-zero is
                // BlockQ8K::zeros()) before forming `&mut [BlockQ8K]`.
                std::ptr::write_bytes(row_ptr, 0, kb);
                std::slice::from_raw_parts_mut(row_ptr, kb)
            };
            BlockQ8K::from_float(row, dst);
        }
    });
    // SAFETY: every row `0..m` initialized and quantized its `kb` blocks above.
    unsafe { out.set_len(total) };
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
    let kb = k / QK_K;
    let mt_step = kernels::MAX_MT;
    let m_units = m.div_ceil(mt_step);
    let mut metas: Vec<(usize, SyncMutPtr<f32>, usize)> = Vec::with_capacity(parts.len());
    let mut total = 0usize;
    for (i, (_p, n)) in parts.iter().enumerate() {
        metas.push((*n, SyncMutPtr(dsts[i].as_mut_ptr()), total));
        total += (n / TILE_N) * m_units;
    }
    let metas_ref = &metas;
    crate::utils::barrier_pool().execute_chunked(total, move |range| {
        for unit in range {
            let pi = metas_ref
                .iter()
                .rposition(|(_n, _d, off)| unit >= *off)
                .unwrap();
            let (n, dst_ptr, off) = metas_ref[pi];
            let local = unit - off;
            let nt = local / m_units;
            let m0 = (local % m_units) * mt_step;
            let mt = (m - m0).min(mt_step);
            unsafe {
                matmul_unit_512(parts[pi].0, lhs_q, kb, nt, m0, mt, dst_ptr.0, n);
            }
        }
    });
}

// AMX-int8 path for large-m (prefill) q4k matmuls: reads compact 1.00x `TileQ4K` directly
// from memory and unpacks 4-bit nibbles to i8 per 32-weight subblock into 1 KiB of
// thread-local stack L1D across an M-strip (up to 128 rows), amortizing weight unpacking
// up to 4x and avoiding a separate 2.22x `TileQ4KAmx` heap allocation.
pub(crate) fn amx_available() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        // forced downlevel testing must exercise the 256-bit paths end to end
        if level() != Some(X86Level::Avx512Vnni) {
            return false;
        }
        // is_x86_feature_detected!("amx-int8") is unstable; read CPUID leaf 7 directly
        // SAFETY: CPUID is available on every x86_64 CPU, and leaf 7 only
        // reads feature flags. `__cpuid_count` is an `unsafe fn` before
        // Rust 1.94 and safe from 1.94, hence the `allow`.
        #[allow(unused_unsafe)]
        let info = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
        let has_amx = info.edx & (1 << 25) != 0 && info.edx & (1 << 24) != 0;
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

/// Pre-packed 16-row x 256-col activation superblock for AMX: stores contiguous per-row
/// `d`, pre-multiplied `d * bsum` per 32-element subblock, and 16x32 `i8` AMX `A`-tiles.
/// Size is 4,672 B (73 x 64 B cache lines; 73 is coprime to 64 L1D sets, preventing 4K aliasing).
#[repr(C, align(64))]
pub(crate) struct AmxActBlock {
    d: [f32; 16],
    dbsum: [[f32; 16]; 8],
    qs: [[i8; 16 * 32]; 8],
}

const _: () = assert!(std::mem::size_of::<AmxActBlock>() == 4672);

unsafe fn pack_amx_act_block_into(
    lhs_q: &[BlockQ8K],
    kb: usize,
    m: usize,
    mb16: usize,
    b: usize,
    dst: *mut AmxActBlock,
) {
    let m0 = mb16 * 16;
    let mt = (m - m0).min(16);
    let d_ptr = std::ptr::addr_of_mut!((*dst).d) as *mut f32;
    let dbsum_ptr = std::ptr::addr_of_mut!((*dst).dbsum) as *mut f32;
    let qs_ptr = std::ptr::addr_of_mut!((*dst).qs) as *mut i8;
    for r in 0..mt {
        let blk = &lhs_q[(m0 + r) * kb + b];
        let dall = blk.d;
        *d_ptr.add(r) = dall;
        for sub in 0..8 {
            let bsum = (blk.bsums[sub * 2] as i32 + blk.bsums[sub * 2 + 1] as i32) as f32;
            *dbsum_ptr.add(sub * 16 + r) = dall * bsum;
            std::ptr::copy_nonoverlapping(
                blk.qs.as_ptr().add(sub * 32),
                qs_ptr.add((sub * 16 + r) * 32),
                32,
            );
        }
    }
    if mt < 16 {
        for r in mt..16 {
            *d_ptr.add(r) = 0.0;
        }
        for sub in 0..8 {
            for r in mt..16 {
                *dbsum_ptr.add(sub * 16 + r) = 0.0;
            }
            std::ptr::write_bytes(qs_ptr.add((sub * 16 + mt) * 32), 0, (16 - mt) * 32);
        }
    }
}

/// Packs `BlockQ8K` activations into `[kb][m16_blocks]` order so all `m16` blocks of an
/// M-strip at superblock `b` sit contiguously in L1D/L2.
pub(crate) fn pack_amx_lhs(lhs_q: &[BlockQ8K], m: usize, k: usize) -> Vec<AmxActBlock> {
    let kb = k / QK_K;
    let m16_blocks = m.div_ceil(16);
    let total = kb * m16_blocks;
    let mut out: Vec<AmxActBlock> = Vec::with_capacity(total);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    if !should_parallelize(total, 16) {
        for idx in 0..total {
            let b = idx / m16_blocks;
            let mb16 = idx % m16_blocks;
            unsafe { pack_amx_act_block_into(lhs_q, kb, m, mb16, b, out_ptr.add(idx)) };
        }
    } else {
        crate::utils::barrier_pool().execute_static(total, move |range| {
            let out_ptr = out_ptr;
            for idx in range {
                let b = idx / m16_blocks;
                let mb16 = idx % m16_blocks;
                unsafe { pack_amx_act_block_into(lhs_q, kb, m, mb16, b, out_ptr.add(idx)) };
            }
        });
    }
    // SAFETY: every `AmxActBlock` in `0..total` was fully initialized above.
    unsafe { out.set_len(total) };
    out
}

mod amx {
    use super::*;
    use core::arch::x86_64::*;

    // Caps `q4k_strip` stack frame at ~23 KiB (AlignedFacc 16 KiB + AlignedCScratch 4 KiB +
    // SubBlockAmxQs 1 KiB + unpacked scales/mins 2 KiB), safe on 128 KiB musl/worker stacks.
    pub(super) const MAX_STRIP_M16: usize = 8;
    const MAX_STRIP_ROWS: usize = MAX_STRIP_M16 * 16;

    #[repr(C, align(64))]
    struct SubBlockAmxQs([u8; 8 * 64]);

    #[repr(C, align(64))]
    struct AlignedCScratch([i32; 4 * 16 * 16]);

    #[repr(C, align(64))]
    struct AlignedFacc([[f32; 32]; MAX_STRIP_ROWS]);

    // Unpack one 32-weight subblock (256 B of 4-bit nibbles -> 512 B of i8 AMX B-tile)
    // directly into L1D right before TMUL consumes it, keeping stack scratch to 1 KiB.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn unpack_amx_sub_qs(src_qs: &[u8; QK_K / 8 * TILE_N * 4], sub: usize, dst: *mut u8) {
        let mask = _mm512_set1_epi8(0x0F);
        let base = sub * 4 * 64;
        for g4 in 0..4 {
            let w = _mm512_loadu_si512(src_qs.as_ptr().add(base + g4 * 64) as *const _);
            let lo = _mm512_and_si512(w, mask);
            let hi = _mm512_and_si512(_mm512_srli_epi16(w, 4), mask);
            _mm512_store_si512(dst.add((2 * g4) * 64) as *mut _, lo);
            _mm512_store_si512(dst.add((2 * g4 + 1) * 64) as *mut _, hi);
        }
    }

    #[repr(C, align(64))]
    struct TileCfg {
        palette: u8,
        start_row: u8,
        _rsvd: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    // tmm0-3: C (16x16 i32); tmm4-5: A (16x32 i8); tmm6-7: B (8x64 i8).
    // Reloaded at the start of each worker closure per AMX dispatch so external libraries
    // issuing `tilerelease` between Candle calls cannot leave stale tile state.
    #[inline]
    pub(super) unsafe fn configure() {
        let mut cfg = TileCfg {
            palette: 1,
            start_row: 0,
            _rsvd: [0; 14],
            colsb: [0; 16],
            rows: [0; 16],
        };
        const _: () = assert!(std::mem::size_of::<TileCfg>() == 64);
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

    // Computes an entire M-strip (`1..=8` blocks of 16 M-rows, up to 128 rows) against one
    // `(nt0, nt0 + 1)` 32-column weight tile-pair over the full K dimension, unpacking each
    // weight tile's scales/mins and 4-bit nibbles ONCE across the whole M-strip while pacing
    // software prefetches for superblock `b + 1` across the 8 TMUL subblocks.
    #[target_feature(enable = "avx512f,avx512bw")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn q4k_strip(
        tiles: &[TileQ4K],
        nt0: usize,
        n_tiles: usize,
        kb: usize,
        a_blocks: &[AmxActBlock],
        m16_blocks: usize,
        mb16_start: usize,
        strip_m16: usize,
        strip_rows: usize,
        dst: *mut f32,
        n: usize,
    ) {
        debug_assert!((1..=MAX_STRIP_M16).contains(&strip_m16));
        debug_assert!(strip_rows <= strip_m16 * 16 && strip_rows <= MAX_STRIP_ROWS);

        let two_n = nt0 + 1 < n_tiles;
        let mut c_scratch = std::mem::MaybeUninit::<AlignedCScratch>::uninit();
        let c_ptr = c_scratch.as_mut_ptr() as *mut i32;
        let mut b0_sub = std::mem::MaybeUninit::<SubBlockAmxQs>::uninit();
        let mut b1_sub = std::mem::MaybeUninit::<SubBlockAmxQs>::uninit();
        let b0_ptr = b0_sub.as_mut_ptr() as *mut u8;
        let b1_ptr = b1_sub.as_mut_ptr() as *mut u8;
        let mut facc = std::mem::MaybeUninit::<AlignedFacc>::uninit();
        let facc_ptr = facc.as_mut_ptr() as *mut f32;
        std::ptr::write_bytes(facc_ptr, 0, strip_rows * 32);

        for b in 0..kb {
            let t0 = &tiles[nt0 * kb + b];
            let t1 = &tiles[(nt0 + two_n as usize) * kb + b];
            let next_t0 = if b + 1 < kb {
                Some(tiles.as_ptr().add(nt0 * kb + b + 1) as *const i8)
            } else {
                None
            };
            let next_t1 = if two_n && b + 1 < kb {
                Some(tiles.as_ptr().add((nt0 + 1) * kb + b + 1) as *const i8)
            } else {
                None
            };
            if let Some(p0) = next_t0 {
                for cl in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(p0.add(cl * 64));
                }
            }
            if let Some(p1) = next_t1 {
                for cl in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(p1.add(cl * 64));
                }
            }

            let (scales0, mins0) = kernels::unpack_scales_mins_512(t0);
            let (scales1, mins1) = if two_n {
                kernels::unpack_scales_mins_512(t1)
            } else {
                (scales0, mins0)
            };
            let act_strip = &a_blocks[b * m16_blocks + mb16_start..][..strip_m16];

            for sub in 0..8 {
                if let Some(p0) = next_t0 {
                    let base = 256 + sub * 256;
                    for cl in 0..4 {
                        _mm_prefetch::<_MM_HINT_T0>(p0.add(base + cl * 64));
                    }
                }
                if let Some(p1) = next_t1 {
                    let base = 256 + sub * 256;
                    for cl in 0..4 {
                        _mm_prefetch::<_MM_HINT_T0>(p1.add(base + cl * 64));
                    }
                }

                unpack_amx_sub_qs(&t0.qs, sub, b0_ptr);
                if two_n {
                    unpack_amx_sub_qs(&t1.qs, sub, b1_ptr);
                }

                let mut idx = 0usize;
                while idx < strip_m16 {
                    let row_base = idx * 16;
                    if idx + 1 < strip_m16 {
                        let ab0 = &act_strip[idx];
                        let ab1 = &act_strip[idx + 1];
                        let a0 = ab0.qs[sub].as_ptr();
                        let a1 = ab1.qs[sub].as_ptr();
                        if two_n {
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
                                b0 = in(reg) b0_ptr,
                                b1 = in(reg) b1_ptr,
                                c = in(reg) c_ptr,
                                sa = in(reg) 32usize,
                                sb = in(reg) 64usize,
                                sc = in(reg) 64usize,
                                options(nostack)
                            );
                        } else {
                            core::arch::asm!(
                                "tilezero tmm0",
                                "tilezero tmm2",
                                "tileloadd tmm4, [{a0} + {sa}*1]",
                                "tileloadd tmm6, [{b0} + {sb}*1]",
                                "tdpbssd tmm0, tmm4, tmm6",
                                "tileloadd tmm5, [{a1} + {sa}*1]",
                                "tdpbssd tmm2, tmm5, tmm6",
                                "tilestored [{c} + {sc}*1], tmm0",
                                "tilestored [{c} + {sc}*1 + 2048], tmm2",
                                a0 = in(reg) a0,
                                a1 = in(reg) a1,
                                b0 = in(reg) b0_ptr,
                                c = in(reg) c_ptr,
                                sa = in(reg) 32usize,
                                sb = in(reg) 64usize,
                                sc = in(reg) 64usize,
                                options(nostack)
                            );
                        }
                        for half in 0..2 {
                            let ab = if half == 0 { ab0 } else { ab1 };
                            let r0 = row_base + half * 16;
                            let rows = strip_rows.saturating_sub(r0).min(16);
                            if rows == 0 {
                                continue;
                            }
                            for ntl in 0..1 + two_n as usize {
                                let scale = if ntl == 0 { scales0[sub] } else { scales1[sub] };
                                let min = if ntl == 0 { mins0[sub] } else { mins1[sub] };
                                let cbase = (half * 2 + ntl) * 256;
                                for mi in 0..rows {
                                    let dall = ab.d[mi];
                                    let dbsum = ab.dbsum[sub][mi];
                                    let ci =
                                        _mm512_load_si512(c_ptr.add(cbase + mi * 16) as *const _);
                                    let cf = _mm512_cvtepi32_ps(ci);
                                    let fo = (r0 + mi) * 32 + ntl * 16;
                                    let f = _mm512_load_ps(facc_ptr.add(fo));
                                    let f = _mm512_fmadd_ps(
                                        cf,
                                        _mm512_mul_ps(scale, _mm512_set1_ps(dall)),
                                        f,
                                    );
                                    let f = _mm512_fnmadd_ps(min, _mm512_set1_ps(dbsum), f);
                                    _mm512_store_ps(facc_ptr.add(fo), f);
                                }
                            }
                        }
                        idx += 2;
                    } else {
                        let ab0 = &act_strip[idx];
                        let a0 = ab0.qs[sub].as_ptr();
                        if two_n {
                            core::arch::asm!(
                                "tilezero tmm0",
                                "tilezero tmm1",
                                "tileloadd tmm4, [{a0} + {sa}*1]",
                                "tileloadd tmm6, [{b0} + {sb}*1]",
                                "tdpbssd tmm0, tmm4, tmm6",
                                "tileloadd tmm7, [{b1} + {sb}*1]",
                                "tdpbssd tmm1, tmm4, tmm7",
                                "tilestored [{c} + {sc}*1], tmm0",
                                "tilestored [{c} + {sc}*1 + 1024], tmm1",
                                a0 = in(reg) a0,
                                b0 = in(reg) b0_ptr,
                                b1 = in(reg) b1_ptr,
                                c = in(reg) c_ptr,
                                sa = in(reg) 32usize,
                                sb = in(reg) 64usize,
                                sc = in(reg) 64usize,
                                options(nostack)
                            );
                        } else {
                            core::arch::asm!(
                                "tilezero tmm0",
                                "tileloadd tmm4, [{a0} + {sa}*1]",
                                "tileloadd tmm6, [{b0} + {sb}*1]",
                                "tdpbssd tmm0, tmm4, tmm6",
                                "tilestored [{c} + {sc}*1], tmm0",
                                a0 = in(reg) a0,
                                b0 = in(reg) b0_ptr,
                                c = in(reg) c_ptr,
                                sa = in(reg) 32usize,
                                sb = in(reg) 64usize,
                                sc = in(reg) 64usize,
                                options(nostack)
                            );
                        }
                        let rows = strip_rows.saturating_sub(row_base).min(16);
                        for ntl in 0..1 + two_n as usize {
                            let scale = if ntl == 0 { scales0[sub] } else { scales1[sub] };
                            let min = if ntl == 0 { mins0[sub] } else { mins1[sub] };
                            let cbase = ntl * 256;
                            for mi in 0..rows {
                                let dall = ab0.d[mi];
                                let dbsum = ab0.dbsum[sub][mi];
                                let ci = _mm512_load_si512(c_ptr.add(cbase + mi * 16) as *const _);
                                let cf = _mm512_cvtepi32_ps(ci);
                                let fo = (row_base + mi) * 32 + ntl * 16;
                                let f = _mm512_load_ps(facc_ptr.add(fo));
                                let f = _mm512_fmadd_ps(
                                    cf,
                                    _mm512_mul_ps(scale, _mm512_set1_ps(dall)),
                                    f,
                                );
                                let f = _mm512_fnmadd_ps(min, _mm512_set1_ps(dbsum), f);
                                _mm512_store_ps(facc_ptr.add(fo), f);
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }

        let n_cols = 16 * (1 + two_n as usize);
        for mi in 0..strip_rows {
            std::ptr::copy_nonoverlapping(
                facc_ptr.add(mi * 32),
                dst.add(mi * n + nt0 * TILE_N),
                n_cols,
            );
        }
    }
}

#[inline]
fn choose_amx_strip_cap_m16(total_n_pairs: usize, m16_blocks: usize) -> usize {
    let n_threads = crate::utils::barrier_pool().n_workers() + 1;
    if total_n_pairs * m16_blocks.div_ceil(amx::MAX_STRIP_M16) >= n_threads * 4 {
        amx::MAX_STRIP_M16
    } else if total_n_pairs * m16_blocks.div_ceil(4) >= n_threads * 4 {
        4
    } else {
        2
    }
}

// AMX matmul: m >= 16, q4k only.
// Activations are pre-packed into `[kb][m16_blocks]` `AmxActBlock` tiles once up front, then
// work is split in 2D over `(m_strip, n_pair)` units where each strip fuses up to 8 `m16`
// blocks (128 rows = ~584 KiB at k = 4096, resident in private L2) so every weight tile-pair
// is unpacked only once across up to 128 M-rows while keeping all cores saturated.
pub(crate) fn matmul_amx_q4k(
    tiles: &[TileQ4K],
    lhs_q: &[BlockQ8K],
    m: usize,
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    let kb = k / QK_K;
    let n_tiles = n / TILE_N;
    let n_pairs = n_tiles.div_ceil(2);
    let m16_blocks = m.div_ceil(16);
    let a_blocks = pack_amx_lhs(lhs_q, m, k);

    let strip_cap_m16 = choose_amx_strip_cap_m16(n_pairs, m16_blocks);
    let m_strips = m16_blocks.div_ceil(strip_cap_m16);
    let total_units = m_strips * n_pairs;

    let a_ref = &a_blocks;
    let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
    crate::utils::barrier_pool().execute_chunked(total_units, move |range| {
        let dst_ptr = dst_ptr;
        unsafe { amx::configure() };
        for unit in range {
            let strip = unit / n_pairs;
            let nt = (unit % n_pairs) * 2;
            let mb16_start = strip * strip_cap_m16;
            let strip_m16 = (m16_blocks - mb16_start).min(strip_cap_m16);
            let m0 = mb16_start * 16;
            let strip_rows = (m - m0).min(strip_m16 * 16);
            unsafe {
                amx::q4k_strip(
                    tiles,
                    nt,
                    n_tiles,
                    kb,
                    a_ref,
                    m16_blocks,
                    mb16_start,
                    strip_m16,
                    strip_rows,
                    dst_ptr.add(m0 * n),
                    n,
                );
            }
        }
    });
}

/// Fused multi-projection AMX matmul (`m >= 16`, Q4_K): shares a single `AmxActBlock`
/// packing and a single barrier-pool region across all projections sharing `lhs` (qkv, gate/up).
pub(crate) fn matmul_amx_q4k_fused(
    parts: &[(&[TileQ4K], usize)],
    a_blocks: &[AmxActBlock],
    m: usize,
    k: usize,
    dsts: &mut [Vec<f32>],
) {
    let kb = k / QK_K;
    let m16_blocks = m.div_ceil(16);
    let total_n_pairs: usize = parts.iter().map(|(_, n)| (*n / TILE_N).div_ceil(2)).sum();
    let strip_cap_m16 = choose_amx_strip_cap_m16(total_n_pairs, m16_blocks);
    let m_strips = m16_blocks.div_ceil(strip_cap_m16);

    // (n, n_tiles, n_pairs, dst_ptr, pair_offset)
    let mut metas: Vec<(usize, usize, usize, SyncMutPtr<f32>, usize)> =
        Vec::with_capacity(parts.len());
    let mut pair_off = 0usize;
    for (i, (_tiles, n)) in parts.iter().enumerate() {
        let n_tiles = *n / TILE_N;
        let n_pairs = n_tiles.div_ceil(2);
        metas.push((
            *n,
            n_tiles,
            n_pairs,
            SyncMutPtr(dsts[i].as_mut_ptr()),
            pair_off,
        ));
        pair_off += n_pairs;
    }
    let total_units = m_strips * total_n_pairs;
    let metas_ref = &metas;
    crate::utils::barrier_pool().execute_chunked(total_units, move |range| {
        unsafe { amx::configure() };
        for unit in range {
            let strip = unit / total_n_pairs;
            let global_pair = unit % total_n_pairs;
            let pi = metas_ref
                .iter()
                .rposition(|(_, _, _, _, off)| global_pair >= *off)
                .unwrap();
            let (n, n_tiles, _n_pairs, dst_ptr, off) = metas_ref[pi];
            let nt = (global_pair - off) * 2;
            let mb16_start = strip * strip_cap_m16;
            let strip_m16 = (m16_blocks - mb16_start).min(strip_cap_m16);
            let m0 = mb16_start * 16;
            let strip_rows = (m - m0).min(strip_m16 * 16);
            unsafe {
                amx::q4k_strip(
                    parts[pi].0,
                    nt,
                    n_tiles,
                    kb,
                    a_blocks,
                    m16_blocks,
                    mb16_start,
                    strip_m16,
                    strip_rows,
                    dst_ptr.add(m0 * n),
                    n,
                );
            }
        }
    });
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
            && is_x86_feature_detected!("avx512bw")
        {
            return Some(X86Level::Avx512Vnni);
        }
        if !force_avx2
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avxvnni")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return Some(X86Level::AvxVnni);
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return Some(X86Level::Avx2);
        }
        None
    })
}

mod kernels256 {
    use super::kernels::MAX_MT;
    use super::*;
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bcast4_256(act: &[i8], off: usize) -> __m256i {
        _mm256_set1_epi32(std::ptr::read_unaligned(act.as_ptr().add(off) as *const i32))
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dp_vnni(acc: __m256i, w_u8: __m256i, a_i8: __m256i) -> __m256i {
        _mm256_dpbusd_avx_epi32(acc, w_u8, a_i8)
    }

    // dpbusd stand-in for pure AVX2: maddubs (u8 x i8 -> i16 pairs) then madd against ones.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dp_avx2(acc: __m256i, w_u8: __m256i, a_i8: __m256i) -> __m256i {
        let prod16 = _mm256_maddubs_epi16(w_u8, a_i8);
        _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, _mm256_set1_epi16(1)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack_scales_mins_256(tile: &TileQ4K) -> ([[__m256; 2]; 8], [[__m256; 2]; 8]) {
        let m3f = _mm256_set1_epi32(0x3F);
        let m0f = _mm256_set1_epi32(0x0F);
        let m30 = _mm256_set1_epi32(0x30);
        let mut scales = [[_mm256_setzero_ps(); 2]; 8];
        let mut mins = [[_mm256_setzero_ps(); 2]; 8];
        for h in 0..2 {
            let d = _mm256_cvtph_ps(_mm_loadu_si128(tile.d.as_ptr().add(h * 8) as *const _));
            let dmin = _mm256_cvtph_ps(_mm_loadu_si128(tile.dmin.as_ptr().add(h * 8) as *const _));
            for j in 0..4 {
                let s_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    tile.scales[j].as_ptr().add(h * 8) as *const _,
                ));
                let m_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    tile.scales[j + 4].as_ptr().add(h * 8) as *const _,
                ));
                let sm_hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    tile.scales[j + 8].as_ptr().add(h * 8) as *const _,
                ));

                let sc0 = _mm256_and_si256(s_lo, m3f);
                let mn0 = _mm256_and_si256(m_lo, m3f);
                let sc4 = _mm256_or_si256(
                    _mm256_and_si256(sm_hi, m0f),
                    _mm256_and_si256(_mm256_srli_epi32(s_lo, 2), m30),
                );
                let mn4 = _mm256_or_si256(
                    _mm256_srli_epi32(sm_hi, 4),
                    _mm256_and_si256(_mm256_srli_epi32(m_lo, 2), m30),
                );

                scales[j][h] = _mm256_mul_ps(d, _mm256_cvtepi32_ps(sc0));
                mins[j][h] = _mm256_mul_ps(dmin, _mm256_cvtepi32_ps(mn0));
                scales[j + 4][h] = _mm256_mul_ps(d, _mm256_cvtepi32_ps(sc4));
                mins[j + 4][h] = _mm256_mul_ps(dmin, _mm256_cvtepi32_ps(mn4));
            }
        }
        (scales, mins)
    }

    macro_rules! q4k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ4K,
                acts: &[&BlockQ8K],
                acc: &mut [[__m256; 2]],
            ) {
                let (scales, mins) = unpack_scales_mins_256(tile);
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
                        let scale = scales[sub][h];
                        let min = mins[sub][h];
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
    q4k_tile_256!(q4k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma,f16c");
    q4k_tile_256!(q4k_tile_avx2, dp_avx2, "avx2,fma,f16c");

    macro_rules! q6k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[inline]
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
    #[inline]
    #[target_feature(enable = "avx2,avxvnni,fma,f16c")]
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
