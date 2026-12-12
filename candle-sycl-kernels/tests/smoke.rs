// Requires a real Intel GPU + oneAPI. Run inside the `candle-sycl-dev` container.
use candle_sycl_kernels::*;

fn bytes_of<T: Copy>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}
fn bytes_of_mut<T: Copy>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[test]
fn device_opens() {
    let q = Queue::new(0).unwrap();
    let info = q.device_info().unwrap();
    println!(
        "{} | {} CU | {:.1} GB | integrated={} fp16={}",
        info.name,
        info.max_compute_units,
        info.global_mem_bytes as f64 / 1e9,
        info.is_integrated,
        info.supports_fp16
    );
    assert!(info.max_compute_units > 0);
}

#[test]
fn roundtrip_and_affine() {
    let q = Queue::new(0).unwrap();
    let host: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let buf = DeviceBuffer::alloc(&q, host.len() * 4).unwrap();
    buf.copy_from_host(bytes_of(&host)).unwrap();

    let out = DeviceBuffer::alloc(&q, host.len() * 4).unwrap();
    affine(
        &q,
        SyclDType::F32,
        &Layout::dense(),
        &buf,
        &out,
        host.len(),
        3.0,
        1.0,
    )
    .unwrap();

    let mut got = vec![0f32; 16];
    out.copy_to_host(bytes_of_mut(&mut got)).unwrap();
    for (i, v) in got.iter().enumerate() {
        assert_eq!(*v, i as f32 * 3.0 + 1.0, "idx {i}");
    }
}

#[test]
fn unary_exp_and_binary_add() {
    let q = Queue::new(0).unwrap();
    let a: Vec<f32> = vec![0.0, 1.0, 2.0];
    let b: Vec<f32> = vec![10.0, 20.0, 30.0];
    let da = DeviceBuffer::alloc(&q, 12).unwrap();
    let db = DeviceBuffer::alloc(&q, 12).unwrap();
    let dc = DeviceBuffer::alloc(&q, 12).unwrap();
    da.copy_from_host(bytes_of(&a)).unwrap();
    db.copy_from_host(bytes_of(&b)).unwrap();

    binary(
        &q,
        BinaryOp::Add,
        SyclDType::F32,
        &Layout::dense(),
        &da,
        &Layout::dense(),
        &db,
        &dc,
        3,
    )
    .unwrap();
    let mut c = vec![0f32; 3];
    dc.copy_to_host(bytes_of_mut(&mut c)).unwrap();
    assert_eq!(c, vec![10.0, 21.0, 32.0]);

    unary(
        &q,
        UnaryOp::Exp,
        SyclDType::F32,
        &Layout::dense(),
        &da,
        &dc,
        3,
    )
    .unwrap();
    dc.copy_to_host(bytes_of_mut(&mut c)).unwrap();
    assert!((c[0] - 1.0).abs() < 1e-5 && (c[1] - std::f32::consts::E).abs() < 1e-4);
}

#[test]
fn gemm_f32_identity() {
    let q = Queue::new(0).unwrap();
    // 2x3 @ 3x2 = 2x2, row-major, all ones -> each entry = 3
    let a = vec![1f32; 6];
    let b = vec![1f32; 6];
    let da = DeviceBuffer::alloc(&q, 24).unwrap();
    let db = DeviceBuffer::alloc(&q, 24).unwrap();
    let dc = DeviceBuffer::alloc(&q, 16).unwrap();
    da.copy_from_host(bytes_of(&a)).unwrap();
    db.copy_from_host(bytes_of(&b)).unwrap();
    gemm(
        &q,
        SyclDType::F32,
        false,
        false,
        2,
        2,
        3,
        1.0,
        0.0,
        &da,
        &db,
        &dc,
        1,
        0,
        0,
        0,
        0,
        0,
    )
    .unwrap();
    let mut c = vec![0f32; 4];
    dc.copy_to_host(bytes_of_mut(&mut c)).unwrap();
    assert_eq!(c, vec![3.0, 3.0, 3.0, 3.0]);
}

#[test]
fn batched_gemm_matches_loop() {
    let q = Queue::new(0).unwrap();
    let (batch, m, n, kk) = (4usize, 3usize, 2usize, 5usize);
    let mut a = vec![0f32; batch * m * kk];
    let mut b = vec![0f32; batch * kk * n];
    for (i, x) in a.iter_mut().enumerate() {
        *x = (i % 7) as f32 - 3.0;
    }
    for (i, x) in b.iter_mut().enumerate() {
        *x = (i % 5) as f32 - 2.0;
    }
    let da = DeviceBuffer::alloc(&q, a.len() * 4).unwrap();
    let db = DeviceBuffer::alloc(&q, b.len() * 4).unwrap();
    let dc = DeviceBuffer::alloc(&q, batch * m * n * 4).unwrap();
    da.copy_from_host(bytes_of(&a)).unwrap();
    db.copy_from_host(bytes_of(&b)).unwrap();
    gemm(
        &q,
        SyclDType::F32,
        false,
        false,
        m as i64,
        n as i64,
        kk as i64,
        1.0,
        0.0,
        &da,
        &db,
        &dc,
        batch as i64,
        (m * kk) as i64,
        (kk * n) as i64,
        (m * n) as i64,
        0,
        0,
    )
    .unwrap();
    let mut c = vec![0f32; batch * m * n];
    dc.copy_to_host(bytes_of_mut(&mut c)).unwrap();
    // reference
    for bi in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0f32;
                for p in 0..kk {
                    acc += a[bi * m * kk + i * kk + p] * b[bi * kk * n + p * n + j];
                }
                let got = c[bi * m * n + i * n + j];
                assert!(
                    (got - acc).abs() < 1e-3,
                    "b{bi} [{i},{j}]: got {got} want {acc}"
                );
            }
        }
    }
}

#[test]
fn alloc_cost() {
    let q = Queue::new(0).unwrap();
    let sz = 4096 * 4096 * 4;
    // warmup
    for _ in 0..3 {
        let _b = DeviceBuffer::alloc(&q, sz).unwrap();
    }
    let t = std::time::Instant::now();
    for _ in 0..50 {
        let _b = DeviceBuffer::alloc(&q, sz).unwrap();
    }
    println!(
        "malloc_device+free (64MB): {:.3} ms/iter",
        t.elapsed().as_secs_f64() * 1e3 / 50.0
    );

    let t = std::time::Instant::now();
    for _ in 0..50 {
        let _b = DeviceBuffer::alloc(&q, 16 * 1024).unwrap();
    }
    println!(
        "malloc_device+free (16KB): {:.3} ms/iter",
        t.elapsed().as_secs_f64() * 1e3 / 50.0
    );
}

#[test]
fn mmvq_speed() {
    let q = Queue::new(0).unwrap();
    let (n, k, m) = (4096usize, 4096usize, 1usize);
    let nblk = k / 32;
    let wbytes = n * nblk * 18; // q4_0 block = 18 bytes
    let w = DeviceBuffer::alloc(&q, wbytes).unwrap();
    let act = DeviceBuffer::alloc(&q, m * k * 4).unwrap();
    let out = DeviceBuffer::alloc(&q, m * n * 4).unwrap();
    w.copy_from_host(&vec![1u8; wbytes]).unwrap();
    act.copy_from_host(bytes_of(&vec![1f32; m * k])).unwrap();
    for _ in 0..3 {
        mmvq(&q, GgmlDType::Q4_0, &w, &act, &out, n, k, m).unwrap();
    }
    let t = std::time::Instant::now();
    for _ in 0..100 {
        mmvq(&q, GgmlDType::Q4_0, &w, &act, &out, n, k, m).unwrap();
    }
    let ms = t.elapsed().as_secs_f64() * 1e3 / 100.0;
    println!(
        "mmvq q4_0 4096x4096 m=1: {ms:.3} ms  ({:.1} GB/s)",
        wbytes as f64 / (ms * 1e-3) / 1e9
    );
}

#[test]
fn kernel_launch_overhead() {
    let q = Queue::new(0).unwrap();
    let n = 1024usize;
    let a = DeviceBuffer::alloc(&q, n * 4).unwrap();
    let b = DeviceBuffer::alloc(&q, n * 4).unwrap();
    a.copy_from_host(bytes_of(&vec![1f32; n])).unwrap();
    // warmup
    for _ in 0..20 {
        affine(&q, SyclDType::F32, &Layout::dense(), &a, &b, n, 2.0, 1.0).unwrap();
    }
    q.synchronize().unwrap();
    let t = std::time::Instant::now();
    let iters = 2000;
    for _ in 0..iters {
        affine(&q, SyclDType::F32, &Layout::dense(), &a, &b, n, 2.0, 1.0).unwrap();
    }
    q.synchronize().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("affine(1024) enqueue: {us:.1} us/iter (no per-op sync)");

    // with an alloc each iter (simulating the op dispatch)
    let t = std::time::Instant::now();
    for _ in 0..iters {
        let out = DeviceBuffer::alloc(&q, n * 4).unwrap();
        affine(&q, SyclDType::F32, &Layout::dense(), &a, &out, n, 2.0, 1.0).unwrap();
    }
    q.synchronize().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("affine(1024) + pooled alloc: {us:.1} us/iter");

    // with a sync each iter (simulating the OLD behaviour)
    let t = std::time::Instant::now();
    for _ in 0..500 {
        affine(&q, SyclDType::F32, &Layout::dense(), &a, &b, n, 2.0, 1.0).unwrap();
        q.synchronize().unwrap();
    }
    let us = t.elapsed().as_secs_f64() * 1e6 / 500.0;
    println!("affine(1024) + sync each: {us:.1} us/iter");
}

#[test]
fn tiny_gemm_overhead() {
    let q = Queue::new(0).unwrap();
    // decode attention shapes
    let da = DeviceBuffer::alloc(&q, 128 * 4).unwrap();
    let db = DeviceBuffer::alloc(&q, 128 * 64 * 4).unwrap();
    let dc = DeviceBuffer::alloc(&q, 64 * 4).unwrap();
    da.copy_from_host(bytes_of(&vec![1f32; 128])).unwrap();
    db.copy_from_host(bytes_of(&vec![1f32; 128 * 64])).unwrap();
    for _ in 0..5 {
        gemm(
            &q,
            SyclDType::F32,
            false,
            false,
            1,
            64,
            128,
            1.0,
            0.0,
            &da,
            &db,
            &dc,
            1,
            0,
            0,
            0,
            0,
            0,
        )
        .unwrap();
    }
    q.synchronize().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..1000 {
        gemm(
            &q,
            SyclDType::F32,
            false,
            false,
            1,
            64,
            128,
            1.0,
            0.0,
            &da,
            &db,
            &dc,
            1,
            0,
            0,
            0,
            0,
            0,
        )
        .unwrap();
    }
    let enq = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    q.synchronize().unwrap();
    let tot = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!("tiny gemm(1x64x128): enqueue {enq:.1}us  total {tot:.1}us");

    // mmvq decode shape (qwen 0.6b q_proj ~ 2048x1024 q4k)
    let nblk = 1024 / 256;
    let w = DeviceBuffer::alloc(&q, 2048 * nblk * 144).unwrap();
    let act = DeviceBuffer::alloc(&q, 1024 * 4).unwrap();
    let o = DeviceBuffer::alloc(&q, 2048 * 4).unwrap();
    w.copy_from_host(&vec![0u8; 2048 * nblk * 144]).unwrap();
    act.copy_from_host(bytes_of(&vec![1f32; 1024])).unwrap();
    for _ in 0..5 {
        mmvq(&q, GgmlDType::Q4K, &w, &act, &o, 2048, 1024, 1).unwrap();
    }
    q.synchronize().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..1000 {
        mmvq(&q, GgmlDType::Q4K, &w, &act, &o, 2048, 1024, 1).unwrap();
    }
    let enq = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    q.synchronize().unwrap();
    let tot = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!("mmvq q4k 2048x1024 m=1: enqueue {enq:.1}us  total {tot:.1}us");
}

/// Q8_0 blocks in the device layout: all quants, then all scales (see
/// `Blocks` in quant_blocks.hpp).
fn q8_0_device_layout(gguf: &[u8]) -> Vec<u8> {
    let n = gguf.len() / 34;
    let mut out = vec![0u8; gguf.len()];
    for (i, blk) in gguf.chunks_exact(34).enumerate() {
        out[32 * n + 2 * i..32 * n + 2 * i + 2].copy_from_slice(&blk[..2]);
        out[32 * i..32 * i + 32].copy_from_slice(&blk[2..]);
    }
    out
}

/// The single-row decode mat-vec (`m == 1`), for Q4_0 / Q8_0 weights, f32 and
/// f16 activations and outputs, at the decode shapes of a hyper-connection
/// model (narrow-and-deep down projections, wide-and-shallow up projections)
/// and a ragged row count. Q8_0 dots float activations: checked against an
/// f64 host reference. Q4_0 quantizes them as the three-launch path does
/// (reached here with `m == 2`, the same row twice): checked against it. Both
/// reduce each row as a tree, so they agree to rounding. (Q8_0 at `m == 2` is
/// the multi-row path, which `mmvq_q8_rows_match_one_row` covers.)
#[test]
fn mmvq_q8_one_matches_three_launch_path() {
    let q = Queue::new(0).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // A finite f16 bit pattern of moderate magnitude, either sign, from `r`.
    let half = |r: u64, exp_lo: u64, exp_span: u64| -> u16 {
        let sign = ((r >> 63) as u16) << 15;
        let exp = ((exp_lo + (r >> 20) % exp_span) as u16) << 10;
        sign | exp | (r as u16 & 0x3ff)
    };
    let f16_to_f32 = |b: [u8; 2]| -> f32 {
        let h = u16::from_le_bytes(b);
        let (sign, exp, man) = (
            (h >> 15) as u32,
            ((h >> 10) & 0x1f) as i32,
            (h & 0x3ff) as f32,
        );
        let v = if exp == 0 {
            man * 2f32.powi(-24)
        } else {
            (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
        };
        if sign == 1 {
            -v
        } else {
            v
        }
    };
    for (dt, blk_bytes) in [(GgmlDType::Q8_0, 34usize), (GgmlDType::Q4_0, 18)] {
        for (n, k) in [(260usize, 8192usize), (8192, 256), (37, 2048), (1, 32)] {
            let nblk = k / 32;
            let mut wb = vec![0u8; n * nblk * blk_bytes];
            for blk in wb.chunks_mut(blk_bytes) {
                blk[..2].copy_from_slice(&half(next(), 5, 6).to_le_bytes()); // scale ~1e-3..1e-1
                for b in &mut blk[2..] {
                    *b = next() as u8;
                }
            }
            // Row-major dequantized weights, for the Q8_0 reference.
            let wf: Vec<f64> = if dt == GgmlDType::Q8_0 {
                wb.chunks_exact(34)
                    .flat_map(|b| {
                        let d = f64::from(f16_to_f32([b[0], b[1]]));
                        b[2..].iter().map(move |&q| d * f64::from(q as i8))
                    })
                    .collect()
            } else {
                vec![]
            };
            if dt == GgmlDType::Q8_0 {
                wb = q8_0_device_layout(&wb);
            }
            let w = DeviceBuffer::alloc(&q, wb.len()).unwrap();
            w.copy_from_host(&wb).unwrap();
            for act_f16 in [false, true] {
                let row: Vec<u8> = if act_f16 {
                    (0..k)
                        .flat_map(|_| half(next(), 12, 6).to_le_bytes())
                        .collect()
                } else {
                    (0..k)
                        .flat_map(|_| ((next() as i32 as f32) / 2f32.powi(31)).to_le_bytes())
                        .collect()
                };
                let xf: Vec<f64> = if act_f16 {
                    row.chunks_exact(2)
                        .map(|c| f64::from(f16_to_f32([c[0], c[1]])))
                        .collect()
                } else {
                    row.chunks_exact(4)
                        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                        .collect()
                };
                let act = DeviceBuffer::alloc(&q, 2 * row.len()).unwrap();
                act.copy_from_host(&[row.clone(), row].concat()).unwrap();
                for out_f16 in [false, true] {
                    let width = if out_f16 { 2 } else { 4 };
                    let one = DeviceBuffer::alloc(&q, n * width).unwrap();
                    let two = DeviceBuffer::alloc(&q, 2 * n * width).unwrap();
                    assert!(mmvq_q8(&q, dt, &w, &act, act_f16, &one, out_f16, n, k, 1).unwrap());
                    assert!(mmvq_q8(&q, dt, &w, &act, act_f16, &two, out_f16, n, k, 2).unwrap());
                    let mut got = vec![0u8; n * width];
                    let mut want = vec![0u8; 2 * n * width];
                    one.copy_to_host(&mut got).unwrap();
                    two.copy_to_host(&mut want).unwrap();
                    let vals = |b: &[u8]| -> Vec<f32> {
                        if out_f16 {
                            b.chunks_exact(2)
                                .map(|c| f16_to_f32([c[0], c[1]]))
                                .collect()
                        } else {
                            b.chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect()
                        }
                    };
                    let (got, mut want) = (vals(&got), vals(&want));
                    assert_eq!(want[..n], want[n..], "the batched path's two rows differ");
                    if dt == GgmlDType::Q8_0 {
                        for (i, w) in want[..n].iter_mut().enumerate() {
                            let r = &wf[i * k..(i + 1) * k];
                            *w = r.iter().zip(&xf).map(|(a, b)| a * b).sum::<f64>() as f32;
                        }
                    }
                    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                    let tol = if out_f16 { 2e-3 } else { 1e-5 };
                    for (i, (g, w)) in got.iter().zip(&want[..n]).enumerate() {
                        assert!(
                            (g - w).abs() / scale <= tol,
                            "{dt:?} n={n} k={k} act_f16={act_f16} out_f16={out_f16} row {i}: {g} vs {w}"
                        );
                    }
                }
            }
        }
    }
}

/// Q8_0 at `m` = 2..8 activation rows (a speculative verify): every output
/// row is bit-identical to the single-row mat-vec of that activation row
/// alone, for f32 and f16 activations and outputs, at hyper-connection decode
/// shapes, a ragged row count and a single block.
#[test]
fn mmvq_q8_rows_match_one_row() {
    let q = Queue::new(0).unwrap();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // A finite f16 bit pattern with exponent in `exp_lo..exp_lo + span`.
    let mut half = move |exp_lo: u64, span: u64| -> u16 {
        let r = next();
        (((r >> 63) as u16) << 15)
            | (((exp_lo + (r >> 20) % span) as u16) << 10)
            | (r as u16 & 0x3ff)
    };
    for (n, k) in [(260usize, 8192usize), (8192, 256), (37, 2048), (1, 32)] {
        let nblk = k / 32;
        let mut wb = vec![0u8; n * nblk * 34];
        for blk in wb.chunks_mut(34) {
            blk[..2].copy_from_slice(&half(5, 6).to_le_bytes());
            for b in &mut blk[2..] {
                *b = half(0, 31) as u8;
            }
        }
        let wb = q8_0_device_layout(&wb);
        let w = DeviceBuffer::alloc(&q, wb.len()).unwrap();
        w.copy_from_host(&wb).unwrap();
        for act_f16 in [false, true] {
            let ab = if act_f16 { 2 } else { 4 };
            let rows: Vec<Vec<u8>> = (0..8)
                .map(|_| {
                    (0..k)
                        .flat_map(|_| {
                            let h = half(12, 6);
                            if act_f16 {
                                h.to_le_bytes().to_vec()
                            } else {
                                // An f32 with the same spread.
                                let v = f32::from_bits(
                                    (u32::from(h >> 15) << 31)
                                        | ((u32::from((h >> 10) & 0x1f) + 112) << 23)
                                        | (u32::from(h & 0x3ff) << 13),
                                );
                                v.to_le_bytes().to_vec()
                            }
                        })
                        .collect()
                })
                .collect();
            for out_f16 in [false, true] {
                let ob = if out_f16 { 2 } else { 4 };
                // Each row alone.
                let mut alone = Vec::new();
                for row in &rows {
                    let a = DeviceBuffer::alloc(&q, k * ab).unwrap();
                    a.copy_from_host(row).unwrap();
                    let o = DeviceBuffer::alloc(&q, n * ob).unwrap();
                    assert!(
                        mmvq_q8(&q, GgmlDType::Q8_0, &w, &a, act_f16, &o, out_f16, n, k, 1)
                            .unwrap()
                    );
                    let mut got = vec![0u8; n * ob];
                    o.copy_to_host(&mut got).unwrap();
                    alone.push(got);
                }
                for m in 2..=8usize {
                    let a = DeviceBuffer::alloc(&q, m * k * ab).unwrap();
                    a.copy_from_host(&rows[..m].concat()).unwrap();
                    let o = DeviceBuffer::alloc(&q, m * n * ob).unwrap();
                    assert!(
                        mmvq_q8(&q, GgmlDType::Q8_0, &w, &a, act_f16, &o, out_f16, n, k, m)
                            .unwrap()
                    );
                    let mut got = vec![0u8; m * n * ob];
                    o.copy_to_host(&mut got).unwrap();
                    for (mi, want) in alone[..m].iter().enumerate() {
                        assert!(
                            got[mi * n * ob..(mi + 1) * n * ob] == want[..],
                            "n={n} k={k} act_f16={act_f16} out_f16={out_f16} m={m}: row {mi} differs"
                        );
                    }
                }
            }
        }
    }
}

/// A recorded graph replays an upload (from the host buffer it kept) and a
/// copy through a buffer dropped mid-capture, which the graph keeps out of
/// the pool; downloads fail while recording.
#[test]
fn graph_capture_replays_and_keeps_buffers() {
    let q = Queue::new(0).unwrap();
    let out = DeviceBuffer::alloc(&q, 64).unwrap();
    let want: Vec<u32> = (1..=16).collect();

    q.begin_capture().unwrap();
    let tmp = DeviceBuffer::alloc(&q, 64).unwrap();
    let tmp_ptr = tmp.as_ptr();
    let mut host = want.clone();
    tmp.copy_from_host(bytes_of(&host)).unwrap();
    host.fill(0); // the graph copies what the host held at capture
    out.copy_from_device(&tmp, 64).unwrap();
    drop(tmp);
    let mut probe = [0u32; 16];
    assert!(out.copy_to_host(bytes_of_mut(&mut probe)).is_err());
    let graph = q.end_capture(true).unwrap().unwrap();

    let other = DeviceBuffer::alloc(&q, 64).unwrap();
    assert_ne!(
        other.as_ptr(),
        tmp_ptr,
        "a buffer the graph uses was pooled"
    );
    for _ in 0..2 {
        out.memset_zero().unwrap();
        graph.launch().unwrap();
        let mut got = [0u32; 16];
        out.copy_to_host(bytes_of_mut(&mut got)).unwrap();
        assert_eq!(got.as_slice(), want.as_slice());
    }
    drop(graph);
    // Abandoned recordings give nothing back and leave the queue usable.
    q.begin_capture().unwrap();
    assert!(q.end_capture(false).unwrap().is_none());
    q.synchronize().unwrap();
}

/// Few long reductions take the split two-pass path; check it against a host
/// reference for every op, including first-index ties for arg*, a length that
/// leaves a ragged last chunk, and a strided (transposed) source.
#[test]
fn split_reduce_matches_host() {
    let q = Queue::new(0).unwrap();
    for (rows, n) in [(1usize, 248_320usize), (3, 70_001), (1, 9_000)] {
        // Values with many exact ties, and the extremes placed twice.
        let mut host: Vec<f32> = (0..rows * n)
            .map(|i| ((i * 7919) % 1013) as f32 - 500.0)
            .collect();
        for r in 0..rows {
            host[r * n + n / 3] = 1e6;
            host[r * n + n - 2] = 1e6;
            host[r * n + n / 2] = -1e6;
            host[r * n + n - 1] = -1e6;
        }
        let inp = DeviceBuffer::alloc(&q, host.len() * 4).unwrap();
        inp.copy_from_host(bytes_of(&host)).unwrap();
        for op in [
            ReduceOp::Sum,
            ReduceOp::Min,
            ReduceOp::Max,
            ReduceOp::ArgMin,
            ReduceOp::ArgMax,
        ] {
            let out = DeviceBuffer::alloc(&q, rows * 4).unwrap();
            reduce(
                &q,
                op,
                SyclDType::F32,
                &Layout::dense(),
                &inp,
                &out,
                rows,
                n,
            )
            .unwrap();
            let mut got = vec![0u32; rows];
            out.copy_to_host(bytes_of_mut(&mut got)).unwrap();
            for r in 0..rows {
                let row = &host[r * n..(r + 1) * n];
                let first = |want: f32| row.iter().position(|&v| v == want).unwrap() as u32;
                let mx = row.iter().copied().fold(f32::MIN, f32::max);
                let mn = row.iter().copied().fold(f32::MAX, f32::min);
                match op {
                    ReduceOp::ArgMax => assert_eq!(got[r], first(mx), "argmax rows={rows} n={n}"),
                    ReduceOp::ArgMin => assert_eq!(got[r], first(mn), "argmin rows={rows} n={n}"),
                    ReduceOp::Max => assert_eq!(f32::from_bits(got[r]), mx),
                    ReduceOp::Min => assert_eq!(f32::from_bits(got[r]), mn),
                    ReduceOp::Sum => {
                        let want: f64 = row.iter().map(|&v| f64::from(v)).sum();
                        let g = f64::from(f32::from_bits(got[r]));
                        assert!(
                            (g - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "sum {g} vs {want}"
                        );
                    }
                }
            }
        }
    }
    // Strided: argmax down the columns of a [n, 2] matrix (reduce dim moved last).
    let n = 100_000usize;
    let host: Vec<f32> = (0..2 * n)
        .map(|i| {
            if i == 2 * 77_777 + 1 {
                9.0
            } else {
                (i % 5) as f32
            }
        })
        .collect();
    let inp = DeviceBuffer::alloc(&q, host.len() * 4).unwrap();
    inp.copy_from_host(bytes_of(&host)).unwrap();
    let out = DeviceBuffer::alloc(&q, 8).unwrap();
    let lin = Layout::strided(&[2, n], &[1, 2], 0).unwrap();
    reduce(&q, ReduceOp::ArgMax, SyclDType::F32, &lin, &inp, &out, 2, n).unwrap();
    let mut got = vec![0u32; 2];
    out.copy_to_host(bytes_of_mut(&mut got)).unwrap();
    let col0 = (0..n).map(|r| host[2 * r]).collect::<Vec<_>>();
    let m0 = col0.iter().copied().fold(f32::MIN, f32::max);
    assert_eq!(
        got,
        vec![col0.iter().position(|&v| v == m0).unwrap() as u32, 77_777]
    );
}
