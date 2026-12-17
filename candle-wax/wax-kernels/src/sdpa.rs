//! Single-dispatch decode attention (candle's `sdpa_vector`).

use wax_frontend::ast;

#[allow(unused_unsafe)]
#[wax_macro::module]
pub mod kernels {
    use cutile::core::*;

    /// Row score from the per lane products.
    fn row_score<const R: i32>(
        qk: Tile<f32, { [R, 32] }>,
        sc_b: Tile<f32, { [R, 32] }>,
    ) -> Tile<f32, { [R, 32] }> {
        let dot: Tile<f32, { [R] }> = reduce_sum(qk, 1i32);
        spread_scale::<R>(dot, sc_b)
    }

    /// Spread an already reduced per row total back across its lanes and scale it.
    fn spread_scale<const R: i32>(
        dot: Tile<f32, { [R] }>,
        sc_b: Tile<f32, { [R, 32] }>,
    ) -> Tile<f32, { [R, 32] }> {
        let ts = const_shape![R, 32];
        let dot_b: Tile<f32, { [R, 32] }> = dot.reshape(const_shape![R, 1]).broadcast(ts);
        dot_b * sc_b
    }

    /// Single online softmax step
    fn softmax_step<const R: i32>(
        m_i: Tile<f32, { [R, 32] }>,
        s: Tile<f32, { [R, 32] }>,
    ) -> (
        Tile<f32, { [R, 32] }>,
        Tile<f32, { [R, 32] }>,
        Tile<f32, { [R, 32] }>,
    ) {
        let m_new: Tile<f32, { [R, 32] }> = maxf(m_i, s, nan::Disabled, ftz::Disabled);
        let alpha: Tile<f32, { [R, 32] }> = exp(m_i - m_new);
        let p: Tile<f32, { [R, 32] }> = exp(s - m_new);
        (m_new, alpha, p)
    }

    fn merge_softmax<const R: i32>(
        m_i: Tile<f32, { [R, 32] }>,
        l_i: Tile<f32, { [R, 32] }>,
    ) -> (
        Tile<f32, { [R, 32] }>,
        Tile<f32, { [32] }>,
        Tile<f32, { [32] }>,
    ) {
        let ts = const_shape![R, 32];
        let one_row = const_shape![1, 32];
        let m_row: Tile<f32, { [R] }> = reduce_max(m_i, 1i32);
        let mt: Tile<f32, { [R, 32] }> = m_row.reshape(const_shape![R, 1]).broadcast(ts);
        let l_row: Tile<f32, { [R] }> = reduce_max(l_i, 1i32);
        let lt: Tile<f32, { [R, 32] }> = l_row.reshape(const_shape![R, 1]).broadcast(ts);
        let gm_w: Tile<f32, { [32] }> = reduce_max(mt, 0i32);
        let gm: Tile<f32, { [R, 32] }> = gm_w.reshape(one_row).broadcast(ts);
        let f: Tile<f32, { [R, 32] }> = exp(mt - gm);
        let gl_w: Tile<f32, { [32] }> = reduce_sum(lt * f, 0i32);
        (f, gm_w, gl_w)
    }

    /// Fold one key block into the running max, sum, and accumulator.
    fn attend<const C: i32>(
        s: Tile<f32, { [32, 32] }>,
        vb: Tile<f32, { [32, C, 32] }>,
        m_i: Tile<f32, { [32, 32] }>,
        l_i: Tile<f32, { [32, 32] }>,
        acc: Tile<f32, { [32, C, 32] }>,
    ) -> (
        Tile<f32, { [32, 32] }>,
        Tile<f32, { [32, 32] }>,
        Tile<f32, { [32, C, 32] }>,
    ) {
        let vs = const_shape![32, C, 32];
        let rs = const_shape![32, 1, 32];
        let (m_new, alpha, p) = softmax_step::<32>(m_i, s);
        let ab: Tile<f32, { [32, C, 32] }> = alpha.reshape(rs).broadcast(vs);
        let pb: Tile<f32, { [32, C, 32] }> = p.reshape(rs).broadcast(vs);
        (m_new, l_i * alpha + p, acc * ab + vb * pb)
    }

    fn softcap<const R: i32>(x: Tile<f32, { [R, 32] }>, cap: f32) -> Tile<f32, { [R, 32] }> {
        let ts = const_shape![R, 32];
        let zero: Tile<f32, { [R, 32] }> = broadcast_scalar(0.0f32, ts);
        let one: Tile<f32, { [R, 32] }> = broadcast_scalar(1.0f32, ts);
        let mtwo: Tile<f32, { [R, 32] }> = broadcast_scalar(-2.0f32, ts);
        let cut: Tile<f32, { [R, 32] }> = broadcast_scalar(0.25f32, ts);
        let c3: Tile<f32, { [R, 32] }> = broadcast_scalar(-0.333_333_34f32, ts);
        let c5: Tile<f32, { [R, 32] }> = broadcast_scalar(0.133_333_34f32, ts);
        let c7: Tile<f32, { [R, 32] }> = broadcast_scalar(-0.053_968_254f32, ts);
        let a: Tile<f32, { [R, 32] }> = absf(x);
        let neg = cmpf(x, zero, predicate::LessThan, cmp_ordering::Ordered);
        let small = cmpf(a, cut, predicate::LessThan, cmp_ordering::Ordered);
        let x2: Tile<f32, { [R, 32] }> = x * x;
        let ser: Tile<f32, { [R, 32] }> = x * (one + x2 * (c3 + x2 * (c5 + x2 * c7)));
        let e: Tile<f32, { [R, 32] }> = exp(mtwo * a);
        let bg: Tile<f32, { [R, 32] }> = (one - e) / (one + e);
        let sg: Tile<f32, { [R, 32] }> = select(neg, zero - bg, bg);
        let t: Tile<f32, { [R, 32] }> = select(small, ser, sg);
        t * broadcast_scalar(cap, ts)
    }

    /// Decode attention for any head dim, with `C` 32-wide chunks.
    #[wax_macro::entry()]
    pub fn sdpa_vector<E: ElementType, const C: i32, const CAP: i32>(
        q: &Tensor<E, { [-1, -1, C, 32] }>,
        k: &Tensor<E, { [-1, -1, C, 32] }>,
        v: &Tensor<E, { [-1, -1, C, 32] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        scale: &Tensor<f32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1, C, 32] }>,
    ) {
        let ts = const_shape![32, 32];
        let vs = const_shape![32, C, 32];
        let rs = const_shape![32, 1, 32];
        let kvt = const_shape![1, 32, C, 32];
        let ot = const_shape![1, C, 32];
        let one_row = const_shape![1, 32];
        let one = const_shape![1, 1];
        let head = get_tile_block_id().0;
        let n: i32 = tile_to_scalar(load_tile(meta, one, [0i32, 0i32]).reshape(const_shape![]));
        let gqa: i32 = tile_to_scalar(load_tile(meta, one, [1i32, 0i32]).reshape(const_shape![]));
        let kv_head = head / gqa;
        let sc: f32 = tile_to_scalar(load_tile(scale, one, [0i32, 0i32]).reshape(const_shape![]));

        let mut cap: f32 = convert_scalar(0.0f32);
        if CAP == 1i32 {
            cap = tile_to_scalar(load_tile(scale, one, [1i32, 0i32]).reshape(const_shape![]));
        }

        let qp = q.partition(kvt);
        let ktok: Token = get_tensor_token(k);
        let kp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(k, kvt, padding::Zero, dim_map::Identity, ktok) };
        let vtok: Token = get_tensor_token(v);
        let vp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(v, kvt, padding::Zero, dim_map::Identity, vtok) };

        let qw: Tile<f32, { [1, 32, C, 32] }> = convert_tile(qp.load([head, 0i32, 0i32, 0i32]));
        let qb: Tile<f32, { [32, C, 32] }> = qw.reshape(vs);
        let mut acc: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);
        let neg_inf: Tile<f32, { [32, 32] }> = broadcast_scalar(-1.0e30f32, ts);
        let mut m_i: Tile<f32, { [32, 32] }> = neg_inf;
        let mut l_i: Tile<f32, { [32, 32] }> = constant(0.0f32, ts);
        let rows: Tile<i32, { [32] }> = iota(const_shape![32]);
        let rows_b: Tile<i32, { [32, 32] }> = rows.reshape(const_shape![32, 1]).broadcast(ts);
        let n_b: Tile<i32, { [32, 32] }> = broadcast_scalar(n, ts);
        let sc_b: Tile<f32, { [32, 32] }> = broadcast_scalar(sc, ts);
        let full = n / 32i32;

        for jb in 0i32..full {
            let kw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
            let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
            let vw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
            let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
            let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
            let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
            let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
            let mut s: Tile<f32, { [32, 32] }> = raw;
            if CAP == 1i32 {
                s = softcap::<32>(raw, cap);
            }

            let (m_new, l_new, acc_new) = attend::<C>(s, vb, m_i, l_i, acc);
            m_i = m_new;
            l_i = l_new;
            acc = acc_new;
        }

        if n - full * 32i32 > 0i32 {
            let jb = full;
            let kw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
            let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
            let vw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
            let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
            let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
            let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
            let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
            let mut scaled: Tile<f32, { [32, 32] }> = raw;
            if CAP == 1i32 {
                scaled = softcap::<32>(raw, cap);
            }
            let idx: Tile<i32, { [32, 32] }> = rows_b + broadcast_scalar(jb * 32i32, ts);
            let live = cmpi(idx, n_b, predicate::LessThan);
            let s: Tile<f32, { [32, 32] }> = select(live, scaled, neg_inf);
            let zb: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);

            let lb = live.reshape(rs).broadcast(vs);
            let vlive: Tile<f32, { [32, C, 32] }> = select(lb, vb, zb);
            let (m_new, l_new, acc_new) = attend::<C>(s, vlive, m_i, l_i, acc);
            m_i = m_new;
            l_i = l_new;
            acc = acc_new;
        }

        let (f, gm_w, gl_w) = merge_softmax::<32>(m_i, l_i);
        let gl: Tile<f32, { [C, 32] }> = gl_w.reshape(one_row).broadcast(const_shape![C, 32]);
        let fb: Tile<f32, { [32, C, 32] }> = f.reshape(rs).broadcast(vs);
        let a: Tile<f32, { [32, C, 32] }> = acc * fb;
        let nsum: Tile<f32, { [C, 32] }> = reduce_sum(a, 0i32);
        let otok: Token = get_tensor_token(out);
        let mut op: PartitionMut<E, { [1, C, 32] }> =
            unsafe { make_partition_view_mut(out, ot, padding::Zero, otok) };
        let o: Tile<E, { [1, C, 32] }> = convert_tile((nsum / gl).reshape(ot));
        unsafe { op.store(o, [head, 0i32, 0i32]) };
    }

    /// SDPA split-KV, first pass.
    #[wax_macro::entry()]
    pub fn sdpa_2pass_1<E: ElementType, const C: i32, const R: i32, const CAP: i32>(
        q: &Tensor<E, { [-1, -1, C, 32] }>,
        k: &Tensor<E, { [-1, -1, C, 32] }>,
        v: &Tensor<E, { [-1, -1, C, 32] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        scale: &Tensor<f32, { [-1, 32] }>,
        partials: &mut Tensor<f32, { [-1, C, 32] }>,
        sums: &mut Tensor<f32, { [-1, -1] }>,
        maxs: &mut Tensor<f32, { [-1, -1] }>,
    ) {
        let ts = const_shape![32, 32];
        let vs = const_shape![32, C, 32];
        let rs = const_shape![32, 1, 32];
        let kvt = const_shape![1, 32, C, 32];
        let pt = const_shape![1, C, 32];
        let one_row = const_shape![1, 32];
        let one = const_shape![1, 1];
        let (head, split, _) = get_tile_block_id();
        let n: i32 = tile_to_scalar(load_tile(meta, one, [0i32, 0i32]).reshape(const_shape![]));
        let gqa: i32 = tile_to_scalar(load_tile(meta, one, [1i32, 0i32]).reshape(const_shape![]));
        let kv_head = head / gqa;
        let sc: f32 = tile_to_scalar(load_tile(scale, one, [0i32, 0i32]).reshape(const_shape![]));

        let mut capv: f32 = convert_scalar(0.0f32);
        if CAP == 1i32 {
            capv = tile_to_scalar(load_tile(scale, one, [1i32, 0i32]).reshape(const_shape![]));
        }
        let sc_b: Tile<f32, { [32, 32] }> = broadcast_scalar(sc, ts);
        let qp = q.partition(kvt);
        let ktok: Token = get_tensor_token(k);
        let kp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(k, kvt, padding::Zero, dim_map::Identity, ktok) };
        let vtok: Token = get_tensor_token(v);
        let vp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(v, kvt, padding::Zero, dim_map::Identity, vtok) };
        let qw: Tile<f32, { [1, 32, C, 32] }> = convert_tile(qp.load([head, 0i32, 0i32, 0i32]));
        let qb: Tile<f32, { [32, C, 32] }> = qw.reshape(vs);
        let mut acc: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);
        let neg_inf: Tile<f32, { [32, 32] }> = broadcast_scalar(-3.4028235e38f32, ts);
        let mut m_i: Tile<f32, { [32, 32] }> = neg_inf;
        let mut l_i: Tile<f32, { [32, 32] }> = constant(0.0f32, ts);
        let rows: Tile<i32, { [32] }> = iota(const_shape![32]);
        let rows_b: Tile<i32, { [32, 32] }> = rows.reshape(const_shape![32, 1]).broadcast(ts);
        let n_b: Tile<i32, { [32, 32] }> = broadcast_scalar(n, ts);

        let nsp: i32 = tile_to_scalar(load_tile(meta, one, [2i32, 0i32]).reshape(const_shape![]));
        let full = n / 32i32;
        let iters = (full - split + nsp - 1i32) / nsp;
        for t in 0i32..iters {
            let jb = split + t * nsp;
            let kw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
            let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
            let vw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
            let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
            let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
            let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
            let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
            let mut s: Tile<f32, { [32, 32] }> = raw;
            if CAP == 1i32 {
                s = softcap::<32>(raw, capv);
            }
            let (m_new, l_new, acc_new) = attend::<C>(s, vb, m_i, l_i, acc);
            m_i = m_new;
            l_i = l_new;
            acc = acc_new;
        }
        // The ragged tail block belongs to exactly one split.
        if n - full * 32i32 > 0i32 {
            if full % nsp == split {
                let jb = full;
                let kw: Tile<f32, { [1, 32, C, 32] }> =
                    convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
                let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
                let vw: Tile<f32, { [1, 32, C, 32] }> =
                    convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
                let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
                let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
                let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
                let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
                let mut scaled: Tile<f32, { [32, 32] }> = raw;
                if CAP == 1i32 {
                    scaled = softcap::<32>(raw, capv);
                }
                let idx: Tile<i32, { [32, 32] }> = rows_b + broadcast_scalar(jb * 32i32, ts);
                let live = cmpi(idx, n_b, predicate::LessThan);
                let s: Tile<f32, { [32, 32] }> = select(live, scaled, neg_inf);
                let zb: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);
                let lb = live.reshape(rs).broadcast(vs);
                let vlive: Tile<f32, { [32, C, 32] }> = select(lb, vb, zb);
                let (m_new, l_new, acc_new) = attend::<C>(s, vlive, m_i, l_i, acc);
                m_i = m_new;
                l_i = l_new;
                acc = acc_new;
            }
        }

        let (f, gm_w, gl_w) = merge_softmax::<32>(m_i, l_i);
        let fb: Tile<f32, { [32, C, 32] }> = f.reshape(rs).broadcast(vs);
        let a: Tile<f32, { [32, C, 32] }> = acc * fb;
        let nsum: Tile<f32, { [C, 32] }> = reduce_sum(a, 0i32);
        let ptok: Token = get_tensor_token(partials);
        let mut pp: PartitionMut<f32, { [1, C, 32] }> =
            unsafe { make_partition_view_mut(partials, pt, padding::Zero, ptok) };
        let pc: Tile<f32, { [1, C, 32] }> = nsum.reshape(pt);
        unsafe { pp.store(pc, [head * R + split, 0i32, 0i32]) };
        let stok: Token = get_tensor_token(sums);
        let mut sp: PartitionMut<f32, { [1, 1] }> =
            unsafe { make_partition_view_mut(sums, one, padding::Zero, stok) };
        let xtok: Token = get_tensor_token(maxs);
        let mut xp: PartitionMut<f32, { [1, 1] }> =
            unsafe { make_partition_view_mut(maxs, one, padding::Zero, xtok) };
        let gl1: Tile<f32, { [1, 1] }> = gl_w.reshape(one_row).reshape(one);
        let gm1: Tile<f32, { [1, 1] }> = gm_w.reshape(one_row).reshape(one);
        unsafe { sp.store(gl1, [head, split]) };
        unsafe { xp.store(gm1, [head, split]) };
    }

    /// SDPA split-KV, reduce/merge pass.
    #[wax_macro::entry()]
    pub fn sdpa_2pass_2<E: ElementType, const C: i32, const R: i32>(
        meta: &Tensor<i32, { [-1, 32] }>,
        partials: &Tensor<f32, { [-1, C, 32] }>,
        sums: &Tensor<f32, { [-1, -1] }>,
        maxs: &Tensor<f32, { [-1, -1] }>,
        out: &mut Tensor<E, { [-1, C, 32] }>,
    ) {
        let ts = const_shape![R, 32];
        let vs = const_shape![R, C, 32];
        let rs = const_shape![R, 1, 32];
        let pt = const_shape![R, C, 32];
        let ot = const_shape![1, C, 32];
        let one_row = const_shape![1, 32];
        let head = get_tile_block_id().0;
        let one = const_shape![1, 1];
        let nsp: i32 = tile_to_scalar(load_tile(meta, one, [2i32, 0i32]).reshape(const_shape![]));
        let pp = partials.partition(pt);
        let sp = sums.partition(ts);
        let xp = maxs.partition(ts);

        let mt0: Tile<f32, { [R, 32] }> = xp.load([head, 0i32]);
        let lt0: Tile<f32, { [R, 32] }> = sp.load([head, 0i32]);
        let rows: Tile<i32, { [R] }> = iota(const_shape![R]);
        let rows_b: Tile<i32, { [R, 32] }> = rows.reshape(const_shape![R, 1]).broadcast(ts);
        let live = cmpi(rows_b, broadcast_scalar(nsp, ts), predicate::LessThan);
        let ninf: Tile<f32, { [R, 32] }> = broadcast_scalar(-3.4028235e38f32, ts);
        let zed: Tile<f32, { [R, 32] }> = constant(0.0f32, ts);
        let mt: Tile<f32, { [R, 32] }> = select(live, mt0, ninf);
        let lt: Tile<f32, { [R, 32] }> = select(live, lt0, zed);
        let gm_w: Tile<f32, { [32] }> = reduce_max(mt, 0i32);
        let gm: Tile<f32, { [R, 32] }> = gm_w.reshape(one_row).broadcast(ts);
        let w: Tile<f32, { [R, 32] }> = exp(mt - gm);
        let gl_w: Tile<f32, { [32] }> = reduce_sum(lt * w, 0i32);
        let gl: Tile<f32, { [C, 32] }> = gl_w.reshape(one_row).broadcast(const_shape![C, 32]);
        let praw: Tile<f32, { [R, C, 32] }> = pp.load([head, 0i32, 0i32]);
        let zb: Tile<f32, { [R, C, 32] }> = constant(0.0f32, vs);
        let lb = live.reshape(rs).broadcast(vs);
        let pa: Tile<f32, { [R, C, 32] }> = select(lb, praw, zb);
        let wb: Tile<f32, { [R, C, 32] }> = w.reshape(rs).broadcast(vs);
        let a: Tile<f32, { [R, C, 32] }> = pa * wb;
        let o: Tile<f32, { [C, 32] }> = reduce_sum(a, 0i32);
        let otok: Token = get_tensor_token(out);
        let mut op: PartitionMut<E, { [1, C, 32] }> =
            unsafe { make_partition_view_mut(out, ot, padding::Zero, otok) };
        let y: Tile<E, { [1, C, 32] }> = convert_tile((o / gl).reshape(ot));
        unsafe { op.store(y, [head, 0i32, 0i32]) };
    }
}

pub const MODULE_NAME: &str = "kernels";
pub const ENTRY: &str = "sdpa_vector";
pub const ENTRY_2PASS_1: &str = "sdpa_2pass_1";
pub const ENTRY_2PASS_2: &str = "sdpa_2pass_2";
pub const SOURCE_HASH: &str = kernels::SOURCE_HASH;
pub const SPLITS: usize = 32;

pub fn module_ast() -> ast::Module {
    kernels::__module_ast_self()
}

/// The head dim as `C` chunks of 32, or `None` for an unsupported head dim.
pub fn chunks_for(d: usize) -> Option<i32> {
    (d > 0 && d % 32 == 0 && d <= 512).then(|| (d / 32) as i32)
}

/// Whether split-KV is supported for the provided head dim.
pub fn two_pass_supported(d: usize) -> bool {
    chunks_for(d).is_some_and(|c| c >= 2)
}
