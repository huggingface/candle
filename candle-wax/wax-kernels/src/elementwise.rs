//! Unary and binary kernels.

use wax_frontend::ast;

#[allow(unused_unsafe)]
#[wax_macro::module]
pub mod kernels {
    use cutile::core::*;

    fn store<E: ElementType, const BLOCK: i32>(
        out: &mut Tensor<E, { [-1] }>,
        y: Tile<E, { [BLOCK] }>,
        b: i32,
    ) {
        let mut op: PartitionMut<E, { [BLOCK] }> =
            unsafe { out.partition_full_mut(const_shape![BLOCK]) };
        unsafe { op.store(y, [b]) };
    }

    /// Load and widen to f32.
    fn load_f<E: ElementType, const BLOCK: i32>(
        p: Partition<E, { [BLOCK] }>,
        b: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        convert_tile(p.load([b]))
    }

    /// Narrow from f32 to `E` before store.
    fn store_f<E: ElementType, const BLOCK: i32>(
        out: &mut Tensor<E, { [-1] }>,
        y: Tile<f32, { [BLOCK] }>,
        b: i32,
    ) {
        let n: Tile<E, { [BLOCK] }> = convert_tile(y);
        let mut op: PartitionMut<E, { [BLOCK] }> =
            unsafe { out.partition_full_mut(const_shape![BLOCK]) };
        unsafe { op.store(n, [b]) };
    }

    /// Store a cmp mask as `u8` 0/1 result.
    fn store_mask<const BLOCK: i32>(
        out: &mut Tensor<u8, { [-1] }>,
        m: Tile<bool, { [BLOCK] }>,
        b: i32,
    ) {
        let ts = const_shape![BLOCK];
        let one: Tile<u8, { [BLOCK] }> = constant(1u8, ts);
        let zero: Tile<u8, { [BLOCK] }> = constant(0u8, ts);
        let z: Tile<u8, { [BLOCK] }> = select(m, one, zero);
        let mut op: PartitionMut<u8, { [BLOCK] }> = unsafe { out.partition_full_mut(ts) };
        unsafe { op.store(z, [b]) };
    }

    /// Whether rounding `x` is a noop. Every f32 above 2^23 are whole numbers.
    fn past_int_t<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<bool, { [BLOCK] }> {
        let ts = const_shape![BLOCK];
        let lim: Tile<f32, { [BLOCK] }> = constant(8_388_608.0f32, ts);
        cmpf(absf(x), lim, predicate::GreaterThan, cmp_ordering::Ordered)
    }

    /// A tile of `E` zeros.
    fn zero_e<E: ElementType, const BLOCK: i32>() -> Tile<E, { [BLOCK] }> {
        let zf: Tile<f32, { [BLOCK] }> = constant(0.0f32, const_shape![BLOCK]);
        let z: Tile<E, { [BLOCK] }> = convert_tile(zf);
        z
    }

    /// `(0, 1, -1)` tiles in `E`.
    fn ones_e<E: ElementType, const BLOCK: i32>() -> (
        Tile<E, { [BLOCK] }>,
        Tile<E, { [BLOCK] }>,
        Tile<E, { [BLOCK] }>,
    ) {
        let ts = const_shape![BLOCK];
        let zf: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        let of: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let mf: Tile<f32, { [BLOCK] }> = constant(-1.0f32, ts);
        let zero: Tile<E, { [BLOCK] }> = convert_tile(zf);
        let one: Tile<E, { [BLOCK] }> = convert_tile(of);
        let mone: Tile<E, { [BLOCK] }> = convert_tile(mf);
        (zero, one, mone)
    }

    /// One operand's `BLOCK` elements, gathered per lane.
    ///
    /// `meta` holds `[rank, dims.., strides_op0.., strides_op1..]`, which `stride_base` indexes
    /// into. Inner dim has stride 0 so every lane reads the same scalar.
    /// The flat index unravels from the innermost dim outward, multiplying with strides, so that
    /// a single module serves all layouts. Broadcast is achieved by just passing zero strides.
    fn gather<E: ElementType, const BLOCK: i32>(
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        blk: i32,
        operand: i32,
    ) -> Tile<E, { [BLOCK] }> {
        let ts = const_shape![BLOCK];
        let one = const_shape![1, 1];
        let rank: i32 = tile_to_scalar(load_tile(meta, one, [0i32, 0i32]).reshape(const_shape![]));
        let stride_base = 1i32 + rank * (1i32 + operand);
        let mut rem: Tile<i32, { [BLOCK] }> = iota(ts) + broadcast_scalar(blk * BLOCK, ts);
        let mut off: Tile<i32, { [BLOCK] }> = broadcast_scalar(0i32, ts);
        for i in 0i32..rank {
            let d = rank - 1i32 - i;
            let dim: i32 =
                tile_to_scalar(load_tile(meta, one, [1i32 + d, 0i32]).reshape(const_shape![]));
            let st: i32 = tile_to_scalar(
                load_tile(meta, one, [stride_base + d, 0i32]).reshape(const_shape![]),
            );
            let dim_t: Tile<i32, { [BLOCK] }> = broadcast_scalar(dim, ts);
            let st_t: Tile<i32, { [BLOCK] }> = broadcast_scalar(st, ts);
            off = off + (rem % dim_t) * st_t;
            rem = rem / dim_t;
        }
        let a: Tile<i64, { [1] }> = addr.partition(const_shape![1]).load([operand]);
        let base: PointerTile<*mut E, { [1] }> = int_to_ptr(a);
        let bt: PointerTile<*mut E, { [BLOCK] }> = broadcast_ptr(base, ts);
        let ptr: PointerTile<*mut E, { [BLOCK] }> = addptr_tile(bt, off);
        let (g, _t): (Tile<E, { [BLOCK] }>, Token) = unsafe {
            load_ptr_tko(
                ptr,
                ordering::Weak,
                None::<scope::Device>,
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        g
    }

    fn tanh_t<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let ts = const_shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let mtwo: Tile<f32, { [BLOCK] }> = constant(-2.0f32, ts);
        let cut: Tile<f32, { [BLOCK] }> = constant(0.25f32, ts);
        let c3: Tile<f32, { [BLOCK] }> = constant(-0.333_333_34f32, ts);
        let c5: Tile<f32, { [BLOCK] }> = constant(0.133_333_34f32, ts);
        let c7: Tile<f32, { [BLOCK] }> = constant(-0.053_968_254f32, ts);
        let a: Tile<f32, { [BLOCK] }> = absf(x);
        let neg = cmpf(x, zero, predicate::LessThan, cmp_ordering::Ordered);
        let small = cmpf(a, cut, predicate::LessThan, cmp_ordering::Ordered);
        let x2: Tile<f32, { [BLOCK] }> = x * x;
        let ser: Tile<f32, { [BLOCK] }> = x * (one + x2 * (c3 + x2 * (c5 + x2 * c7)));
        let e: Tile<f32, { [BLOCK] }> = exp(mtwo * a);
        let big_t: Tile<f32, { [BLOCK] }> = (one - e) / (one + e);
        let signed: Tile<f32, { [BLOCK] }> = select(neg, zero - big_t, big_t);
        select(small, ser, signed)
    }

    /// `erf` via Abramowitz & Stegun 7.1.26 - the same constants candle's own kernel uses.
    fn erf_t<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let ts = const_shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let neg = cmpf(x, zero, predicate::LessThan, cmp_ordering::Ordered);
        let ax: Tile<f32, { [BLOCK] }> = absf(x);
        let pc: Tile<f32, { [BLOCK] }> = constant(0.3275911f32, ts);
        let t: Tile<f32, { [BLOCK] }> = one / (one + pc * ax);
        let a1: Tile<f32, { [BLOCK] }> = constant(0.254829592f32, ts);
        let a2: Tile<f32, { [BLOCK] }> = constant(-0.284496736f32, ts);
        let a3: Tile<f32, { [BLOCK] }> = constant(1.421413741f32, ts);
        let a4: Tile<f32, { [BLOCK] }> = constant(-1.453152027f32, ts);
        let a5: Tile<f32, { [BLOCK] }> = constant(1.061405429f32, ts);
        let poly: Tile<f32, { [BLOCK] }> = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
        let yv: Tile<f32, { [BLOCK] }> = one - poly * exp(zero - ax * ax);
        select(neg, zero - yv, yv)
    }

    /// Truncate toward zero, for building floor/ceil/round.
    fn trunc_t<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let i: Tile<i32, { [BLOCK] }> = ftoi(x, rounding::Zero);
        itof(i, rounding::NearestEven)
    }

    /// Round half away from zero.
    fn round_t<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let ts = const_shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, ts);
        let ax: Tile<f32, { [BLOCK] }> = absf(x);
        let big = past_int_t::<BLOCK>(x);
        let neg = cmpf(x, zero, predicate::LessThan, cmp_ordering::Ordered);
        let i: Tile<i32, { [BLOCK] }> = ftoi(ax + half, rounding::Zero);
        let t: Tile<f32, { [BLOCK] }> = itof(i, rounding::NearestEven);
        let r: Tile<f32, { [BLOCK] }> = select(neg, zero - t, t);
        select(big, x, r)
    }

    /// `gelu` via the tanh approximation.
    fn gelu_t<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let ts = const_shape![BLOCK];
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, ts);
        let five: Tile<f32, { [BLOCK] }> = constant(5.0f32, ts);
        let cc: Tile<f32, { [BLOCK] }> = constant(0.044715f32, ts);
        let sc: Tile<f32, { [BLOCK] }> = constant(0.797_884_6f32, ts);
        let big = cmpf(x, five, predicate::GreaterThan, cmp_ordering::Ordered);
        let beta: Tile<f32, { [BLOCK] }> = sc * (x + cc * x * x * x);
        let th: Tile<f32, { [BLOCK] }> = tanh_t::<BLOCK>(beta);
        let g: Tile<f32, { [BLOCK] }> = half * x * (one + th);
        select(big, x, g)
    }

    #[wax_macro::entry()]
    pub fn uneg<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        store_f::<E, BLOCK>(out, zero - x, b);
    }

    #[wax_macro::entry()]
    pub fn usqr<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        store_f::<E, BLOCK>(out, x * x, b);
    }

    #[wax_macro::entry()]
    pub fn urelu<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = inp.partition(ts).load([b]);
        let yv: Tile<E, { [BLOCK] }> = max_tile(x, zero_e::<E, BLOCK>());
        store::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn uexp<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = exp(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn usqrt<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = sqrt(x, rounding::NearestEven, ftz::Disabled);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn urecip<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        store_f::<E, BLOCK>(out, one / x, b);
    }

    #[wax_macro::entry()]
    pub fn usilu<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        store_f::<E, BLOCK>(out, x * (one / (one + exp(zero - x))), b);
    }

    #[wax_macro::entry()]
    pub fn uabs<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = absf(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn uceil<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let big = past_int_t::<BLOCK>(x);
        let t: Tile<f32, { [BLOCK] }> = trunc_t::<BLOCK>(x);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let hi = cmpf(x, t, predicate::GreaterThan, cmp_ordering::Ordered);
        let r: Tile<f32, { [BLOCK] }> = select(hi, t + one, t);
        let yv: Tile<f32, { [BLOCK] }> = select(big, x, r);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn ufloor<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let big = past_int_t::<BLOCK>(x);
        let t: Tile<f32, { [BLOCK] }> = trunc_t::<BLOCK>(x);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let lo = cmpf(x, t, predicate::LessThan, cmp_ordering::Ordered);
        let r: Tile<f32, { [BLOCK] }> = select(lo, t - one, t);
        let yv: Tile<f32, { [BLOCK] }> = select(big, x, r);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn ucos<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = cos(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn usin<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = sin(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn ulog<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = log(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn utanh<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let th: Tile<f32, { [BLOCK] }> = tanh_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, th, b);
    }

    #[wax_macro::entry()]
    pub fn uerf<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = erf_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn uround<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = round_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn usign<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = inp.partition(ts).load([b]);
        let (zero, one, mone) = ones_e::<E, BLOCK>();
        let gt = gt_tile(x, zero);
        let lt = lt_tile(x, zero);
        let yv: Tile<E, { [BLOCK] }> = select(gt, one, select(lt, mone, zero));
        store::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn ugelu<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let yv: Tile<f32, { [BLOCK] }> = gelu_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn ugelu_erf<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<f32, { [BLOCK] }> = load_f::<E, BLOCK>(inp.partition(ts), b);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, ts);
        let isq: Tile<f32, { [BLOCK] }> = constant(0.707_106_77f32, ts);
        let xs: Tile<f32, { [BLOCK] }> = x * isq;
        let yv: Tile<f32, { [BLOCK] }> = erf_t::<BLOCK>(xs);
        store_f::<E, BLOCK>(out, x * (one + yv) * half, b);
    }

    #[wax_macro::entry()]
    pub fn badd<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        store::<E, BLOCK>(out, x + y, b);
    }

    #[wax_macro::entry()]
    pub fn bsub<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        store::<E, BLOCK>(out, x - y, b);
    }

    #[wax_macro::entry()]
    pub fn bmul<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        store::<E, BLOCK>(out, x * y, b);
    }

    #[wax_macro::entry()]
    pub fn bdiv<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        store::<E, BLOCK>(out, x / y, b);
    }

    #[wax_macro::entry()]
    pub fn bmax<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let yv: Tile<E, { [BLOCK] }> = max_tile(x, y);
        store::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn bmin<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let yv: Tile<E, { [BLOCK] }> = min_tile(x, y);
        store::<E, BLOCK>(out, yv, b);
    }

    #[wax_macro::entry()]
    pub fn eq<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let m: Tile<bool, { [BLOCK] }> = eq_tile(x, y);
        store_mask::<BLOCK>(out, m, b);
    }

    #[wax_macro::entry()]
    pub fn ne<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let m: Tile<bool, { [BLOCK] }> = ne_tile(x, y);
        store_mask::<BLOCK>(out, m, b);
    }

    #[wax_macro::entry()]
    pub fn le<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let m: Tile<bool, { [BLOCK] }> = le_tile(x, y);
        store_mask::<BLOCK>(out, m, b);
    }

    #[wax_macro::entry()]
    pub fn lt<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let m: Tile<bool, { [BLOCK] }> = lt_tile(x, y);
        store_mask::<BLOCK>(out, m, b);
    }

    #[wax_macro::entry()]
    pub fn ge<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let m: Tile<bool, { [BLOCK] }> = ge_tile(x, y);
        store_mask::<BLOCK>(out, m, b);
    }

    #[wax_macro::entry()]
    pub fn gt<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = lhs.partition(ts).load([b]);
        let y: Tile<E, { [BLOCK] }> = rhs.partition(ts).load([b]);
        let m: Tile<bool, { [BLOCK] }> = gt_tile(x, y);
        store_mask::<BLOCK>(out, m, b);
    }

    #[wax_macro::entry()]
    pub fn uneg_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        store_f::<E, BLOCK>(out, zero - x, blk);
    }

    #[wax_macro::entry()]
    pub fn usqr_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        store_f::<E, BLOCK>(out, x * x, blk);
    }

    #[wax_macro::entry()]
    pub fn urelu_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let yv: Tile<E, { [BLOCK] }> = max_tile(x, zero_e::<E, BLOCK>());
        store::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn uexp_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = exp(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn usqrt_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = sqrt(x, rounding::NearestEven, ftz::Disabled);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn urecip_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        store_f::<E, BLOCK>(out, one / x, blk);
    }

    #[wax_macro::entry()]
    pub fn usilu_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, ts);
        store_f::<E, BLOCK>(out, x * (one / (one + exp(zero - x))), blk);
    }

    #[wax_macro::entry()]
    pub fn uabs_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = absf(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn uceil_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let big = past_int_t::<BLOCK>(x);
        let t: Tile<f32, { [BLOCK] }> = trunc_t::<BLOCK>(x);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let hi = cmpf(x, t, predicate::GreaterThan, cmp_ordering::Ordered);
        let r: Tile<f32, { [BLOCK] }> = select(hi, t + one, t);
        let yv: Tile<f32, { [BLOCK] }> = select(big, x, r);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn ufloor_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let big = past_int_t::<BLOCK>(x);
        let t: Tile<f32, { [BLOCK] }> = trunc_t::<BLOCK>(x);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let lo = cmpf(x, t, predicate::LessThan, cmp_ordering::Ordered);
        let r: Tile<f32, { [BLOCK] }> = select(lo, t - one, t);
        let yv: Tile<f32, { [BLOCK] }> = select(big, x, r);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn ucos_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = cos(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn usin_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = sin(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn ulog_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = log(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn utanh_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let th: Tile<f32, { [BLOCK] }> = tanh_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, th, blk);
    }

    #[wax_macro::entry()]
    pub fn uerf_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = erf_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn uround_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = round_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn usign_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let (zero, one, mone) = ones_e::<E, BLOCK>();
        let gt = gt_tile(x, zero);
        let lt = lt_tile(x, zero);
        let yv: Tile<E, { [BLOCK] }> = select(gt, one, select(lt, mone, zero));
        store::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn ugelu_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let yv: Tile<f32, { [BLOCK] }> = gelu_t::<BLOCK>(x);
        store_f::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn ugelu_erf_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let x: Tile<f32, { [BLOCK] }> = convert_tile(g_a);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, ts);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, ts);
        let isq: Tile<f32, { [BLOCK] }> = constant(0.707_106_77f32, ts);
        let xs: Tile<f32, { [BLOCK] }> = x * isq;
        let yv: Tile<f32, { [BLOCK] }> = erf_t::<BLOCK>(xs);
        store_f::<E, BLOCK>(out, x * (one + yv) * half, blk);
    }

    #[wax_macro::entry()]
    pub fn badd_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        store::<E, BLOCK>(out, x + y, blk);
    }

    #[wax_macro::entry()]
    pub fn bsub_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        store::<E, BLOCK>(out, x - y, blk);
    }

    #[wax_macro::entry()]
    pub fn bmul_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        store::<E, BLOCK>(out, x * y, blk);
    }

    #[wax_macro::entry()]
    pub fn bdiv_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        store::<E, BLOCK>(out, x / y, blk);
    }

    #[wax_macro::entry()]
    pub fn bmax_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let yv: Tile<E, { [BLOCK] }> = max_tile(x, y);
        store::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn bmin_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let yv: Tile<E, { [BLOCK] }> = min_tile(x, y);
        store::<E, BLOCK>(out, yv, blk);
    }

    #[wax_macro::entry()]
    pub fn eq_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let m: Tile<bool, { [BLOCK] }> = eq_tile(x, y);
        store_mask::<BLOCK>(out, m, blk);
    }

    #[wax_macro::entry()]
    pub fn ne_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let m: Tile<bool, { [BLOCK] }> = ne_tile(x, y);
        store_mask::<BLOCK>(out, m, blk);
    }

    #[wax_macro::entry()]
    pub fn le_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let m: Tile<bool, { [BLOCK] }> = le_tile(x, y);
        store_mask::<BLOCK>(out, m, blk);
    }

    #[wax_macro::entry()]
    pub fn lt_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let m: Tile<bool, { [BLOCK] }> = lt_tile(x, y);
        store_mask::<BLOCK>(out, m, blk);
    }

    #[wax_macro::entry()]
    pub fn ge_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let m: Tile<bool, { [BLOCK] }> = ge_tile(x, y);
        store_mask::<BLOCK>(out, m, blk);
    }

    #[wax_macro::entry()]
    pub fn gt_s<E: ElementType, const BLOCK: i32>(
        lhs: &Tensor<E, { [-1] }>,
        rhs: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<u8, { [-1] }>,
    ) {
        let blk = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let y: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 1i32);
        let m: Tile<bool, { [BLOCK] }> = gt_tile(x, y);
        store_mask::<BLOCK>(out, m, blk);
    }

    #[wax_macro::entry()]
    pub fn ucopy<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let b = get_tile_block_id().0;
        let x: Tile<E, { [BLOCK] }> = inp.partition(ts).load([b]);
        let mut op: PartitionMut<E, { [BLOCK] }> = unsafe { out.partition_full_mut(ts) };
        unsafe { op.store(x, [b]) };
    }

    #[wax_macro::entry()]
    pub fn ucopy_s<E: ElementType, const BLOCK: i32>(
        inp: &Tensor<E, { [-1] }>,
        addr: &Tensor<i64, { [-1] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        out: &mut Tensor<E, { [-1] }>,
    ) {
        let ts = const_shape![BLOCK];
        let blk = get_tile_block_id().0;
        let g_a: Tile<E, { [BLOCK] }> = gather::<E, BLOCK>(addr, meta, blk, 0i32);
        let mut op: PartitionMut<E, { [BLOCK] }> = unsafe { out.partition_full_mut(ts) };
        unsafe { op.store(g_a, [blk]) };
    }
}

pub const MODULE_NAME: &str = "kernels";
pub const SOURCE_HASH: &str = kernels::SOURCE_HASH;

pub fn module_ast() -> ast::Module {
    kernels::__module_ast_self()
}
