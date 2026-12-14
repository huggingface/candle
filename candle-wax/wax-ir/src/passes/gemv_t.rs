//! GEMV_T, GEMM with `M = 1`: `C[1, N] = A[1, K] @ B[K, N]`.
//!
//! GEMM is shape-generic on `M`, so this pass is only applicable when `M` is provided (JIT).
//!
//! If the GEMM matches `A` is viewed as `[K, lanes]`, the accumulator is re-tiled to `[SG, lanes]`,
//! the `mma_f` is swapped with per-lane `mul`+`add` and a group `reduce`. All in wax IR.
//!
//! [`GemvTPass`] rewrites in place. Splitting K is a separate pass ([`super::split_k`]).

use super::gemm_analysis::{GemmAnalysis, GemmPattern};
pub use super::launch::{Launch, Tile, TileBlock};
use super::utils::{
    assume_bounded, bin, binf, bounded, const_i32, const_scalar, convert, emit_at, i32, load_view,
    make_token, partition_view, store_view, tensor_view_dyn, terminator, tile, tile_block_id,
};
use crate::attr::{Attribute, FloatBits};
use crate::build::{BlockId, OpId, Value};
use crate::builder::{OpBuilder, build_block_in};
use crate::location::Location;
use crate::opcode::Opcode;
use crate::types::{PaddingValue, ScalarType, TensorViewType, Type};
use pliron::context::{Context, Ptr};
use pliron::irbuild::match_rewrite::{
    MatchRewrite, MatchRewriter, RewriterOrder, apply_match_rewrite,
};
use pliron::irbuild::{IRStatus, inserter::Inserter, rewriter::Rewriter};
use pliron::operation::Operation;
use pliron::pass::{AnalysisManager, Pass, PassResult};

/// The specialisation's inputs. None is in the IR.
pub struct Facts {
    /// Pass fires only for `M = 1`.
    pub m: i64,
    pub n: i64,
    /// SIMD-group count chosen by caller. Not derived as `wax-ir` does not see the backend.
    pub sg: i32,
    /// SIMD width. Lanes in lockstep / columns per tile. Also not derived for same reason.
    pub lanes: i64,
    /// Row stride of `B` in elements. Module key uses contiguity, not stride values. Non-unit
    /// strides implies [`crate::DYNAMIC`] and must be provided by the caller.
    pub ldb: i64,
    /// Row stride of `C` in elements, for the same reason.
    pub ldc: i64,
    /// Split count
    pub splits: i32,
    /// Batch count. `1` is the plain `[1, K] @ [K, N]`.
    pub batch: i64,
    /// Batch strides of A.
    pub a_batch: i64,
    /// Batch strides of B.
    pub b_batch: i64,
    /// Batch strides of C.
    pub c_batch: i64,
}

impl Facts {
    /// Whether the realisation carries a batch axis.
    fn batched(&self) -> bool {
        self.batch > 1
    }

    /// `dims` with the batch axis in front, when there is one.
    fn outer<T: Copy + From<u8>>(&self, dims: &[T]) -> Vec<T> {
        if self.batched() {
            let mut v = vec![T::from(1u8)];
            v.extend_from_slice(dims);
            v
        } else {
            dims.to_vec()
        }
    }
}

/// The GEMV realisation as a [`Pass`]. It rewrites the recognised GEMM in place rather than
/// as a fresh module. Parameter list and caller bindings are untouched.
///
/// Single-pass only. Split-K is a later pass ([`super::split_k`]) based on the same stamp
/// this one carries over.
pub struct GemvTPass {
    facts: Facts,
}

impl GemvTPass {
    pub fn new(facts: Facts) -> Self {
        GemvTPass { facts }
    }
}

impl Pass for GemvTPass {
    fn name(&self) -> &str {
        "wax-gemv"
    }

    fn run(
        &mut self,
        op: OpId,
        ctx: &mut Context,
        analyses: &mut AnalysisManager,
    ) -> pliron::result::Result<PassResult> {
        let pattern = analyses
            .get_analysis::<GemmAnalysis>(op, ctx)?
            .pattern
            .clone();
        let Ok(p) = pattern else {
            return Ok(PassResult::default());
        };
        if !applies(ctx, &p, &self.facts) {
            return Ok(PassResult::default());
        }
        let Some([out, x, y]) = buffer_args(ctx, op) else {
            return Ok(PassResult::default());
        };
        // The store's token is the end of the chain
        if p.store.deref(ctx).get_num_results() > 0 && p.store.deref(ctx).get_result(0).is_used(ctx)
        {
            return Ok(PassResult::default());
        }

        let mut rw = GemvRewrite {
            p,
            facts: &self.facts,
            out,
            x,
            y,
            rewrote: false,
        };
        apply_match_rewrite(ctx, &mut rw, RewriterOrder::default(), op)?;
        if !rw.rewrote {
            return Ok(PassResult::default());
        }

        // Launch geometry stamped on the IR
        launch_for(&self.facts, Layout::of(&rw.p, &self.facts)).stamp(ctx, op);

        // Report change.
        let mut res = PassResult::default();
        res.ir_changed = IRStatus::Changed;
        Ok(res)
    }
}

/// Whether the realisation applies.
fn applies(ctx: &Context, p: &GemmPattern, facts: &Facts) -> bool {
    if facts.m != 1 || facts.sg < 1 || facts.lanes < 1 {
        return false;
    }
    // Requires row-major A.
    if p.trans_a {
        return false;
    }
    // The wax gemv_t kernel tiles N in lane-wide chunks. `N < lanes` does not apply.
    if facts.n < facts.lanes {
        return false;
    }
    // Validate K. Extract from const if present, otherwise dynamic/runtime, then check.
    match p.k() {
        Some(k) if k > 0 => {}
        Some(_) => return false,
        None => {
            if facts.batch <= 1 || trailing_extent(ctx, p.a_load).is_none() {
                return false;
            }
        }
    }
    // TODO: Supported types can be extended.
    let ok = |t: &ScalarType| matches!(t, ScalarType::F32 | ScalarType::F16 | ScalarType::BF16);
    ok(&p.elem_t) && ok(&p.dst_t)
}

/// One tile block per output-column block (`lanes` wide under `Nn`, `sg` under `Nt`).
fn launch_for(facts: &Facts, layout: Layout) -> Launch {
    let n = facts.n;
    let per_block = match layout {
        Layout::Nn => facts.lanes,
        Layout::Nt => facts.sg as i64,
    };
    Launch {
        block: TileBlock {
            x: (n as usize).div_ceil(per_block as usize),
            y: 1,
            z: 1,
        },
        tile: Tile(vec![facts.sg as usize, facts.lanes as usize]),
    }
}

/// Matches the recognised GEMM by identity and replaces it with a GEMV_T.
struct GemvRewrite<'a> {
    p: GemmPattern,
    facts: &'a Facts,
    out: Value,
    x: Value,
    y: Value,
    rewrote: bool,
}

impl MatchRewrite for GemvRewrite<'_> {
    fn r#match(&mut self, _ctx: &Context, op: OpId) -> bool {
        op == self.p.for_op && !self.rewrote
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rw: &mut MatchRewriter,
        _op: OpId,
    ) -> pliron::result::Result<()> {
        self.realise(ctx, rw)?;
        self.rewrote = true;
        Ok(())
    }
}

impl GemvRewrite<'_> {
    /// Emit the three dynamic tensor views, in the order `[out, x, y]`.
    ///
    /// Walks the tensors, marks axes that carry a runtime N, K or row stride, emits the view and
    /// stamps symbols the later passes read back.
    fn build_views(
        &self,
        ctx: &mut Context,
        rw: &mut MatchRewriter,
        l: Layout,
        k: i64,
        dyn_k: Option<Value>,
    ) -> pliron::result::Result<[EmittedView; 3]> {
        let p = &self.p;
        let e = p.elem_t.clone();
        let oe = p.dst_t.clone();
        let n = self.facts.n;
        let lanes = self.facts.lanes;
        let generic = self.facts.splits <= 1;
        let dyn_n = generic.then(|| trailing_extent(ctx, p.b_load)).flatten();
        // Axes shift by one when a batch dim leads.
        let batch_off = usize::from(self.facts.batched());
        let stride_at = |access, d: usize| {
            self.facts
                .batched()
                .then(|| SourceView::of(ctx, access).and_then(|s| s.stride(d)))
                .flatten()
        };
        let spec = |base, tv, access, n_axis, ld_axis: Option<usize>| ViewSpec {
            base,
            tv,
            batch_stride: stride_at(access, 0),
            n_axis,
            ld: ld_axis.and_then(|ax| stride_at(access, ax + batch_off).map(|v| (ax, v))),
        };
        // Where N and the row stride sit in `[out, x, y]`. `Nn` reduces along K and lays N out
        // as out's minor axis, `Nt` blocks along N instead and has no row stride.
        let (n_at, ld_at) = match l {
            Layout::Nn => ([Some(1), None, Some(1)], [Some(0), None, Some(0)]),
            Layout::Nt => ([Some(0); 3], [None; 3]),
        };
        let [out, x, y] = [
            spec(
                self.out,
                l.out_tv(self.facts, &oe, n, lanes),
                p.store,
                n_at[0],
                ld_at[0],
            ),
            spec(
                self.x,
                l.x_tv(self.facts, &e, k, n, lanes),
                p.a_load,
                n_at[1],
                ld_at[1],
            ),
            spec(
                self.y,
                l.y_tv(p.trans_b, self.facts, &e, k, n),
                p.b_load,
                n_at[2],
                ld_at[2],
            ),
        ];
        Ok([
            emit_view(ctx, rw, out, dyn_n, dyn_k, batch_off)?,
            emit_view(ctx, rw, x, dyn_n, dyn_k, batch_off)?,
            emit_view(ctx, rw, y, dyn_n, dyn_k, batch_off)?,
        ])
    }

    /// Emit the realisation around the recognised loop, then erase what it replaced.
    fn realise(&mut self, ctx: &mut Context, rw: &mut MatchRewriter) -> pliron::result::Result<()> {
        let p = &self.p;
        let e = p.elem_t.clone();
        let oe = p.dst_t.clone();
        let sg = self.facts.sg;
        // Extract dynamic and const K. One of them guaranteed to be present by [`applies`].
        let dyn_k = match p.k() {
            Some(_) => None,
            None => trailing_extent(ctx, p.a_load),
        };
        let k = p.k().unwrap_or(crate::DYNAMIC);
        let lanes = self.facts.lanes;
        let l = Layout::of(p, self.facts);
        let wide = [sg as i64, lanes];
        let acc = tile(&wide, ScalarType::F32);
        let trips = l.trips(k, sg, lanes);

        let [out, x, y] = self.build_views(ctx, rw, l, k, dyn_k)?;

        let (tok_out, tok_x, tok_y) = (
            make_token(ctx, rw)?,
            make_token(ctx, rw)?,
            make_token(ctx, rw)?,
        );
        let bid = tile_block_id(ctx, rw)?;
        let batched = self.facts.batched();
        let blk = assume_bounded(ctx, rw, bid[usize::from(batched)], 0, None)?;
        let bz = batched
            .then(|| assume_bounded(ctx, rw, bid[0], 0, None))
            .transpose()?;

        // `floor(k / sg)` whole tiles, and a single masked tile for the remainder.
        let peel = match dyn_k {
            Some(_) => true,
            None => k % sg as i64 != 0,
        };
        let lane_tile = self.facts.outer(&[sg, lanes as i32]);
        let pv_x = partition_view(ctx, rw, x.view, &lane_tile, &x.tv, Some(PaddingValue::Zero))?;
        let pv_y = partition_view(ctx, rw, y.view, &lane_tile, &y.tv, Some(PaddingValue::Zero))?;
        // Whole tiles are in range by construction, and require no padding / masking.
        let (pv_x_full, pv_y_full) = if peel {
            let xv = tensor_view_dyn(ctx, rw, self.x, &x.tv, &x.dyn_shape, &x.dyn_strides)?;
            let yv = tensor_view_dyn(ctx, rw, self.y, &y.tv, &y.dyn_shape, &y.dyn_strides)?;
            stamp_view(ctx, xv, &x.stamps);
            stamp_view(ctx, yv, &y.stamps);
            (
                partition_view(ctx, rw, xv, &lane_tile, &x.tv, None)?,
                partition_view(ctx, rw, yv, &lane_tile, &y.tv, None)?,
            )
        } else {
            (pv_x, pv_y)
        };
        let pv_out = partition_view(
            ctx,
            rw,
            out.view,
            &self.facts.outer(&l.out_tile(sg, lanes)),
            &out.tv,
            Some(PaddingValue::Zero),
        )?;

        let lo = const_i32(ctx, rw, 0)?;
        // Whole tiles when the tail is peeled, every tile otherwise.
        let full_trips = if peel { k / sg as i64 } else { trips };
        let hi = trip_count(ctx, rw, dyn_k, full_trips, sg, Round::Down)?;
        let step = const_i32(ctx, rw, 1)?;
        let acc0 = const_scalar(ctx, rw, &acc, ScalarType::F32, [0, 0, 0, 0])?;

        let after_prologue = rw.get_insertion_point();
        let load = |ctx: &mut Context,
                    rw: &mut MatchRewriter,
                    pv: Value,
                    i0: Value,
                    i1: Value,
                    t: Value| {
            let Some(b) = bz else {
                return load_view(ctx, rw, pv, &[i0, i1], t, &tile(&wide, e.clone()));
            };
            let loaded = load_view(
                ctx,
                rw,
                pv,
                &[b, i0, i1],
                t,
                &tile(&[1, wide[0], wide[1]], e.clone()),
            )?;
            Ok(emit_at(
                ctx,
                rw,
                Opcode::Reshape,
                &[loaded],
                &[tile(&wide, e.clone())],
                &[],
            )?[0])
        };

        // One K-tile loop body.
        // `Nn` loops down K and blocks along N, `Nt` the other way around.
        let body_with =
            |ctx: &mut Context, rw: &mut MatchRewriter, pvx, pvy, pred, offset: Option<Value>| {
                let (body, body_args) = build_block_in(ctx, &[i32(), acc.clone()])?;
                let (iv, carry) = (body_args[0], body_args[1]);
                let keep = rw.get_insertion_point();
                rw.set_insertion_point_to_block_end(body);
                let iv = match offset {
                    Some(o) => bin(ctx, rw, Opcode::AddI, iv, o)?,
                    None => iv,
                };
                let row = emit_at(
                    ctx,
                    rw,
                    Opcode::Assume,
                    &[iv],
                    &[i32()],
                    &[("predicate", pred)],
                )?[0];
                let row0 = const_i32(ctx, rw, 0)?;
                let (a_raw, b_raw) = match l {
                    Layout::Nn => (
                        load(ctx, rw, pvx, row, row0, tok_x)?,
                        load(ctx, rw, pvy, row, blk, tok_y)?,
                    ),
                    Layout::Nt => (
                        load(ctx, rw, pvx, blk, row, tok_x)?,
                        load(ctx, rw, pvy, blk, row, tok_y)?,
                    ),
                };
                // Accumulate in f32. Loaded values are widened as they arrive.
                let (a, b) = if e == ScalarType::F32 {
                    (a_raw, b_raw)
                } else {
                    (
                        convert(ctx, rw, a_raw, &acc)?,
                        convert(ctx, rw, b_raw, &acc)?,
                    )
                };
                let prod = binf(ctx, rw, Opcode::MulF, a, b)?;
                let sum = binf(ctx, rw, Opcode::AddF, carry, prod)?;
                terminator(ctx, rw, Opcode::Continue, &[sum])?;
                rw.set_insertion_point(keep);
                pliron::result::Result::Ok(body)
            };

        let main_pred = match dyn_k {
            None => bounded(0, Some((full_trips - 1).max(0))),
            Some(_) => bounded(0, None),
        };
        let body = body_with(ctx, rw, pv_x_full, pv_y_full, main_pred, None)?;
        rw.set_insertion_point(after_prologue);
        let (new_for, main_res) = acc_loop(ctx, rw, [lo, hi, step, acc0], &acc, body)?;
        carry_split_k_stamp(ctx, p.for_op, new_for);

        // The tail. `floor(k/sg) .. ceil(k/sg)`.
        let total = if peel {
            // The tail runs exactly one tile, at row `floor`.
            let tail_pred = match dyn_k {
                None => bounded(full_trips, Some(full_trips)),
                Some(_) => bounded(0, None),
            };
            let tail_body = body_with(ctx, rw, pv_x, pv_y, tail_pred, None)?;
            let ceil = trip_count(ctx, rw, dyn_k, trips, sg, Round::Up)?;
            acc_loop(ctx, rw, [hi, ceil, step, main_res], &acc, tail_body)?.1
        } else {
            main_res
        };

        let red = sum_reduce(ctx, rw, total, l, sg, lanes)?;
        let out_tile = l.out_tile(sg, lanes);
        let out_shape = [out_tile[0] as i64, out_tile[1] as i64];
        // `Nn` reshapes its `[lanes]` row to one element per lane.
        // `Nt` broadcasts its `[sg]` column across the lanes.
        // If the backend's lane-axis reduce leaves its results replicated then the `Nt` broadcast
        // can be compiled away completely.
        let rowtile = emit_at(
            ctx,
            rw,
            match l {
                Layout::Nn => Opcode::Reshape,
                Layout::Nt => Opcode::Broadcast,
            },
            &[red],
            &[tile(&out_shape, ScalarType::F32)],
            &[],
        )?[0];
        let value = if oe != ScalarType::F32 {
            emit_at(
                ctx,
                rw,
                Opcode::FToF,
                &[rowtile],
                &[tile(&out_shape, oe.clone())],
                &[],
            )?[0]
        } else {
            rowtile
        };
        let zero = const_i32(ctx, rw, 0)?;
        let (s0, s1) = match l {
            Layout::Nn => (zero, blk),
            Layout::Nt => (blk, zero),
        };
        match bz {
            Some(b) => {
                let lifted = emit_at(
                    ctx,
                    rw,
                    Opcode::Reshape,
                    &[value],
                    &[tile(&[1, out_shape[0], out_shape[1]], oe.clone())],
                    &[],
                )?[0];
                store_view(ctx, rw, lifted, pv_out, &[b, s0, s1], tok_out)?;
            }
            None => store_view(ctx, rw, value, pv_out, &[s0, s1], tok_out)?,
        }

        erase_replaced(ctx, rw, p.for_op, p.store);
        Ok(())
    }
}

/// Operand input for [`emit_view`].
struct ViewSpec {
    base: Value,
    tv: TensorViewType,
    /// Batch stride, always on axis 0.
    batch_stride: Option<Value>,
    /// Dynamic N axis, before batch offset.
    n_axis: Option<usize>,
    /// Dynamic row stride axis, with value.
    ld: Option<(usize, Value)>,
}

/// Tensor view this pass emits for an operand.
struct EmittedView {
    view: Value,
    tv: TensorViewType,
    stamps: Vec<(&'static str, usize)>,
    dyn_shape: Vec<Value>,
    dyn_strides: Vec<Value>,
}

/// Mark runtime N, K or row stride, emit view, and stamp symbols the later passes read back.
fn emit_view(
    ctx: &mut Context,
    rw: &mut MatchRewriter,
    mut s: ViewSpec,
    dyn_n: Option<Value>,
    dyn_k: Option<Value>,
    batch_off: usize,
) -> pliron::result::Result<EmittedView> {
    let mut shape: Vec<(usize, Value, &'static str)> = Vec::new();
    if let (Some(v), Some(ax)) = (dyn_n, s.n_axis) {
        let ax = ax + batch_off;
        s.tv.shape[ax] = crate::DYNAMIC;
        shape.push((ax, v, SYM_N));
    }
    // A dynamic K already reads `DYNAMIC` in the shape.
    if let Some(v) = dyn_k {
        for ax in 0..s.tv.shape.len() {
            if s.tv.shape[ax] == crate::DYNAMIC && !shape.iter().any(|(a, ..)| *a == ax) {
                shape.push((ax, v, SYM_K));
            }
        }
    }
    shape.sort_by_key(|(a, ..)| *a);
    let mut strides: Vec<(usize, Value)> = Vec::new();
    if let Some(v) = s.batch_stride {
        s.tv.strides[0] = crate::DYNAMIC;
        strides.push((0, v));
    }
    if let Some((ax, v)) = s.ld {
        let ax = ax + batch_off;
        s.tv.strides[ax] = crate::DYNAMIC;
        strides.push((ax, v));
    }
    strides.sort_by_key(|(a, _)| *a);
    let shape_vals: Vec<Value> = shape.iter().map(|(_, v, _)| *v).collect();
    let stride_vals: Vec<Value> = strides.iter().map(|(_, v)| *v).collect();
    let made = tensor_view_dyn(ctx, rw, s.base, &s.tv, &shape_vals, &stride_vals)?;
    let pairs: Vec<(&'static str, usize)> = shape.iter().map(|(ax, _, sym)| (*sym, *ax)).collect();
    stamp_view(ctx, made, &pairs);
    Ok(EmittedView {
        view: made,
        tv: s.tv,
        stamps: pairs,
        dyn_shape: shape_vals,
        dyn_strides: stride_vals,
    })
}

/// Append a `wax.for` accumulator at current insertion point.
///
/// `bounds` is `[lo, hi, step, init]`. Returns the op and its accumulator.
fn acc_loop(
    ctx: &mut Context,
    rw: &mut MatchRewriter,
    bounds: [Value; 4],
    acc: &Type,
    body: BlockId,
) -> pliron::result::Result<(OpId, Value)> {
    let (op, res) = OpBuilder::new(Opcode::For, Location::Unknown)
        .operands(bounds)
        .results(std::iter::once(acc.clone()))
        .region(vec![body])
        .build_in(ctx)?;
    rw.append_operation(ctx, op);
    Ok((op, res[0]))
}

enum Round {
    Down,
    Up,
}

/// `k / sg` as a value. Main loop bound is rounded down, tail loop bound rounds up.
fn trip_count(
    ctx: &mut Context,
    rw: &mut MatchRewriter,
    dyn_k: Option<Value>,
    baked: i64,
    sg: i32,
    round: Round,
) -> pliron::result::Result<Value> {
    let Some(kv) = dyn_k else {
        return const_i32(ctx, rw, baked);
    };
    let num = match round {
        Round::Down => kv,
        Round::Up => {
            let bump = const_i32(ctx, rw, sg as i64 - 1)?;
            bin(ctx, rw, Opcode::AddI, kv, bump)?
        }
    };
    let per = const_i32(ctx, rw, sg as i64)?;
    bin(ctx, rw, Opcode::DivI, num, per)
}

/// Sum partials along reduced axis.
fn sum_reduce(
    ctx: &mut Context,
    rw: &mut MatchRewriter,
    total: Value,
    l: Layout,
    sg: i32,
    lanes: i64,
) -> pliron::result::Result<Value> {
    let scalar_f32 = tile(&[], ScalarType::F32);
    let (body, args) = build_block_in(ctx, &[scalar_f32.clone(), scalar_f32])?;
    let keep = rw.get_insertion_point();
    rw.set_insertion_point_to_block_end(body);
    let comb = binf(ctx, rw, Opcode::AddF, args[0], args[1])?;
    terminator(ctx, rw, Opcode::Yield, &[comb])?;
    rw.set_insertion_point(keep);

    let (op, res) = OpBuilder::new(Opcode::Reduce, Location::Unknown)
        .operands([total])
        .results(std::iter::once(tile(
            &[l.red_extent(sg, lanes)],
            ScalarType::F32,
        )))
        .attr("dim", Attribute::i32(l.reduce_dim()))
        .attr(
            "identities",
            Attribute::Array(vec![Attribute::Float(
                FloatBits::new(0.0),
                Type::Scalar(ScalarType::F32),
            )]),
        )
        .region(vec![body])
        .build_in(ctx)?;
    rw.append_operation(ctx, op);
    Ok(res[0])
}

/// The three buffer parameters, if present.
fn buffer_args(ctx: &Context, func: OpId) -> Option<[Value; 3]> {
    use pliron::linked_list::ContainsLinkedList;
    use pliron::r#type::Typed;
    let region = func.deref(ctx).regions().next()?;
    let entry = region.deref(ctx).iter(ctx).next()?;
    let bufs: Vec<Value> = entry
        .deref(ctx)
        .arguments()
        .filter(|v| {
            matches!(
                crate::dialect::types::from_pliron(ctx, v.get_type(ctx)),
                Some(Type::Tile(t))
                    if t.shape.is_empty()
                        && matches!(t.element_type, crate::types::TileElementType::Pointer(_))
            )
        })
        .collect();
    bufs.try_into().ok()
}

/// The last dynamic dimension of a view.
fn trailing_extent(ctx: &Context, access: Ptr<Operation>) -> Option<Value> {
    let src = SourceView::of(ctx, access)?;
    let last = src.ty.shape.len().checked_sub(1)?;
    src.extent(last)
}

/// View a tensor reads through, with the values of dynamic dimensions.
pub(crate) struct SourceView {
    ty: TensorViewType,
    shape: Vec<Value>,
    strides: Vec<Value>,
}

impl SourceView {
    fn of(ctx: &Context, access: Ptr<Operation>) -> Option<Self> {
        use pliron::builtin::attributes::OperandSegmentSizesAttr;
        use pliron::builtin::op_interfaces::ATTR_KEY_OPERAND_SEGMENT_SIZES;
        use pliron::value::DefiningEntity;

        let defining_op = |v: Value, code: Opcode| -> Option<OpId> {
            if let DefiningEntity::Op(op) = v.defining_entity() {
                if crate::dialect::source::opcode_of(ctx, op) == Some(code) {
                    return Some(op);
                }
            }
            None
        };
        // Find partition view
        let part = access
            .deref(ctx)
            .operands()
            .find_map(|v| defining_op(v, Opcode::MakePartitionView))?;
        let tv_val = part.deref(ctx).operands().next()?;
        let view = defining_op(tv_val, Opcode::MakeTensorView)?;
        let Type::TensorView(ty) = crate::dialect::source::value_type(ctx, tv_val)? else {
            return None;
        };
        let sizes = view
            .deref(ctx)
            .attributes
            .get::<OperandSegmentSizesAttr>(&ATTR_KEY_OPERAND_SEGMENT_SIZES)?
            .0
            .clone();
        let base = *sizes.first()? as usize;
        let n_shape = *sizes.get(1)? as usize;
        let n_stride = *sizes.get(2)? as usize;
        let ops: Vec<Value> = view.deref(ctx).operands().collect();
        Some(SourceView {
            ty,
            shape: ops.get(base..base + n_shape)?.to_vec(),
            strides: ops.get(base + n_shape..base + n_shape + n_stride)?.to_vec(),
        })
    }

    /// Value of the `dim`th entry, if dynamic.
    fn nth_dynamic(decl: &[i64], dim: usize, vals: &[Value]) -> Option<Value> {
        // Ensure within bounds and dynamic.
        if decl.get(dim)? != &crate::DYNAMIC {
            return None;
        }
        let idx = decl[..dim].iter().filter(|&&d| d == crate::DYNAMIC).count();
        vals.get(idx).copied()
    }

    fn extent(&self, dim: usize) -> Option<Value> {
        Self::nth_dynamic(&self.ty.shape, dim, &self.shape)
    }

    fn stride(&self, dim: usize) -> Option<Value> {
        Self::nth_dynamic(&self.ty.strides, dim, &self.strides)
    }
}

/// Explicitly named extents so that they can be distinguished regardless of tensor layout.
/// For example `Nt` puts N at axis 0 of a `[N, lanes]`, where `M` usually resides.
const SYM_N: &str = "n";
const SYM_K: &str = "k";

/// Stamp helper. See [`super::view_extent::stamp`].
fn stamp_view(ctx: &Context, v: Value, pairs: &[(&'static str, usize)]) {
    if let pliron::value::DefiningEntity::Op(op) = v.defining_entity() {
        super::view_extent::stamp(ctx, op, pairs, &[]);
    }
}

/// Copy the split-K reduction stamp from the old loop to the new one.
fn carry_split_k_stamp(ctx: &Context, from: OpId, to: OpId) {
    use super::gemm_analysis::{ATTR_SPLIT_REDUCTION, ATTR_SPLIT_REDUCTION_K};
    use crate::dialect::attr_mirror::WaxAttr;
    for key in [&ATTR_SPLIT_REDUCTION, &ATTR_SPLIT_REDUCTION_K] {
        let got = from
            .deref(ctx)
            .attributes
            .get::<WaxAttr>(key)
            .map(|a| a.0.clone());
        if let Some(v) = got {
            crate::builder::set_op_attr_in(ctx, to, key, v);
        }
    }
}

/// Erase the recognised loop and epilogue.
fn erase_replaced(ctx: &mut Context, rw: &mut MatchRewriter, for_op: OpId, store: OpId) {
    // TODO: Another case for pliron's `dce`.

    let old_res = for_op.deref(ctx).get_result(0);
    let mut chain: Vec<OpId> = Vec::new();
    let mut stack = vec![old_res];
    while let Some(v) = stack.pop() {
        for u in v.uses(ctx).iter() {
            let op = u.user_op();
            if op == store || chain.contains(&op) {
                continue;
            }
            chain.push(op);
            let n = op.deref(ctx).get_num_results();
            stack.extend((0..n).map(|i| op.deref(ctx).get_result(i)));
        }
    }
    rw.erase_operation(ctx, store);
    loop {
        let mut erased = 0;
        chain.retain(|&op| {
            let n = op.deref(ctx).get_num_results();
            if (0..n).any(|i| op.deref(ctx).get_result(i).is_used(ctx)) {
                return true;
            }
            rw.erase_operation(ctx, op);
            erased += 1;
            false
        });
        if erased == 0 {
            break;
        }
    }
    let block = for_op.deref(ctx).get_parent_block();
    rw.erase_operation(ctx, for_op);
    erase_dead_prologue(ctx, rw, block);
}

/// Erase old GEMM prologue.
fn erase_dead_prologue(ctx: &mut Context, rw: &mut MatchRewriter, block: Option<BlockId>) {
    use pliron::linked_list::ContainsLinkedList;
    let Some(block) = block else { return };
    let pure = |c: Opcode| {
        matches!(
            c,
            Opcode::MakeTensorView
                | Opcode::MakePartitionView
                | Opcode::MakeStridedView
                | Opcode::MakeToken
                | Opcode::GetTileBlockId
                | Opcode::Assume
                | Opcode::Constant
        )
    };
    // Recursively remove ops.
    // TODO: Implement `SideEffects` on ops that have none so that we can use pliron's `dce`.
    loop {
        let ops: Vec<OpId> = block.deref(ctx).iter(ctx).collect();
        let mut erased = 0;
        for op in ops {
            if !crate::dialect::source::opcode_of(ctx, op).is_some_and(pure) {
                continue;
            }
            let (has_region, n) = {
                let o = op.deref(ctx);
                (o.regions().next().is_some(), o.get_num_results())
            };
            if has_region {
                continue;
            }
            if (0..n).any(|i| op.deref(ctx).get_result(i).is_used(ctx)) {
                continue;
            }
            rw.erase_operation(ctx, op);
            erased += 1;
        }
        if erased == 0 {
            return;
        }
    }
}

/// Indicates wether `C = A @ B` or `C = A @ B.t()`
///
/// The effect of the layout is which axis of the `[SG, lanes]` tile the lanes walk.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// B is `[K, N]` row-major. Lanes walk N, the loop walks K and sums partials down tile rows.
    Nn,
    /// B is `[N, K]` row-major. `A @ B.t()`. Lanes walk K, so that B is contiguous per lane.
    /// One tile row to one output column. Partials are sum reduced across lanes.
    Nt,
}

impl Layout {
    fn of(p: &GemmPattern, facts: &Facts) -> Layout {
        if p.trans_b && Self::applies_nt(p, facts) {
            Layout::Nt
        } else {
            Layout::Nn
        }
    }

    /// Whether the transposed spelling applies.
    fn applies_nt(p: &GemmPattern, facts: &Facts) -> bool {
        let Some(k) = p.k() else {
            return false;
        };
        k > 0 && facts.lanes > 0 && k % facts.lanes == 0 && facts.sg >= 1
    }

    /// Loop trips. `Nn` splits K across the tile's rows, `Nt` across its lanes.
    fn trips(self, k: i64, sg: i32, lanes: i64) -> i64 {
        match self {
            Layout::Nn => (k + sg as i64 - 1) / sg as i64,
            Layout::Nt => k / lanes,
        }
    }

    fn reduce_dim(self) -> i64 {
        match self {
            Layout::Nn => 0,
            Layout::Nt => 1,
        }
    }

    /// Elements the reduce leaves. One per output column the tile block owns.
    fn red_extent(self, sg: i32, lanes: i64) -> i64 {
        match self {
            Layout::Nn => lanes,
            Layout::Nt => sg as i64,
        }
    }

    /// Destination partition tile.
    fn out_tile(self, sg: i32, lanes: i64) -> [i32; 2] {
        match self {
            Layout::Nn => [1, lanes as i32],
            Layout::Nt => [sg, lanes as i32],
        }
    }

    /// The destination view. M = 1 aka one row.
    /// `Nn` is row-major `[1, n]`.
    /// `Nt`'s shape stems from what the reduce needs.
    fn out_tv(self, facts: &Facts, oe: &ScalarType, n: i64, lanes: i64) -> TensorViewType {
        let batched = |shape: Vec<i64>, strides: Vec<i64>| {
            if facts.batched() {
                let mut sh = vec![facts.batch];
                sh.extend(shape);
                let mut st = vec![facts.c_batch];
                st.extend(strides);
                (sh, st)
            } else {
                (shape, strides)
            }
        };
        match self {
            Layout::Nn => {
                let (shape, strides) = batched(vec![1, n], vec![facts.ldc, 1]);
                TensorViewType {
                    element_type: oe.clone(),
                    shape,
                    strides,
                }
            }
            // We use `[N, lanes]` with a lane stride = 0. This means all lanes of a tile
            // point to the same output column (of that group).
            // Note that a backend must ensure that this shape is handled correctly.
            // It may be beneficial to materialise the `[sg]` result as `[sg, lanes]`, signifying
            // that the reduce has placed the sum in all lanes of the group. A `[sg, 1]` tile
            // could produce silently incorrect values unless other measures have been taken
            // during lowering.
            Layout::Nt => {
                let (shape, strides) = batched(vec![n, lanes], vec![1, 0]);
                TensorViewType {
                    element_type: oe.clone(),
                    shape,
                    strides,
                }
            }
        }
    }

    /// A view. Replicates the one K-vector across the tile's other axis with a zero stride.
    /// Layout decides the axis.
    fn x_tv(self, facts: &Facts, e: &ScalarType, k: i64, n: i64, lanes: i64) -> TensorViewType {
        let (shape, strides) = match self {
            Layout::Nn => (vec![k, lanes], vec![1, 0]),
            Layout::Nt => (vec![n, k], vec![0, 1]),
        };
        let (shape, strides) = if facts.batched() {
            let mut sh = vec![facts.batch];
            sh.extend(shape);
            let mut st = vec![facts.a_batch];
            st.extend(strides);
            (sh, st)
        } else {
            (shape, strides)
        };
        TensorViewType {
            element_type: e.clone(),
            shape,
            strides,
        }
    }

    /// B view.
    /// `Nt` describes the shape as `[N, K]` (which is the actual shape), instead
    /// of `[K, N]`. Same bytes, but lane axis stride becomes 1.
    fn y_tv(self, trans_b: bool, facts: &Facts, e: &ScalarType, k: i64, n: i64) -> TensorViewType {
        let (shape, strides) = match self {
            Layout::Nn => (
                vec![k, n],
                if trans_b {
                    vec![1, facts.ldb]
                } else {
                    vec![facts.ldb, 1]
                },
            ),
            Layout::Nt => (vec![n, k], vec![facts.ldb, 1]),
        };
        let (shape, strides) = if facts.batched() {
            let mut sh = vec![facts.batch];
            sh.extend(shape);
            let mut st = vec![facts.b_batch];
            st.extend(strides);
            (sh, st)
        } else {
            (shape, strides)
        };
        TensorViewType {
            element_type: e.clone(),
            shape,
            strides,
        }
    }
}
