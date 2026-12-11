//! Rotary embedding (candle `rope`, not `rope_i`/`rope_thd`).

use wax_frontend::ast;

#[allow(unused_unsafe)]
#[wax_macro::module]
pub mod kernels {
    use cutile::core::*;

    #[wax_macro::entry()]
    pub fn rope<E: ElementType, const HALF: i32, const T: i32, const HT: i32>(
        x: &Tensor<E, { [-1, 2, HALF] }>,
        cos: &Tensor<E, { [-1, T, HALF] }>,
        sin: &Tensor<E, { [-1, T, HALF] }>,
        out: &mut Tensor<E, { [1, 2, HALF] }>,
    ) {
        let ts = const_shape![1, 1, 32];
        let cs = const_shape![1, 1, 32];
        let row = get_tile_block_id().0;
        let i_t = row % T;
        let i_b = row / HT;
        let chunks = HALF / 32i32;
        let xp = x.partition(ts);
        let cp = cos.partition(cs);
        let sp = sin.partition(cs);
        let mut op: PartitionMut<E, { [1, 1, 32] }> = unsafe { out.partition_full_mut(ts) };
        for c in 0i32..chunks {
            let a: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 0i32, c]));
            let b: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 1i32, c]));
            let cw: Tile<f32, { [1, 1, 32] }> = convert_tile(cp.load([i_b, i_t, c]));
            let sw: Tile<f32, { [1, 1, 32] }> = convert_tile(sp.load([i_b, i_t, c]));
            let oa: Tile<E, { [1, 1, 32] }> = convert_tile(a * cw - b * sw);
            let ob: Tile<E, { [1, 1, 32] }> = convert_tile(a * sw + b * cw);
            unsafe { op.store(oa, [row, 0i32, c]) };
            unsafe { op.store(ob, [row, 1i32, c]) };
        }
    }

    #[wax_macro::entry()]
    pub fn rope_padded<E: ElementType, const HALF: i32, const T: i32, const HT: i32>(
        x: &Tensor<E, { [-1, 2, HALF] }>,
        cos: &Tensor<E, { [-1, T, HALF] }>,
        sin: &Tensor<E, { [-1, T, HALF] }>,
        out: &mut Tensor<E, { [-1, 2, HALF] }>,
    ) {
        let ts = const_shape![1, 1, 32];
        let cs = const_shape![1, 1, 32];
        let row = get_tile_block_id().0;
        let i_t = row % T;
        let i_b = row / HT;
        let chunks = (HALF + 31i32) / 32i32;

        let xtok: Token = get_tensor_token(x);
        let xp: Partition<E, { [1, 1, 32] }> =
            unsafe { make_partition_view(x, ts, padding::Zero, dim_map::Identity, xtok) };
        let ctok: Token = get_tensor_token(cos);
        let cp: Partition<E, { [1, 1, 32] }> =
            unsafe { make_partition_view(cos, cs, padding::Zero, dim_map::Identity, ctok) };
        let stok: Token = get_tensor_token(sin);
        let sp: Partition<E, { [1, 1, 32] }> =
            unsafe { make_partition_view(sin, cs, padding::Zero, dim_map::Identity, stok) };
        let otok: Token = get_tensor_token(out);
        let mut op: PartitionMut<E, { [1, 1, 32] }> =
            unsafe { make_partition_view_mut(out, ts, padding::Zero, otok) };

        for c in 0i32..chunks {
            let a: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 0i32, c]));
            let b: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 1i32, c]));
            let cw: Tile<f32, { [1, 1, 32] }> = convert_tile(cp.load([i_b, i_t, c]));
            let sw: Tile<f32, { [1, 1, 32] }> = convert_tile(sp.load([i_b, i_t, c]));
            let oa: Tile<E, { [1, 1, 32] }> = convert_tile(a * cw - b * sw);
            let ob: Tile<E, { [1, 1, 32] }> = convert_tile(a * sw + b * cw);
            unsafe { op.store(oa, [row, 0i32, c]) };
            unsafe { op.store(ob, [row, 1i32, c]) };
        }
    }
}

pub const MODULE_NAME: &str = "kernels";
pub const ENTRY: &str = "rope";
pub const ENTRY_PADDED: &str = "rope_padded";
pub const SOURCE_HASH: &str = kernels::SOURCE_HASH;

pub fn entry_for(half: usize) -> &'static str {
    if half % 32 == 0 { ENTRY } else { ENTRY_PADDED }
}

pub fn module_ast() -> ast::Module {
    kernels::__module_ast_self()
}
