//! 2D copy `out[i*dst_s + j] = src[i*src_s + j]` for `i < d1`, `j < d2`.
//! Copy is type agnostic as we only need to know type width.

use wax_frontend::ast;

#[allow(unused_unsafe)]
#[wax_macro::module]
pub mod kernels {
    use cutile::core::*;

    #[wax_macro::entry()]
    pub fn copy2d<E: ElementType, const BLOCK: i32>(
        src: &Tensor<E, { [-1, -1] }>,
        out: &mut Tensor<E, { [-1, -1] }>,
    ) {
        let ts = const_shape![1, BLOCK];
        let (c, row, _) = get_tile_block_id();
        let sp = src.partition(ts);
        let mut op: PartitionMut<E, { [1, BLOCK] }> = unsafe { out.partition_full_mut(ts) };
        let t: Tile<E, { [1, BLOCK] }> = sp.load([row, c]);
        unsafe { op.store(t, [row, c]) };
    }

    #[wax_macro::entry()]
    pub fn copy2d_padded<E: ElementType, const BLOCK: i32>(
        src: &Tensor<E, { [-1, -1] }>,
        out: &mut Tensor<E, { [-1, -1] }>,
    ) {
        let ts = const_shape![1, BLOCK];
        let (c, row, _) = get_tile_block_id();
        let stok: Token = get_tensor_token(src);
        let sp: Partition<E, { [1, BLOCK] }> =
            unsafe { make_partition_view(src, ts, padding::Zero, dim_map::Identity, stok) };
        let otok: Token = get_tensor_token(out);
        let mut op: PartitionMut<E, { [1, BLOCK] }> =
            unsafe { make_partition_view_mut(out, ts, padding::Zero, otok) };
        let t: Tile<E, { [1, BLOCK] }> = sp.load([row, c]);
        unsafe { op.store(t, [row, c]) };
    }
}

pub const MODULE_NAME: &str = "kernels";
pub const ENTRY: &str = "copy2d";
pub const ENTRY_PADDED: &str = "copy2d_padded";
pub const SOURCE_HASH: &str = kernels::SOURCE_HASH;

pub fn module_ast() -> ast::Module {
    kernels::__module_ast_self()
}

pub fn entry_for(d2: usize, bk: usize) -> &'static str {
    if d2 % bk == 0 { ENTRY } else { ENTRY_PADDED }
}

/// Which type to use in copy for provided width.
pub fn dtype_for_width(width: usize) -> Option<&'static str> {
    Some(match width {
        1 => "u8",
        2 => "u16",
        4 => "u32",
        8 => "u64",
        _ => return None,
    })
}
