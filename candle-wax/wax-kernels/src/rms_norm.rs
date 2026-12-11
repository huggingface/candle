//! `y = x * rsqrt(mean(x^2) + eps) * w` over the last dim.

use wax_frontend::ast;

#[allow(unused_unsafe)]
#[wax_macro::module]
pub mod kernels {
    use cutile::core::*;

    #[wax_macro::entry()]
    pub fn rms_norm<E: ElementType, const N: i32, const BLOCK: i32>(
        x: &Tensor<E, { [-1, N] }>,
        w: &Tensor<E, { [-1] }>,
        eps_meta: &Tensor<f32, { [-1] }>,
        out: &mut Tensor<E, { [1, N] }>,
    ) {
        let tile_shape = const_shape![1, BLOCK];
        let row = get_tile_block_id().0;
        let num_chunks = N / BLOCK;

        let x_part = x.partition(tile_shape);
        let mut rms: Tile<f32, { [1, BLOCK] }> = constant(0.0f32, tile_shape);
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            rms = rms + tx * tx;
        }

        let msum: Tile<f32, { [1] }> = reduce_sum(rms, 1i32);
        let n: f32 = convert_scalar(N);
        let one: f32 = convert_scalar(1.0f32);
        let msum_s: f32 = tile_to_scalar(msum.reshape(const_shape![]));
        let mean_sq: f32 = msum_s / n;
        let eps: f32 =
            tile_to_scalar(load_tile(eps_meta, const_shape![1], [0i32]).reshape(const_shape![]));
        let denom: Tile<f32, { [1, BLOCK] }> =
            broadcast_scalar(mean_sq, tile_shape) + broadcast_scalar(eps, tile_shape);
        let recip: Tile<f32, { [1, BLOCK] }> = broadcast_scalar(one, tile_shape) / denom;
        let inv: Tile<f32, { [1, BLOCK] }> = sqrt(recip, rounding::NegativeInf, ftz::Disabled);

        let w_part = w.partition(const_shape![BLOCK]);
        let mut out_part: PartitionMut<E, { [1, BLOCK] }> =
            unsafe { out.partition_full_mut(tile_shape) };
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            let tw: Tile<f32, { [1, BLOCK] }> = convert_tile(w_part.load([j]).reshape(tile_shape));
            let y: Tile<E, { [1, BLOCK] }> = convert_tile(tx * inv * tw);
            unsafe { out_part.store(y, [row, j]) };
        }
    }

    #[wax_macro::entry()]
    pub fn rms_norm_padded<E: ElementType, const N: i32, const BLOCK: i32>(
        x: &Tensor<E, { [-1, N] }>,
        w: &Tensor<E, { [-1] }>,
        eps_meta: &Tensor<f32, { [-1] }>,
        out: &mut Tensor<E, { [-1, N] }>,
    ) {
        let tile_shape = const_shape![1, BLOCK];
        let row = get_tile_block_id().0;
        let num_chunks = (N + BLOCK - 1i32) / BLOCK;

        let xtok: Token = get_tensor_token(x);
        let x_part: Partition<E, { [1, BLOCK] }> =
            unsafe { make_partition_view(x, tile_shape, padding::Zero, dim_map::Identity, xtok) };
        let mut rms: Tile<f32, { [1, BLOCK] }> = constant(0.0f32, tile_shape);
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            rms = rms + tx * tx;
        }

        let msum: Tile<f32, { [1] }> = reduce_sum(rms, 1i32);
        let n: f32 = convert_scalar(N);
        let one: f32 = convert_scalar(1.0f32);
        let msum_s: f32 = tile_to_scalar(msum.reshape(const_shape![]));
        let mean_sq: f32 = msum_s / n;
        let eps: f32 =
            tile_to_scalar(load_tile(eps_meta, const_shape![1], [0i32]).reshape(const_shape![]));
        let denom: Tile<f32, { [1, BLOCK] }> =
            broadcast_scalar(mean_sq, tile_shape) + broadcast_scalar(eps, tile_shape);
        let recip: Tile<f32, { [1, BLOCK] }> = broadcast_scalar(one, tile_shape) / denom;
        let inv: Tile<f32, { [1, BLOCK] }> = sqrt(recip, rounding::NegativeInf, ftz::Disabled);

        let wtok: Token = get_tensor_token(w);
        let w_part: Partition<E, { [BLOCK] }> = unsafe {
            make_partition_view(
                w,
                const_shape![BLOCK],
                padding::Zero,
                dim_map::Identity,
                wtok,
            )
        };
        let otok: Token = get_tensor_token(out);
        let mut out_part: PartitionMut<E, { [1, BLOCK] }> =
            unsafe { make_partition_view_mut(out, tile_shape, padding::Zero, otok) };
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            let tw: Tile<f32, { [1, BLOCK] }> = convert_tile(w_part.load([j]).reshape(tile_shape));
            let y: Tile<E, { [1, BLOCK] }> = convert_tile(tx * inv * tw);
            unsafe { out_part.store(y, [row, j]) };
        }
    }
}

pub const MODULE_NAME: &str = "kernels";
pub const ENTRY: &str = "rms_norm";
pub const ENTRY_PADDED: &str = "rms_norm_padded";
pub const SOURCE_HASH: &str = kernels::SOURCE_HASH;

pub fn entry_for(n: usize, block: usize) -> &'static str {
    if n % block == 0 { ENTRY } else { ENTRY_PADDED }
}

pub fn module_ast() -> ast::Module {
    kernels::__module_ast_self()
}
