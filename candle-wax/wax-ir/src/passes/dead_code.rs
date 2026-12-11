//! Erasing IR nothing consumes.

use crate::build::OpId;
use crate::dialect::source::opcode_of;
use crate::opcode::Opcode;
use crate::passes::utils::for_each_block;
use pliron::context::Context;
use pliron::operation::Operation;

/// Ops with no side effect. Pure ops with no reads can be safely erased.
fn pure(c: Opcode) -> bool {
    matches!(
        c,
        Opcode::Constant | Opcode::MakeToken | Opcode::Assume | Opcode::GetTileBlockId
    )
}

/// Erase pure ops nothing consumes, over the whole function.
// TODO: pliron pass?
pub fn erase_orphan_constants(ctx: &mut Context, func: OpId) {
    // Erasing one orphan can orphan the next, so sweep to a fixpoint.
    loop {
        let mut dead: Vec<OpId> = Vec::new();
        for_each_block(ctx, func, &mut |ops| {
            for &op in ops {
                if !opcode_of(ctx, op).is_some_and(pure) {
                    continue;
                }
                let n = op.deref(ctx).get_num_results();
                if n > 0 && (0..n).all(|i| !op.deref(ctx).get_result(i).is_used(ctx)) {
                    dead.push(op);
                }
            }
        });
        if dead.is_empty() {
            return;
        }
        for op in dead {
            Operation::erase(op, ctx);
        }
    }
}
