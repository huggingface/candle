//! Named view extents.
//!
//! Usually promoted extents are read by position against the natural tensor layout. However
//! a pass that builds its own views may not follow that pattern. Using symbolic / named view
//! extents lets us bypass this limitation.

use crate::OpId;
use crate::attr::Attribute;
use crate::dialect::attr_mirror::WaxAttr;
use pliron::context::Context;

pliron::dict_key!(
    /// `{symbol -> view dim}` for the dynamic extents of a `wax.make_tensor_view` a pass built.
    ATTR_VIEW_EXTENTS,
    "wax_view_extents"
);

pliron::dict_key!(
    /// Symbols from [`ATTR_VIEW_EXTENTS`] that vary per call, so the extent must stay a runtime
    /// argument. Promoting one to a function constant would be a fresh pipeline per value.
    ATTR_VIEW_EXTENTS_RUNTIME,
    "wax_view_extents_runtime"
);

/// Stamp `(symbol, view dim)` pairs onto `op`, marking `runtime` symbols as per-call.
pub fn stamp(ctx: &Context, op: OpId, pairs: &[(&str, usize)], runtime: &[&str]) {
    if pairs.is_empty() {
        return;
    }
    let dict = pairs
        .iter()
        .map(|(s, d)| ((*s).to_string(), Attribute::i32(*d as i64)))
        .collect();
    crate::builder::set_op_attr_in(ctx, op, &ATTR_VIEW_EXTENTS, Attribute::Dictionary(dict));
    let rt: Vec<Attribute> = runtime
        .iter()
        .filter(|s| pairs.iter().any(|(p, _)| p == *s))
        .map(|s| Attribute::String((*s).to_string()))
        .collect();
    if !rt.is_empty() {
        crate::builder::set_op_attr_in(ctx, op, &ATTR_VIEW_EXTENTS_RUNTIME, Attribute::Array(rt));
    }
}

/// The symbol a realisation gave view dim `dim` of `op`, if it stamped one.
pub fn symbol_of(ctx: &Context, op: OpId, dim: usize) -> Option<String> {
    let a = op
        .deref(ctx)
        .attributes
        .get::<WaxAttr>(&ATTR_VIEW_EXTENTS)
        .map(|a| a.0.clone())?;
    let Attribute::Dictionary(kv) = a else {
        return None;
    };
    kv.into_iter().find_map(|(s, v)| match v {
        Attribute::Integer(d, _) if usize::try_from(d) == Ok(dim) => Some(s),
        _ => None,
    })
}

/// Whether `op` stamped any extent as varying per call.
pub fn has_runtime_extent(ctx: &Context, op: OpId) -> bool {
    op.deref(ctx)
        .attributes
        .get::<WaxAttr>(&ATTR_VIEW_EXTENTS_RUNTIME)
        .is_some()
}
