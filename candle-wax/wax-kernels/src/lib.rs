//! Collection of wax kernels, shared by the backends that compile them.

pub mod copy2d;
pub mod elementwise;
pub mod gemm;
pub mod gemv;
pub mod rms_norm;
pub mod rope;
pub mod sdpa;
pub mod splitk_reduce;
