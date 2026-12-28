//! Thin Huawei Ascend CANN backend backed by `velta-cann` (zero compile-time SDK dependency).

mod device;
mod ops;
mod spatial;
mod storage;
mod utils;

pub use device::CannDevice;
pub use storage::CannStorage;

use crate::Error;

#[derive(thiserror::Error, Debug)]
pub enum CannError {
    #[error("{0}")]
    Runtime(#[from] velta_cann::CannError),
    #[error("{0}")]
    Message(String),
}

impl From<String> for CannError {
    fn from(msg: String) -> Self {
        Self::Message(msg)
    }
}

pub(super) fn map_err(err: velta_cann::CannError) -> Error {
    Error::Cann(CannError::Runtime(err))
}

pub(super) fn cann_msg(msg: impl Into<String>) -> Error {
    Error::Cann(CannError::Message(msg.into()))
}
