#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[doc(hidden)]
pub extern crate alloc as __alloc;

pub mod col;
pub mod macros;
pub mod mat;
pub mod ops;
mod product;
#[cfg(feature = "serde")]
mod serialization;
pub mod solve;
mod structured;
pub mod tile;

use alloc::vec::Vec;
use gemmstone_core::KernelScalar;

pub use col::Col;
pub use gemmstone_core::{LayoutError, MatrixLayout, ShapeError};
pub use mat::Mat;
pub use structured::{OpView, SelfAdjointView, TriangularView};
pub use tile::{
    DEFAULT_TILE_SIZE_COMPLEX64, DEFAULT_TILE_SIZE_F32, DEFAULT_TILE_SIZE_F64, TileMat,
    default_tile_size, morton_encode,
};

fn zeroed_buffer<T: KernelScalar>(elements: usize) -> Result<Vec<T>, ShapeError> {
    let mut data = Vec::new();
    data.try_reserve_exact(elements)
        .map_err(|_| ShapeError::AllocationFailed { elements })?;
    data.resize(elements, T::ZERO);

    Ok(data)
}
