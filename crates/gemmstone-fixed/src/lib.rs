#![no_std]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[cfg(test)]
extern crate std;

mod fixed;

pub use fixed::{Lu, SolveError, Unchecked, Validated};
