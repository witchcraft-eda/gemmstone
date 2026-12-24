#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod fixed;

pub use fixed::{Lu, SolveError};
