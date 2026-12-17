//! Shared zero-copy `bytemuck::Pod` binary frame schemas and nanosecond timestamping for GlintSDF.
#![forbid(unsafe_code)]

pub mod clock;
pub mod frames;

pub use clock::{init_clock, now_ns};
pub use frames::*;
