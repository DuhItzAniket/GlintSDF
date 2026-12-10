//! Shared zero-copy binary frame schemas and nanosecond timestamping for GlintSDF.

pub mod clock;
pub mod frames;

pub use clock::{init_clock, now_ns};
pub use frames::*;
