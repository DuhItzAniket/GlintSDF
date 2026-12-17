//! **CleaveSDF**: Lock-free ingress splitter and zero-allocation 2D Range-Doppler
//! baseband sensing pre-processor (`#![forbid(unsafe_code)]`) for 6G ISAC.
#![forbid(unsafe_code)]

pub mod dsp;
pub mod ingress;
pub mod pipeline;

pub use dsp::{estimate_ula_aoa_deg, DspConfig, RangeDopplerProcessor};
pub use ingress::{
    IngressDisposition, IngressMetrics, IngressMetricsSnapshot, IngressOutputs, IngressSplitter,
};
pub use pipeline::{CellIngressHandle, CleaveConfig, CleaveDspMetrics, CleavePipeline};
