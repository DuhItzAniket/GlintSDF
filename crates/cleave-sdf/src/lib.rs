//! **CleaveSDF**: Lock-free ingress splitter and zero-allocation 2D Range-Doppler
//! baseband sensing pre-processor for 6G Integrated Sensing and Communications (ISAC).

pub mod dsp;
pub mod ingress;
pub mod pipeline;

pub use dsp::{DspConfig, RangeDopplerProcessor};
pub use ingress::{IngressDisposition, IngressMetrics, IngressMetricsSnapshot, IngressOutputs, IngressSplitter};
pub use pipeline::{CellIngressHandle, CleaveConfig, CleaveDspMetrics, CleavePipeline};
