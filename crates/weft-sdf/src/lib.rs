//! **WeftSDF**: Concurrent multi-cell sensing fusion, $O(1)$ SAT 2D CA-CFAR +
//! ONNX Runtime (`ort`) 16×16 micro-Doppler inference, Constant-Velocity EKF
//! tracking with Hungarian assignment, and real-time alert emission.

#![forbid(unsafe_code)]

pub mod engine;
pub mod fusion;
pub mod inference;
pub mod sink;

pub use engine::{WeftConfig, WeftEngine, WeftMetrics};
pub use fusion::{
    default_urban_gnb_layout, EkfConfig, FusedTarget, GnbGeometry, MultiCellCorrelator,
    MultiTargetEkf, SpatialTrackTable, TrackEstimate, MAX_TRACKS,
};
pub use inference::{
    build_inference_engine, extract_micro_doppler_patch, CaCfar2DConfig, CaCfar2DEngine,
    CfarHeuristicEngine, InferenceError, OrtInferenceEngine, RawDetection, SensingInferenceEngine,
};
pub use sink::{AlertSink, ChannelAlertSink, UdpAlertSink};
