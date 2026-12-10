//! **WeftSDF**: Concurrent multi-cell sensing fusion, ONNX Runtime (`ort`) / CFAR
//! spatial AI inference, lock-free tracking, and real-time alert emission.

pub mod engine;
pub mod fusion;
pub mod inference;
pub mod sink;

pub use engine::{WeftConfig, WeftEngine, WeftMetrics};
pub use fusion::{default_urban_gnb_layout, FusedTarget, GnbGeometry, MultiCellCorrelator, SpatialTrackTable};
pub use inference::{
    build_inference_engine, CfarHeuristicEngine, InferenceError, OrtInferenceEngine, RawDetection,
    SensingInferenceEngine,
};
pub use sink::{AlertSink, ChannelAlertSink, UdpAlertSink};
