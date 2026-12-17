//! Concurrent WeftSDF worker engine integrating `DelayDopplerMap` ingestion,
//! multi-target 2D CA-CFAR + ONNX micro-Doppler inference, multi-cell fusion,
//! Constant-Velocity EKF tracking, and low-latency alert emission.

use crate::fusion::{
    default_urban_gnb_layout, EkfConfig, FusedTarget, GnbGeometry, MultiCellCorrelator,
    MultiTargetEkf, TrackEstimate, MAX_TRACKS,
};
use crate::inference::{RawDetection, SensingInferenceEngine};
use crate::sink::AlertSink;
use crossbeam_channel::Receiver;
use glint_proto::{now_ns, DelayDopplerMap, SpatialAlert, MAX_TARGETS_PER_CPI, NUM_DOPPLER_BINS};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Configuration for [`WeftEngine`].
#[derive(Debug, Clone)]
pub struct WeftConfig {
    pub gnbs: Vec<GnbGeometry>,
    /// Multi-cell correlation window in nanoseconds (default: 20 ms).
    pub correlation_window_ns: u64,
    /// Minimum number of time-aligned cells required before emitting a fused epoch.
    pub min_cells_for_fusion: usize,
    /// Track association Euclidean cap in meters.
    pub association_gate_m: f32,
    /// Track expiration timeout in nanoseconds.
    pub track_timeout_ns: u64,
    /// Constant-Velocity EKF tuning parameters.
    pub ekf: EkfConfig,
    /// Optional CPU core index to pin the inference/fusion thread onto.
    pub pin_core_idx: Option<usize>,
}

impl WeftConfig {
    pub fn for_cells(num_cells: usize) -> Self {
        Self {
            gnbs: default_urban_gnb_layout(num_cells),
            correlation_window_ns: 200_000_000,
            min_cells_for_fusion: num_cells.clamp(1, 4),
            association_gate_m: 6.5,
            track_timeout_ns: 5_000_000_000,
            ekf: EkfConfig::default(),
            pin_core_idx: None,
        }
    }
}

/// Lock-free runtime counters for WeftSDF.
#[derive(Debug, Default)]
pub struct WeftMetrics {
    pub maps_received: AtomicU64,
    pub detections_made: AtomicU64,
    pub alerts_emitted: AtomicU64,
}

/// Running WeftSDF background inference & fusion worker.
pub struct WeftEngine {
    stop_flag: Arc<AtomicBool>,
    metrics: Arc<WeftMetrics>,
    worker: Option<JoinHandle<()>>,
}

impl WeftEngine {
    /// Spawns the WeftSDF worker consuming `map_rx` and emitting `SpatialAlert`s to `sink`.
    pub fn spawn(
        config: WeftConfig,
        map_rx: Receiver<DelayDopplerMap>,
        mut engine: Box<dyn SensingInferenceEngine>,
        mut sink: Box<dyn AlertSink>,
    ) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let metrics = Arc::new(WeftMetrics::default());

        let stop = Arc::clone(&stop_flag);
        let m = Arc::clone(&metrics);

        let handle = thread::Builder::new()
            .name("weft-sdf-infer".to_string())
            .spawn(move || {
                if let Some(core_idx) = config.pin_core_idx {
                    if let Some(cores) = core_affinity::get_core_ids() {
                        if !cores.is_empty() {
                            let _ = core_affinity::set_for_current(cores[core_idx % cores.len()]);
                        }
                    }
                }

                let mut correlator = MultiCellCorrelator::new(
                    config.gnbs,
                    config.correlation_window_ns,
                    config.min_cells_for_fusion,
                );
                let mut ekf_cfg = config.ekf;
                ekf_cfg.association_gate_m = config.association_gate_m;
                ekf_cfg.track_timeout_ns = config.track_timeout_ns;
                let mut tracker = MultiTargetEkf::with_config(ekf_cfg);

                let mut det_buf = [RawDetection::default(); MAX_TARGETS_PER_CPI];
                let mut fused_buf = [FusedTarget::default(); MAX_TARGETS_PER_CPI];
                let mut track_buf = [TrackEstimate::default(); MAX_TRACKS];
                let mut next_alert_id = 1u64;

                loop {
                    match map_rx.recv_timeout(std::time::Duration::from_millis(2)) {
                        Ok(map) => {
                            m.maps_received.fetch_add(1, Ordering::Relaxed);
                            let n_det = engine.infer_multi(&map, &mut det_buf);
                            if n_det > 0 {
                                m.detections_made.fetch_add(n_det as u64, Ordering::Relaxed);
                            }

                            let cpi_epoch = map.frame_seq / (NUM_DOPPLER_BINS as u32);
                            if let Some(n_fused) = correlator.push_multi(
                                map.cell_id,
                                cpi_epoch,
                                &det_buf[..n_det],
                                map.timestamps,
                                &mut fused_buf,
                            ) {
                                let infer_done_ns = now_ns();
                                let n_tracks = tracker.update_epoch(
                                    cpi_epoch,
                                    &fused_buf[..n_fused],
                                    infer_done_ns,
                                    &mut track_buf,
                                );

                                for est in &track_buf[..n_tracks] {
                                    if est.track_confirmed == 0 {
                                        continue;
                                    }
                                    let mut ts = est.timestamps;
                                    if ts.t_rf_ingress_ns == 0 {
                                        ts = map.timestamps;
                                    }
                                    ts.t_weft_infer_done_ns = infer_done_ns;

                                    let alert = SpatialAlert {
                                        alert_id: next_alert_id,
                                        track_id: est.track_id,
                                        contributing_cells_mask: est.contributing_cells_mask,
                                        target_class: est.target_class as u8,
                                        track_confirmed: est.track_confirmed,
                                        _pad: [0; 2],
                                        confidence: est.confidence,
                                        range_m: est.range_m,
                                        pos_x_m: est.pos_x_m,
                                        pos_y_m: est.pos_y_m,
                                        vel_x_mps: est.vel_x_mps,
                                        vel_y_mps: est.vel_y_mps,
                                        speed_mps: est.speed_mps,
                                        aoa_deg: est.aoa_deg,
                                        pos_std_m: est.pos_std_m,
                                        timestamps: ts,
                                    };
                                    next_alert_id += 1;
                                    sink.emit(alert);
                                    m.alerts_emitted.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                            if stop.load(Ordering::Acquire) {
                                break;
                            }
                        }
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .expect("failed to spawn weft-sdf worker thread");

        Self {
            stop_flag,
            metrics,
            worker: Some(handle),
        }
    }

    pub fn metrics(&self) -> Arc<WeftMetrics> {
        Arc::clone(&self.metrics)
    }

    pub fn shutdown(mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
