//! Concurrent WeftSDF worker engine integrating `DelayDopplerMap` ingestion,
//! AI inference (`ort` / CFAR fallback), multi-cell fusion, spatial tracking,
//! and low-latency alert emission.

use crate::fusion::{default_urban_gnb_layout, GnbGeometry, MultiCellCorrelator, SpatialTrackTable};
use crate::inference::SensingInferenceEngine;
use crate::sink::AlertSink;
use crossbeam_channel::Receiver;
use glint_proto::{now_ns, DelayDopplerMap, SpatialAlert};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Configuration for [`WeftEngine`].
#[derive(Debug, Clone)]
pub struct WeftConfig {
    pub gnbs: Vec<GnbGeometry>,
    /// Multi-cell correlation window in nanoseconds (default: 20 ms).
    pub correlation_window_ns: u64,
    /// Minimum number of time-aligned cells required before emitting a fused alert.
    pub min_cells_for_fusion: usize,
    /// Track association radius in meters.
    pub association_gate_m: f32,
    /// Track expiration timeout in nanoseconds.
    pub track_timeout_ns: u64,
    /// Optional CPU core index to pin the inference/fusion thread onto.
    pub pin_core_idx: Option<usize>,
}

impl WeftConfig {
    pub fn for_cells(num_cells: usize) -> Self {
        Self {
            gnbs: default_urban_gnb_layout(num_cells),
            correlation_window_ns: 20_000_000,
            min_cells_for_fusion: num_cells.clamp(1, 2),
            association_gate_m: 8.0,
            track_timeout_ns: 5_000_000_000,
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
                let mut tracks = SpatialTrackTable::new(
                    config.association_gate_m,
                    config.track_timeout_ns,
                );
                let mut next_alert_id = 1u64;

                loop {
                    match map_rx.recv_timeout(std::time::Duration::from_millis(2)) {
                        Ok(map) => {
                            m.maps_received.fetch_add(1, Ordering::Relaxed);
                            if let Some(det) = engine.infer(&map) {
                                m.detections_made.fetch_add(1, Ordering::Relaxed);
                                if let Some(fused) = correlator.push(det, map.timestamps) {
                                    let infer_done_ns = now_ns();
                                    let (track_id, px, py, vx, vy) =
                                        tracks.update(&fused, infer_done_ns);

                                    let mut ts = fused.timestamps;
                                    ts.t_weft_infer_done_ns = infer_done_ns;

                                    let alert = SpatialAlert {
                                        alert_id: next_alert_id,
                                        track_id,
                                        contributing_cells_mask: fused.contributing_cells_mask,
                                        target_class: fused.target_class as u8,
                                        _pad: [0; 3],
                                        confidence: fused.confidence,
                                        range_m: fused.range_m,
                                        pos_x_m: px,
                                        pos_y_m: py,
                                        vel_x_mps: vx,
                                        vel_y_mps: vy,
                                        speed_mps: (vx * vx + vy * vy).sqrt(),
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
