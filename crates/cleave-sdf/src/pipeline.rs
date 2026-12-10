//! Multi-cell CleaveSDF pipeline coordinating lock-free ingress splitters and
//! pinned zero-allocation 2D Range-Doppler DSP worker threads.

use crate::dsp::{DspConfig, RangeDopplerProcessor};
use crate::ingress::{IngressMetrics, IngressSplitter};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use glint_proto::{DelayDopplerMap, RadioFrame};
use rtrb::Consumer;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Configuration for a multi-cell [`CleavePipeline`].
#[derive(Debug, Clone)]
pub struct CleaveConfig {
    pub num_cells: usize,
    pub comm_ring_capacity: usize,
    pub sensing_queue_capacity: usize,
    pub output_map_capacity: usize,
    pub dsp: DspConfig,
    pub pin_cores: bool,
}

impl Default for CleaveConfig {
    fn default() -> Self {
        Self {
            num_cells: 4,
            comm_ring_capacity: 1024,
            sensing_queue_capacity: 256,
            output_map_capacity: 128,
            dsp: DspConfig::default(),
            pin_cores: false,
        }
    }
}

/// Per-cell handles exposed to the upstream RF front-end / load generator.
pub struct CellIngressHandle {
    pub cell_id: u16,
    pub splitter: IngressSplitter,
    pub comm_rx: Consumer<RadioFrame>,
    pub metrics: Arc<IngressMetrics>,
}

/// Aggregated DSP worker metrics across all cells.
#[derive(Debug, Default)]
pub struct CleaveDspMetrics {
    pub cpis_processed: AtomicU64,
    pub maps_dropped_oldest: AtomicU64,
}

/// Multi-cell CleaveSDF worker runtime.
pub struct CleavePipeline {
    stop_flag: Arc<AtomicBool>,
    dsp_metrics: Arc<CleaveDspMetrics>,
    workers: Vec<JoinHandle<()>>,
    pub map_rx: Receiver<DelayDopplerMap>,
}

impl CleavePipeline {
    /// Spawns one lock-free ingress splitter and one zero-allocation DSP worker
    /// thread per configured gNB cell.
    pub fn spawn(config: CleaveConfig) -> (Self, Vec<CellIngressHandle>) {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let dsp_metrics = Arc::new(CleaveDspMetrics::default());

        let (map_tx, map_rx) =
            crossbeam_channel::bounded::<DelayDopplerMap>(config.output_map_capacity.max(4));
        let map_evict_rx = map_rx.clone();

        let core_ids = if config.pin_cores {
            core_affinity::get_core_ids().unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut cell_handles = Vec::with_capacity(config.num_cells);
        let mut workers = Vec::with_capacity(config.num_cells);

        for cell_idx in 0..config.num_cells {
            let cell_id = cell_idx as u16;
            let (splitter, outputs) =
                IngressSplitter::new(config.comm_ring_capacity, config.sensing_queue_capacity);

            let sensing_rx = outputs.sensing_rx;
            let tx: Sender<DelayDopplerMap> = map_tx.clone();
            let evict_rx = map_evict_rx.clone();
            let stop = Arc::clone(&stop_flag);
            let metrics = Arc::clone(&dsp_metrics);
            let dsp_cfg = config.dsp;
            let core_to_pin = if !core_ids.is_empty() {
                Some(core_ids[cell_idx % core_ids.len()])
            } else {
                None
            };

            let handle = thread::Builder::new()
                .name(format!("cleave-dsp-cell-{cell_id}"))
                .spawn(move || {
                    if let Some(core_id) = core_to_pin {
                        let _ = core_affinity::set_for_current(core_id);
                    }

                    let mut processor = RangeDopplerProcessor::new(cell_id, dsp_cfg);
                    // Pre-allocated output buffer reused across CPIs (zero heap alloc).
                    let mut map_buf = DelayDopplerMap::default();

                    loop {
                        match sensing_rx.recv_timeout(std::time::Duration::from_millis(2)) {
                            Ok(echo) => {
                                if processor.ingest_echo(&echo) {
                                    processor.process_cpi(&mut map_buf);
                                    metrics.cpis_processed.fetch_add(1, Ordering::Relaxed);
                                    match tx.try_send(map_buf) {
                                        Ok(()) => {}
                                        Err(TrySendError::Full(fresh_map)) => {
                                            // Drop-oldest downstream map so WeftSDF always
                                            // infers on the freshest spatial state.
                                            let _ = evict_rx.try_recv();
                                            metrics
                                                .maps_dropped_oldest
                                                .fetch_add(1, Ordering::Relaxed);
                                            let _ = tx.try_send(fresh_map);
                                        }
                                        Err(TrySendError::Disconnected(_)) => break,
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
                .expect("failed to spawn cleave-dsp worker thread");

            workers.push(handle);
            cell_handles.push(CellIngressHandle {
                cell_id,
                splitter,
                comm_rx: outputs.comm_rx,
                metrics: outputs.metrics,
            });
        }

        (
            Self {
                stop_flag,
                dsp_metrics,
                workers,
                map_rx,
            },
            cell_handles,
        )
    }

    pub fn dsp_metrics(&self) -> Arc<CleaveDspMetrics> {
        Arc::clone(&self.dsp_metrics)
    }

    /// Signals all DSP worker threads to drain and shut down cleanly.
    pub fn shutdown(mut self) {
        self.stop_flag.store(true, Ordering::Release);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
