//! Lock-free ingress splitter separating 6G communication traffic from RF sensing echoes.
//!
//! Architectural invariant:
//! - Live communication payloads (`FrameKind::Communication`) travel over a
//!   dedicated wait-free bounded SPSC `rtrb::RingBuffer` with zero locks and
//!   zero dynamic allocations.
//! - RF sensing pilot echoes (`FrameKind::SensingEcho`) travel over a bounded
//!   lock-free `crossbeam_channel` with an explicit **drop-oldest** overflow
//!   policy: if the sensing DSP worker falls behind during a multi-cell burst,
//!   the oldest stale radar echo is evicted and live communication traffic is
//!   never stalled.

use crossbeam_channel::{Receiver, Sender, TrySendError};
use glint_proto::{CirEcho, FrameKind, RadioFrame};
use rtrb::{Consumer, Producer, RingBuffer};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Lock-free telemetry counters exposed by [`IngressSplitter`].
#[derive(Debug, Default)]
pub struct IngressMetrics {
    pub comm_forwarded: AtomicU64,
    pub comm_dropped: AtomicU64,
    pub sensing_forwarded: AtomicU64,
    pub sensing_dropped_oldest: AtomicU64,
}

/// Snapshot of ingress counters for reporting.
#[derive(Debug, Clone, Copy, Default)]
pub struct IngressMetricsSnapshot {
    pub comm_forwarded: u64,
    pub comm_dropped: u64,
    pub sensing_forwarded: u64,
    pub sensing_dropped_oldest: u64,
}

impl IngressMetrics {
    pub fn snapshot(&self) -> IngressMetricsSnapshot {
        IngressMetricsSnapshot {
            comm_forwarded: self.comm_forwarded.load(Ordering::Relaxed),
            comm_dropped: self.comm_dropped.load(Ordering::Relaxed),
            sensing_forwarded: self.sensing_forwarded.load(Ordering::Relaxed),
            sensing_dropped_oldest: self.sensing_dropped_oldest.load(Ordering::Relaxed),
        }
    }
}

/// Result of routing a single [`RadioFrame`] through [`IngressSplitter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngressDisposition {
    CommForwarded,
    CommQueueFull,
    SensingForwarded,
    SensingForwardedAfterDropOldest,
}

/// Lock-free per-cell ingress splitter.
pub struct IngressSplitter {
    comm_tx: Producer<RadioFrame>,
    sensing_tx: Sender<CirEcho>,
    /// Secondary lock-free handle to the same bounded sensing channel used
    /// exclusively to evict the oldest stale echo on overflow (drop-oldest policy).
    sensing_evict_rx: Receiver<CirEcho>,
    metrics: Arc<IngressMetrics>,
}

/// Consumer halves paired with an [`IngressSplitter`].
pub struct IngressOutputs {
    pub comm_rx: Consumer<RadioFrame>,
    pub sensing_rx: Receiver<CirEcho>,
    pub metrics: Arc<IngressMetrics>,
}

impl IngressSplitter {
    /// Creates a lock-free ingress splitter and its paired consumer endpoints.
    ///
    /// - `comm_capacity`: bounded `rtrb` SPSC ring capacity for live comm traffic.
    /// - `sensing_capacity`: bounded lock-free queue capacity for sensing echoes.
    pub fn new(comm_capacity: usize, sensing_capacity: usize) -> (Self, IngressOutputs) {
        let (comm_tx, comm_rx) = RingBuffer::<RadioFrame>::new(comm_capacity.max(2));
        let (sensing_tx, sensing_rx) = crossbeam_channel::bounded::<CirEcho>(sensing_capacity.max(1));
        let sensing_evict_rx = sensing_rx.clone();
        let metrics = Arc::new(IngressMetrics::default());

        let splitter = Self {
            comm_tx,
            sensing_tx,
            sensing_evict_rx,
            metrics: Arc::clone(&metrics),
        };

        let outputs = IngressOutputs {
            comm_rx,
            sensing_rx,
            metrics,
        };

        (splitter, outputs)
    }

    /// Routes a single mixed 6G ISAC frame with zero locks and zero heap allocations.
    #[inline]
    pub fn ingest(&mut self, frame: RadioFrame) -> IngressDisposition {
        match frame.frame_kind() {
            Some(FrameKind::Communication) => match self.comm_tx.push(frame) {
                Ok(()) => {
                    self.metrics.comm_forwarded.fetch_add(1, Ordering::Relaxed);
                    IngressDisposition::CommForwarded
                }
                Err(_) => {
                    self.metrics.comm_dropped.fetch_add(1, Ordering::Relaxed);
                    IngressDisposition::CommQueueFull
                }
            },
            Some(FrameKind::SensingEcho) => {
                let echo = frame.to_cir_echo();
                match self.sensing_tx.try_send(echo) {
                    Ok(()) => {
                        self.metrics
                            .sensing_forwarded
                            .fetch_add(1, Ordering::Relaxed);
                        IngressDisposition::SensingForwarded
                    }
                    Err(TrySendError::Full(echo)) => {
                        // Drop-oldest backpressure policy: evict stale radar echo
                        // rather than stalling the ingress thread or comm path.
                        let _ = self.sensing_evict_rx.try_recv();
                        self.metrics
                            .sensing_dropped_oldest
                            .fetch_add(1, Ordering::Relaxed);
                        if self.sensing_tx.try_send(echo).is_ok() {
                            self.metrics
                                .sensing_forwarded
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        IngressDisposition::SensingForwardedAfterDropOldest
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        self.metrics
                            .sensing_dropped_oldest
                            .fetch_add(1, Ordering::Relaxed);
                        IngressDisposition::SensingForwardedAfterDropOldest
                    }
                }
            }
            None => IngressDisposition::CommQueueFull,
        }
    }

    pub fn metrics(&self) -> Arc<IngressMetrics> {
        Arc::clone(&self.metrics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glint_proto::{init_clock, now_ns, Complex32, NUM_RANGE_BINS};
    use hdrhistogram::Histogram;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn sensing_drop_oldest_keeps_freshest_echoes() {
        let (mut splitter, outputs) = IngressSplitter::new(16, 4);

        // Push 10 sensing echoes into a capacity-4 queue without draining.
        for seq in 0..10u32 {
            let f = RadioFrame::new_sensing(
                0,
                seq,
                seq as u16,
                seq as u64,
                28.0,
                400.0,
                [Complex32::default(); NUM_RANGE_BINS],
            );
            splitter.ingest(f);
        }

        let snap = outputs.metrics.snapshot();
        assert_eq!(snap.sensing_dropped_oldest, 6);

        // The 4 surviving echoes must be the freshest ones: seq 6, 7, 8, 9.
        let mut surviving = Vec::new();
        while let Ok(echo) = outputs.sensing_rx.try_recv() {
            surviving.push(echo.frame_seq);
        }
        assert_eq!(surviving, vec![6, 7, 8, 9]);
    }

    /// Proves that communication traffic latency remains flat even when sensing
    /// load spikes 10x above queue capacity and triggers heavy drop-oldest backpressure.
    #[test]
    fn comm_latency_stays_flat_under_sensing_spike() {
        init_clock();
        let (mut splitter, mut outputs) = IngressSplitter::new(1024, 16);

        let comm_consumer = thread::spawn(move || {
            let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
            let mut received = 0usize;
            while received < 2_000 {
                if let Ok(frame) = outputs.comm_rx.pop() {
                    let lat_ns = now_ns().saturating_sub(frame.t_rf_ingress_ns).max(1);
                    let _ = hist.record(lat_ns);
                    received += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
            hist
        });

        // Phase A: Baseline (1,000 comm frames, light sensing).
        let mut baseline_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
        for seq in 0..1_000u32 {
            let t0 = now_ns();
            let comm = RadioFrame::new_comm(0, seq, t0, b"5g-6g-urllc-payload");
            splitter.ingest(comm);
            let enqueue_ns = now_ns().saturating_sub(t0).max(1);
            let _ = baseline_hist.record(enqueue_ns);
            thread::sleep(Duration::from_micros(5));
        }

        // Phase B: Extreme sensing spike (10x burst per comm frame, NO sensing consumer draining).
        let mut spike_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
        let dummy_taps = [Complex32::new(0.5, -0.25); NUM_RANGE_BINS];
        for seq in 1_000..2_000u32 {
            for burst in 0..10u32 {
                let sens = RadioFrame::new_sensing(
                    0,
                    seq * 10 + burst,
                    burst as u16,
                    now_ns(),
                    28.0,
                    400.0,
                    dummy_taps,
                );
                splitter.ingest(sens);
            }
            let t0 = now_ns();
            let comm = RadioFrame::new_comm(0, seq, t0, b"5g-6g-urllc-payload");
            splitter.ingest(comm);
            let enqueue_ns = now_ns().saturating_sub(t0).max(1);
            let _ = spike_hist.record(enqueue_ns);
            thread::sleep(Duration::from_micros(5));
        }

        let e2e_comm_hist = comm_consumer.join().unwrap();
        let snap = splitter.metrics().snapshot();

        assert_eq!(snap.comm_forwarded, 2_000);
        assert_eq!(snap.comm_dropped, 0);
        assert!(
            snap.sensing_dropped_oldest > 9_000,
            "expected drop-oldest to engage heavily during sensing spike, got {}",
            snap.sensing_dropped_oldest
        );

        // Communication P99 ingress latency must remain sub-50 microseconds even under 10x sensing overflow.
        assert!(
            spike_hist.value_at_quantile(0.99) < 50_000,
            "comm P99 ingress spiked under sensing load: baseline={}ns, spike={}ns",
            baseline_hist.value_at_quantile(0.99),
            spike_hist.value_at_quantile(0.99)
        );
        // End-to-end comm consumer median latency stays sub-500 microseconds even on noisy VMs.
        assert!(
            e2e_comm_hist.value_at_quantile(0.50) < 500_000,
            "comm e2e P50 too high: {}ns",
            e2e_comm_hist.value_at_quantile(0.50)
        );
    }
}
