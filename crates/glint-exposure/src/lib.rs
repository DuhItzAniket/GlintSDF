//! **glint-exposure**: 3GPP-style Async Sensing Exposure API (`axum` WebSocket +
//! REST + Prometheus `/metrics` + live `tonic` gRPC + bounded UDP RF ingress).
//!
//! Enforces `#![forbid(unsafe_code)]`, bounded subscriber caps (`MAX_WS_SUBSCRIBERS`,
//! `MAX_GRPC_SUBSCRIBERS`), and strict `bytemuck` + NaN/Inf sanitization on UDP ingress.

#![forbid(unsafe_code)]

pub mod grpc;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::{header, StatusCode},
    response::IntoResponse,
    routing::get,
    Json, Router,
};
use cleave_sdf::{CellIngressHandle, IngressDisposition};
use glint_proto::{now_ns, FrameKind, RadioFrame, SpatialAlert};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::broadcast;
use weft_sdf::AlertSink;

pub use grpc::GlintGrpcService;

/// Hard cap on concurrent WebSocket subscribers (DoS / OOM protection).
pub const MAX_WS_SUBSCRIBERS: usize = 128;

/// Hard cap on concurrent gRPC streaming subscribers.
pub const MAX_GRPC_SUBSCRIBERS: usize = 128;

/// Lock-free atomic telemetry exposed over `GET /v1/telemetry`, `GET /metrics`, and gRPC `GetTelemetry`.
#[derive(Debug, Default)]
pub struct ExposureTelemetry {
    pub alerts_published: AtomicU64,
    pub alerts_lagged_dropped: AtomicU64,
    pub active_ws_subscribers: AtomicUsize,
    pub active_grpc_subscribers: AtomicUsize,
    pub udp_frames_received: AtomicU64,
    pub malformed_frames_rejected: AtomicU64,
    pub comm_frames_forwarded: AtomicU64,
    pub comm_frames_dropped: AtomicU64,
    pub sensing_echoes_forwarded: AtomicU64,
    pub sensing_dropped_oldest: AtomicU64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub service: &'static str,
    pub version: &'static str,
    pub status: &'static str,
    pub alerts_published: u64,
    pub alerts_lagged_dropped: u64,
    pub active_ws_subscribers: usize,
    pub active_grpc_subscribers: usize,
    pub udp_frames_received: u64,
    pub malformed_frames_rejected: u64,
    pub comm_frames_forwarded: u64,
    pub sensing_echoes_forwarded: u64,
    pub sensing_dropped_oldest: u64,
}

/// Shared state passed to `axum` handlers.
#[derive(Clone)]
pub struct ExposureState {
    pub alert_tx: broadcast::Sender<SpatialAlert>,
    pub telemetry: Arc<ExposureTelemetry>,
}

/// Non-blocking [`AlertSink`] that publishes `SpatialAlert`s from WeftSDF into
/// the async WebSocket + gRPC broker without ever blocking the inference thread.
pub struct BroadcastAlertSink {
    tx: broadcast::Sender<SpatialAlert>,
    telemetry: Arc<ExposureTelemetry>,
}

impl BroadcastAlertSink {
    pub fn new(tx: broadcast::Sender<SpatialAlert>, telemetry: Arc<ExposureTelemetry>) -> Self {
        Self { tx, telemetry }
    }
}

impl AlertSink for BroadcastAlertSink {
    #[inline]
    fn emit(&mut self, mut alert: SpatialAlert) {
        alert.timestamps.t_alert_emit_ns = now_ns();
        self.telemetry
            .alerts_published
            .fetch_add(1, Ordering::Relaxed);
        let _ = self.tx.send(alert);
    }
}

/// Optional query-parameter filter for `GET /v1/ws/alerts`.
#[derive(Debug, Deserialize, Default)]
pub struct AlertFilterQuery {
    /// Only forward alerts closer than `max_range_m` (meters).
    pub max_range_m: Option<f32>,
    /// Only forward alerts with `confidence >= min_confidence`.
    pub min_confidence: Option<f32>,
}

/// Builds the 3GPP-style Sensing Exposure `axum::Router`.
///
/// Endpoints:
/// - `GET /health`         — liveness probe
/// - `GET /v1/telemetry`   — JSON snapshot of lock-free SDF telemetry counters
/// - `GET /metrics`        — Prometheus exposition format metrics
/// - `GET /v1/ws/alerts`   — Bounded WebSocket stream of JSON-encoded `SpatialAlert`s
pub fn build_router(state: ExposureState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/telemetry", get(telemetry_handler))
        .route("/metrics", get(prometheus_metrics_handler))
        .route("/v1/ws/alerts", get(ws_alerts_handler))
        .with_state(state)
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "service": "glint-sdf-exposure",
        "version": env!("CARGO_PKG_VERSION"),
        "status": "ok"
    }))
}

async fn telemetry_handler(State(state): State<ExposureState>) -> Json<TelemetrySnapshot> {
    let t = &state.telemetry;
    Json(TelemetrySnapshot {
        service: "glint-sdf-exposure",
        version: env!("CARGO_PKG_VERSION"),
        status: "ok",
        alerts_published: t.alerts_published.load(Ordering::Relaxed),
        alerts_lagged_dropped: t.alerts_lagged_dropped.load(Ordering::Relaxed),
        active_ws_subscribers: t.active_ws_subscribers.load(Ordering::Relaxed),
        active_grpc_subscribers: t.active_grpc_subscribers.load(Ordering::Relaxed),
        udp_frames_received: t.udp_frames_received.load(Ordering::Relaxed),
        malformed_frames_rejected: t.malformed_frames_rejected.load(Ordering::Relaxed),
        comm_frames_forwarded: t.comm_frames_forwarded.load(Ordering::Relaxed),
        sensing_echoes_forwarded: t.sensing_echoes_forwarded.load(Ordering::Relaxed),
        sensing_dropped_oldest: t.sensing_dropped_oldest.load(Ordering::Relaxed),
    })
}

/// Renders Prometheus text exposition format (`text/plain; version=0.0.4`).
pub fn render_prometheus_metrics(t: &ExposureTelemetry) -> String {
    format!(
        "# HELP glint_alerts_published_total Total spatial alerts published by WeftSDF\n\
         # TYPE glint_alerts_published_total counter\n\
         glint_alerts_published_total {}\n\
         # HELP glint_alerts_lagged_dropped_total Alerts skipped by lagging slow subscribers\n\
         # TYPE glint_alerts_lagged_dropped_total counter\n\
         glint_alerts_lagged_dropped_total {}\n\
         # HELP glint_active_ws_subscribers Current active WebSocket subscribers\n\
         # TYPE glint_active_ws_subscribers gauge\n\
         glint_active_ws_subscribers {}\n\
         # HELP glint_active_grpc_subscribers Current active gRPC streaming subscribers\n\
         # TYPE glint_active_grpc_subscribers gauge\n\
         glint_active_grpc_subscribers {}\n\
         # HELP glint_udp_frames_received_total Valid binary RadioFrame UDP datagrams ingested\n\
         # TYPE glint_udp_frames_received_total counter\n\
         glint_udp_frames_received_total {}\n\
         # HELP glint_malformed_frames_rejected_total Malformed, oversized, or NaN/Inf RF frames rejected\n\
         # TYPE glint_malformed_frames_rejected_total counter\n\
         glint_malformed_frames_rejected_total {}\n\
         # HELP glint_comm_frames_forwarded_total Live communication frames forwarded through CleaveSDF\n\
         # TYPE glint_comm_frames_forwarded_total counter\n\
         glint_comm_frames_forwarded_total {}\n\
         # HELP glint_sensing_echoes_forwarded_total Sensing echoes forwarded to DSP workers\n\
         # TYPE glint_sensing_echoes_forwarded_total counter\n\
         glint_sensing_echoes_forwarded_total {}\n\
         # HELP glint_sensing_dropped_oldest_total Sensing frames dropped via drop-oldest backpressure\n\
         # TYPE glint_sensing_dropped_oldest_total counter\n\
         glint_sensing_dropped_oldest_total {}\n",
        t.alerts_published.load(Ordering::Relaxed),
        t.alerts_lagged_dropped.load(Ordering::Relaxed),
        t.active_ws_subscribers.load(Ordering::Relaxed),
        t.active_grpc_subscribers.load(Ordering::Relaxed),
        t.udp_frames_received.load(Ordering::Relaxed),
        t.malformed_frames_rejected.load(Ordering::Relaxed),
        t.comm_frames_forwarded.load(Ordering::Relaxed),
        t.sensing_echoes_forwarded.load(Ordering::Relaxed),
        t.sensing_dropped_oldest.load(Ordering::Relaxed),
    )
}

async fn prometheus_metrics_handler(State(state): State<ExposureState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        render_prometheus_metrics(&state.telemetry),
    )
}

/// Atomically tries to reserve a WebSocket subscriber slot up to `MAX_WS_SUBSCRIBERS`.
pub fn try_acquire_ws_slot(telemetry: &ExposureTelemetry) -> bool {
    let prev = telemetry
        .active_ws_subscribers
        .fetch_add(1, Ordering::AcqRel);
    if prev >= MAX_WS_SUBSCRIBERS {
        telemetry
            .active_ws_subscribers
            .fetch_sub(1, Ordering::Release);
        false
    } else {
        true
    }
}

async fn ws_alerts_handler(
    ws: WebSocketUpgrade,
    Query(filter): Query<AlertFilterQuery>,
    State(state): State<ExposureState>,
) -> impl IntoResponse {
    if !try_acquire_ws_slot(&state.telemetry) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "maximum concurrent WebSocket subscribers reached",
        )
            .into_response();
    }
    ws.on_upgrade(move |socket| handle_ws_client(socket, filter, state))
        .into_response()
}

async fn handle_ws_client(mut socket: WebSocket, filter: AlertFilterQuery, state: ExposureState) {
    let mut rx = state.alert_tx.subscribe();

    loop {
        match rx.recv().await {
            Ok(alert) => {
                if let Some(max_r) = filter.max_range_m {
                    if max_r.is_finite() && alert.range_m > max_r {
                        continue;
                    }
                }
                if let Some(min_c) = filter.min_confidence {
                    if min_c.is_finite() && alert.confidence < min_c {
                        continue;
                    }
                }
                if let Ok(text) = serde_json::to_string(&alert) {
                    if socket.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
            }
            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                state
                    .telemetry
                    .alerts_lagged_dropped
                    .fetch_add(skipped, Ordering::Relaxed);
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }

    state
        .telemetry
        .active_ws_subscribers
        .fetch_sub(1, Ordering::Release);
}

/// Spawns a dedicated non-blocking UDP binary `RadioFrame` ingress thread feeding
/// [`cleave_sdf::CleavePipeline`].
///
/// Validates exact datagram size (`size_of::<RadioFrame>()`), valid `FrameKind`,
/// and finite complex samples (rejecting NaN/Inf/malformed packets safely with zero `unsafe`).
pub fn spawn_udp_radio_ingress(
    bind_addr: SocketAddr,
    mut cell_handles: Vec<CellIngressHandle>,
    telemetry: Arc<ExposureTelemetry>,
    stop_flag: Arc<AtomicBool>,
) -> std::io::Result<(SocketAddr, std::thread::JoinHandle<()>)> {
    let socket = std::net::UdpSocket::bind(bind_addr)?;
    let local_addr = socket.local_addr()?;
    socket.set_read_timeout(Some(std::time::Duration::from_millis(5)))?;

    let handle = std::thread::Builder::new()
        .name("glint-udp-ingress".to_string())
        .spawn(move || {
            let expected_len = std::mem::size_of::<RadioFrame>();
            let mut buf = vec![0u8; expected_len + 64];

            while !stop_flag.load(Ordering::Acquire) {
                // Keep communication rings drained so ingress never stalls in standalone server mode.
                for h in &mut cell_handles {
                    while h.comm_rx.pop().is_ok() {}
                }

                match socket.recv_from(&mut buf) {
                    Ok((len, _peer)) => {
                        if len != expected_len {
                            telemetry
                                .malformed_frames_rejected
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let Some(mut frame) = RadioFrame::from_bytes(&buf[..len]) else {
                            telemetry
                                .malformed_frames_rejected
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        let Some(kind) = frame.frame_kind() else {
                            telemetry
                                .malformed_frames_rejected
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if kind == FrameKind::SensingEcho && !frame.to_cir_echo().is_finite_valid()
                        {
                            telemetry
                                .malformed_frames_rejected
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if frame.t_rf_ingress_ns == 0 {
                            frame.t_rf_ingress_ns = now_ns();
                        }
                        telemetry
                            .udp_frames_received
                            .fetch_add(1, Ordering::Relaxed);

                        let cell_idx = (frame.cell_id as usize) % cell_handles.len().max(1);
                        if let Some(h) = cell_handles.get_mut(cell_idx) {
                            match h.splitter.ingest(frame) {
                                IngressDisposition::CommForwarded => {
                                    telemetry
                                        .comm_frames_forwarded
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                IngressDisposition::CommQueueFull => {
                                    telemetry
                                        .comm_frames_dropped
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                IngressDisposition::SensingForwarded => {
                                    telemetry
                                        .sensing_echoes_forwarded
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                IngressDisposition::SensingForwardedAfterDropOldest => {
                                    telemetry
                                        .sensing_echoes_forwarded
                                        .fetch_add(1, Ordering::Relaxed);
                                    telemetry
                                        .sensing_dropped_oldest
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                IngressDisposition::MalformedRejected => {
                                    telemetry
                                        .malformed_frames_rejected
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(_) => break,
                }
            }
        })?;

    Ok((local_addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cleave_sdf::{CleaveConfig, CleavePipeline};
    use glint_proto::{Complex32, StageTimestamps, TargetClass, NUM_RANGE_BINS};
    use grpc::pb::sensing_data_function_server::SensingDataFunction;
    use grpc::pb::{AlertSubscription, TelemetryRequest};
    use tokio_stream::StreamExt;
    use tonic::Request;

    #[tokio::test]
    async fn broadcast_sink_and_grpc_stream_deliver_alerts() {
        glint_proto::init_clock();
        let (tx, _rx) = broadcast::channel::<SpatialAlert>(16);
        let telemetry = Arc::new(ExposureTelemetry::default());
        let grpc = GlintGrpcService::new(tx.clone(), Arc::clone(&telemetry));
        let mut sink = BroadcastAlertSink::new(tx, Arc::clone(&telemetry));

        // Subscribe via gRPC service directly (zero network flakiness).
        let resp = grpc
            .subscribe_spatial_alerts(Request::new(AlertSubscription {
                max_range_m: 15.0,
                min_confidence: 0.7,
            }))
            .await
            .expect("gRPC subscription should succeed");
        let mut stream = resp.into_inner();

        let alert = SpatialAlert {
            alert_id: 1,
            track_id: 9,
            contributing_cells_mask: 0b1111,
            target_class: TargetClass::Uav as u8,
            track_confirmed: 1,
            _pad: [0; 2],
            confidence: 0.96,
            range_m: 9.2,
            pos_x_m: 7.0,
            pos_y_m: 6.0,
            vel_x_mps: 14.0,
            vel_y_mps: -2.0,
            speed_mps: 14.14,
            aoa_deg: 40.6,
            pos_std_m: 0.31,
            timestamps: StageTimestamps {
                t_rf_ingress_ns: 100,
                t_cleave_done_ns: 200,
                t_weft_infer_done_ns: 300,
                t_alert_emit_ns: 0,
            },
        };
        sink.emit(alert);

        let msg = stream
            .next()
            .await
            .expect("stream item")
            .expect("valid proto alert");
        assert_eq!(msg.alert_id, 1);
        assert!(msg.track_confirmed);
        assert!((msg.pos_std_m - 0.31).abs() < 1e-4);
        assert!(msg.timestamps.unwrap().t_alert_emit_ns > 0);

        let tel = grpc
            .get_telemetry(Request::new(TelemetryRequest {}))
            .await
            .expect("telemetry RPC")
            .into_inner();
        assert_eq!(tel.alerts_emitted, 1);
    }

    #[test]
    fn ws_subscriber_cap_and_prometheus_metrics_work() {
        let telemetry = ExposureTelemetry::default();
        for _ in 0..MAX_WS_SUBSCRIBERS {
            assert!(try_acquire_ws_slot(&telemetry));
        }
        assert!(
            !try_acquire_ws_slot(&telemetry),
            "must reject subscriber above MAX_WS_SUBSCRIBERS"
        );
        assert_eq!(
            telemetry.active_ws_subscribers.load(Ordering::Relaxed),
            MAX_WS_SUBSCRIBERS
        );

        let prom = render_prometheus_metrics(&telemetry);
        assert!(prom.contains("glint_alerts_published_total 0"));
        assert!(prom.contains(&format!("glint_active_ws_subscribers {MAX_WS_SUBSCRIBERS}")));
        assert!(prom.contains("glint_malformed_frames_rejected_total 0"));
    }

    #[test]
    fn udp_ingress_rejects_malformed_and_nan_and_accepts_valid_frames() {
        glint_proto::init_clock();
        let (pipeline, handles) = CleavePipeline::spawn(CleaveConfig {
            num_cells: 2,
            ..CleaveConfig::default()
        });
        let telemetry = Arc::new(ExposureTelemetry::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (addr, join) = spawn_udp_radio_ingress(
            "127.0.0.1:0".parse().unwrap(),
            handles,
            Arc::clone(&telemetry),
            Arc::clone(&stop),
        )
        .expect("bind UDP ingress");

        let sender = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        // 1. Truncated garbage packet -> rejected.
        sender.send_to(&[0xAAu8; 16], addr).unwrap();

        // 2. NaN-poisoned sensing frame -> rejected.
        let mut bad_taps = [Complex32::default(); NUM_RANGE_BINS];
        bad_taps[4] = Complex32::new(f32::NAN, 0.0);
        let bad_frame = RadioFrame::new_sensing(0, 1, 0, now_ns(), 28.0, 400.0, bad_taps);
        sender.send_to(bad_frame.as_bytes(), addr).unwrap();

        // 3. Valid comm frame -> forwarded.
        let comm = RadioFrame::new_comm(1, 2, now_ns(), b"6g-urllc");
        sender.send_to(comm.as_bytes(), addr).unwrap();

        // Wait briefly for UDP thread to process datagrams.
        std::thread::sleep(std::time::Duration::from_millis(35));
        stop.store(true, Ordering::Release);
        let _ = join.join();
        pipeline.shutdown();

        assert_eq!(telemetry.malformed_frames_rejected.load(Ordering::Relaxed), 2);
        assert_eq!(telemetry.udp_frames_received.load(Ordering::Relaxed), 1);
        assert_eq!(telemetry.comm_frames_forwarded.load(Ordering::Relaxed), 1);
    }
}
