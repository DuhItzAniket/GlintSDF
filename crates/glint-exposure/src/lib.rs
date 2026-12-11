//! **glint-exposure**: 3GPP-style Async Sensing Exposure API (`axum` WebSocket + REST).
//!
//! Bridges the real-time lock-free [`weft_sdf::WeftEngine`] hot path to external
//! 6G safety applications via a non-blocking `tokio::sync::broadcast` channel
//! ([`BroadcastAlertSink`]) so slow or disconnected WebSocket subscribers can
//! **never** stall RF sensing inference or live communication traffic.

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    response::IntoResponse,
    routing::get,
    Json, Router,
};
use glint_proto::{now_ns, SpatialAlert};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::broadcast;
use weft_sdf::AlertSink;

/// Lock-free atomic telemetry exposed over `GET /v1/telemetry`.
#[derive(Debug, Default)]
pub struct ExposureTelemetry {
    pub alerts_published: AtomicU64,
    pub alerts_lagged_dropped: AtomicU64,
    pub active_ws_subscribers: AtomicUsize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub service: &'static str,
    pub status: &'static str,
    pub alerts_published: u64,
    pub alerts_lagged_dropped: u64,
    pub active_ws_subscribers: usize,
}

/// Shared state passed to `axum` handlers.
#[derive(Clone)]
pub struct ExposureState {
    pub alert_tx: broadcast::Sender<SpatialAlert>,
    pub telemetry: Arc<ExposureTelemetry>,
}

/// Non-blocking [`AlertSink`] that publishes `SpatialAlert`s from WeftSDF into
/// the async `axum` WebSocket broker without ever blocking the inference thread.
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
        // `broadcast::Sender::send` is non-blocking and drops oldest for lagging receivers.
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
/// - `GET /v1/ws/alerts`   — WebSocket stream of JSON-encoded `SpatialAlert`s
pub fn build_router(state: ExposureState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/telemetry", get(telemetry_handler))
        .route("/v1/ws/alerts", get(ws_alerts_handler))
        .with_state(state)
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "service": "glint-sdf-exposure",
        "status": "ok"
    }))
}

async fn telemetry_handler(State(state): State<ExposureState>) -> Json<TelemetrySnapshot> {
    Json(TelemetrySnapshot {
        service: "glint-sdf-exposure",
        status: "ok",
        alerts_published: state.telemetry.alerts_published.load(Ordering::Relaxed),
        alerts_lagged_dropped: state.telemetry.alerts_lagged_dropped.load(Ordering::Relaxed),
        active_ws_subscribers: state.telemetry.active_ws_subscribers.load(Ordering::Relaxed),
    })
}

async fn ws_alerts_handler(
    ws: WebSocketUpgrade,
    Query(filter): Query<AlertFilterQuery>,
    State(state): State<ExposureState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_client(socket, filter, state))
}

async fn handle_ws_client(mut socket: WebSocket, filter: AlertFilterQuery, state: ExposureState) {
    state
        .telemetry
        .active_ws_subscribers
        .fetch_add(1, Ordering::Relaxed);
    let mut rx = state.alert_tx.subscribe();

    loop {
        match rx.recv().await {
            Ok(alert) => {
                if let Some(max_r) = filter.max_range_m {
                    if alert.range_m > max_r {
                        continue;
                    }
                }
                if let Some(min_c) = filter.min_confidence {
                    if alert.confidence < min_c {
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
        .fetch_sub(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use glint_proto::{StageTimestamps, TargetClass};

    #[tokio::test]
    async fn broadcast_sink_delivers_stamped_alerts_non_blocking() {
        glint_proto::init_clock();
        let (tx, mut rx) = broadcast::channel::<SpatialAlert>(16);
        let telemetry = Arc::new(ExposureTelemetry::default());
        let mut sink = BroadcastAlertSink::new(tx, Arc::clone(&telemetry));

        let alert = SpatialAlert {
            alert_id: 1,
            track_id: 9,
            contributing_cells_mask: 0b1111,
            target_class: TargetClass::Uav as u8,
            _pad: [0; 3],
            confidence: 0.96,
            range_m: 9.2,
            pos_x_m: 7.0,
            pos_y_m: 6.0,
            vel_x_mps: 14.0,
            vel_y_mps: -2.0,
            speed_mps: 14.14,
            timestamps: StageTimestamps {
                t_rf_ingress_ns: 100,
                t_cleave_done_ns: 200,
                t_weft_infer_done_ns: 300,
                t_alert_emit_ns: 0,
            },
        };

        sink.emit(alert);
        let received = rx.recv().await.expect("should receive broadcast alert");
        assert_eq!(received.alert_id, 1);
        assert!(received.timestamps.t_alert_emit_ns > 0);
        assert_eq!(telemetry.alerts_published.load(Ordering::Relaxed), 1);
    }
}
