//! Live `tonic` gRPC Sensing Exposure Service (`glint.sdf.v1.SensingDataFunction`).

use crate::{ExposureTelemetry, MAX_GRPC_SUBSCRIBERS};
use glint_proto::SpatialAlert;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

#[allow(clippy::result_large_err)]
pub mod pb {
    tonic::include_proto!("glint.sdf.v1");
}

use pb::sensing_data_function_server::{SensingDataFunction, SensingDataFunctionServer};
use pb::{
    AlertSubscription, SpatialAlertMsg, StageTimestampsMsg, TelemetryRequest, TelemetryResponse,
};

/// Live `tonic` implementation of `glint.sdf.v1.SensingDataFunction`.
#[derive(Clone)]
pub struct GlintGrpcService {
    alert_tx: broadcast::Sender<SpatialAlert>,
    telemetry: Arc<ExposureTelemetry>,
}

impl GlintGrpcService {
    pub fn new(
        alert_tx: broadcast::Sender<SpatialAlert>,
        telemetry: Arc<ExposureTelemetry>,
    ) -> Self {
        Self {
            alert_tx,
            telemetry,
        }
    }

    pub fn into_server(self) -> SensingDataFunctionServer<Self> {
        SensingDataFunctionServer::new(self)
    }
}

/// Converts a zero-copy `SpatialAlert` into its protobuf wire message.
pub fn alert_to_proto(a: &SpatialAlert) -> SpatialAlertMsg {
    SpatialAlertMsg {
        alert_id: a.alert_id,
        track_id: a.track_id,
        contributing_cells_mask: a.contributing_cells_mask,
        target_class: i32::from(a.target_class.min(3)),
        confidence: a.confidence,
        range_m: a.range_m,
        pos_x_m: a.pos_x_m,
        pos_y_m: a.pos_y_m,
        vel_x_mps: a.vel_x_mps,
        vel_y_mps: a.vel_y_mps,
        speed_mps: a.speed_mps,
        aoa_deg: a.aoa_deg,
        pos_std_m: a.pos_std_m,
        track_confirmed: a.track_confirmed != 0,
        timestamps: Some(StageTimestampsMsg {
            t_rf_ingress_ns: a.timestamps.t_rf_ingress_ns,
            t_cleave_done_ns: a.timestamps.t_cleave_done_ns,
            t_weft_infer_done_ns: a.timestamps.t_weft_infer_done_ns,
            t_alert_emit_ns: a.timestamps.t_alert_emit_ns,
        }),
    }
}

#[allow(clippy::result_large_err)]
#[tonic::async_trait]
impl SensingDataFunction for GlintGrpcService {
    type SubscribeSpatialAlertsStream = ReceiverStream<Result<SpatialAlertMsg, Status>>;

    async fn subscribe_spatial_alerts(
        &self,
        request: Request<AlertSubscription>,
    ) -> Result<Response<Self::SubscribeSpatialAlertsStream>, Status> {
        // Bounded subscriber admission control (DoS protection).
        let prev = self
            .telemetry
            .active_grpc_subscribers
            .fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_GRPC_SUBSCRIBERS {
            self.telemetry
                .active_grpc_subscribers
                .fetch_sub(1, Ordering::Release);
            return Err(Status::resource_exhausted(
                "maximum concurrent gRPC subscribers reached",
            ));
        }

        let sub = request.into_inner();
        let max_range = if sub.max_range_m > 0.0 && sub.max_range_m.is_finite() {
            Some(sub.max_range_m)
        } else {
            None
        };
        let min_conf = if sub.min_confidence > 0.0 && sub.min_confidence.is_finite() {
            Some(sub.min_confidence.clamp(0.0, 1.0))
        } else {
            None
        };

        let mut rx = self.alert_tx.subscribe();
        let telemetry = Arc::clone(&self.telemetry);
        let (tx, stream_rx) = mpsc::channel::<Result<SpatialAlertMsg, Status>>(64);

        tokio::spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(alert) => {
                        if let Some(mr) = max_range {
                            if alert.range_m > mr {
                                continue;
                            }
                        }
                        if let Some(mc) = min_conf {
                            if alert.confidence < mc {
                                continue;
                            }
                        }
                        if tx.send(Ok(alert_to_proto(&alert))).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        telemetry
                            .alerts_lagged_dropped
                            .fetch_add(skipped, Ordering::Relaxed);
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            telemetry
                .active_grpc_subscribers
                .fetch_sub(1, Ordering::Release);
        });

        Ok(Response::new(ReceiverStream::new(stream_rx)))
    }

    async fn get_telemetry(
        &self,
        _request: Request<TelemetryRequest>,
    ) -> Result<Response<TelemetryResponse>, Status> {
        Ok(Response::new(TelemetryResponse {
            comm_frames_forwarded: self.telemetry.comm_frames_forwarded.load(Ordering::Relaxed),
            comm_frames_dropped: self.telemetry.comm_frames_dropped.load(Ordering::Relaxed),
            sensing_echoes_forwarded: self
                .telemetry
                .sensing_echoes_forwarded
                .load(Ordering::Relaxed),
            sensing_dropped_oldest: self.telemetry.sensing_dropped_oldest.load(Ordering::Relaxed),
            alerts_emitted: self.telemetry.alerts_published.load(Ordering::Relaxed),
            malformed_frames_rejected: self
                .telemetry
                .malformed_frames_rejected
                .load(Ordering::Relaxed),
        }))
    }
}
