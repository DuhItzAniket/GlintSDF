//! `glint-sdf-server`: Live GlintSDF microservice combining CleaveSDF, WeftSDF,
//! live `tonic` gRPC (`glint.sdf.v1.SensingDataFunction`), `axum` WebSocket/REST +
//! Prometheus `/metrics`, and optional live binary UDP `RadioFrame` ingress.

#![forbid(unsafe_code)]

use clap::Parser;
use cleave_sdf::{CleaveConfig, CleavePipeline, DspConfig};
use glint_exposure::{
    build_router, spawn_udp_radio_ingress, BroadcastAlertSink, ExposureState, ExposureTelemetry,
    GlintGrpcService,
};
use glint_proto::{
    init_clock, now_ns, Complex32, RadioFrame, SpatialAlert, NUM_DOPPLER_BINS, NUM_RANGE_BINS,
};
use std::f32::consts::PI;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::broadcast;
use weft_sdf::{build_inference_engine, WeftConfig, WeftEngine};

#[derive(Parser, Debug)]
#[command(
    name = "glint-sdf-server",
    about = "GlintSDF v1.0.0 — 6G ISAC Sensing Data Function Microservice (REST/WS + gRPC + UDP)"
)]
struct Args {
    /// Address to bind the HTTP/WebSocket/Prometheus Sensing Exposure API.
    #[arg(long, default_value = "0.0.0.0:8080")]
    bind: SocketAddr,

    /// Address to bind the `tonic` gRPC (`glint.sdf.v1.SensingDataFunction`) server.
    #[arg(long, default_value = "0.0.0.0:50051")]
    grpc_bind: SocketAddr,

    /// Optional UDP socket address for live binary `RadioFrame` ingress (disables demo stream if set).
    #[arg(long)]
    udp_ingress: Option<SocketAddr>,

    /// Number of gNB cells feeding CleaveSDF.
    #[arg(long, default_value_t = 4)]
    cells: usize,

    /// Optional 16x16 micro-Doppler ONNX model path for `OrtInferenceEngine`.
    #[arg(long)]
    onnx_model: Option<PathBuf>,

    /// Enable built-in live synthetic multi-cell RF stream generator (ignored when `--udp-ingress` is set).
    #[arg(long, default_value_t = true)]
    demo_stream: bool,
}

#[tokio::main]
async fn main() {
    init_clock();
    let args = Args::parse();

    let (alert_tx, _alert_rx) = broadcast::channel::<SpatialAlert>(1024);
    let telemetry = Arc::new(ExposureTelemetry::default());

    let cleave_cfg = CleaveConfig {
        num_cells: args.cells,
        dsp: DspConfig::default(),
        ..CleaveConfig::default()
    };
    let (cleave, mut cell_handles) = CleavePipeline::spawn(cleave_cfg);

    let engine = build_inference_engine(args.onnx_model.as_deref());
    let backend = engine.backend_name();
    let sink = BroadcastAlertSink::new(alert_tx.clone(), Arc::clone(&telemetry));
    let _weft = WeftEngine::spawn(
        WeftConfig::for_cells(args.cells),
        cleave.map_rx.clone(),
        engine,
        Box::new(sink),
    );

    let stop_flag = Arc::new(AtomicBool::new(false));
    if let Some(udp_addr) = args.udp_ingress {
        let (bound, _udp_join) = spawn_udp_radio_ingress(
            udp_addr,
            cell_handles,
            Arc::clone(&telemetry),
            Arc::clone(&stop_flag),
        )
        .expect("failed to bind UDP RadioFrame ingress socket");
        println!("[GlintSDF] Live UDP RadioFrame ingress listening on udp://{bound}");
    } else if args.demo_stream {
        std::thread::spawn(move || {
            let mut cpi = 0usize;
            loop {
                for sym in 0..NUM_DOPPLER_BINS {
                    for h in cell_handles.iter_mut() {
                        while h.comm_rx.pop().is_ok() {}
                        let mut taps = [Complex32::default(); NUM_RANGE_BINS];
                        taps[6] = Complex32::new(0.8, 0.2);
                        let range_bin = 16 + (cpi % 16);
                        let phase = 2.0 * PI * 10.0 * (sym as f32) / (NUM_DOPPLER_BINS as f32);
                        taps[range_bin] = Complex32::new(1.5 * phase.cos(), 1.5 * phase.sin());
                        h.splitter.ingest(RadioFrame::new_sensing(
                            h.cell_id,
                            (cpi * NUM_DOPPLER_BINS + sym) as u32,
                            sym as u16,
                            now_ns(),
                            28.0,
                            400.0,
                            taps,
                        ));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                cpi = cpi.wrapping_add(1);
            }
        });
    }

    let grpc_svc = GlintGrpcService::new(alert_tx.clone(), Arc::clone(&telemetry));
    let grpc_addr = args.grpc_bind;
    tokio::spawn(async move {
        if let Err(err) = tonic::transport::Server::builder()
            .add_service(grpc_svc.into_server())
            .serve(grpc_addr)
            .await
        {
            eprintln!("[GlintSDF] gRPC server error: {err}");
        }
    });

    let state = ExposureState {
        alert_tx,
        telemetry,
    };
    let app = build_router(state);

    println!(
        "[GlintSDF] Sensing Exposure API listening on http://{} & grpc://{} (cells={}, backend={})",
        args.bind, args.grpc_bind, args.cells, backend
    );
    println!("  - GET  /health");
    println!("  - GET  /v1/telemetry");
    println!("  - GET  /metrics              (Prometheus exposition)");
    println!("  - WS   /v1/ws/alerts?max_range_m=15&min_confidence=0.7");
    println!("  - gRPC glint.sdf.v1.SensingDataFunction/{{SubscribeSpatialAlerts,GetTelemetry}}");

    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .expect("failed to bind TCP listener");
    axum::serve(listener, app).await.expect("server error");
}
