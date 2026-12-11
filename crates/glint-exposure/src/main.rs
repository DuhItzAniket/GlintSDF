//! `glint-sdf-server`: Live GlintSDF microservice combining CleaveSDF, WeftSDF,
//! and the 3GPP-style async `axum` WebSocket/REST Sensing Exposure API.

use clap::Parser;
use cleave_sdf::{CleaveConfig, CleavePipeline, DspConfig};
use glint_exposure::{build_router, BroadcastAlertSink, ExposureState, ExposureTelemetry};
use glint_proto::{init_clock, now_ns, Complex32, RadioFrame, SpatialAlert, NUM_DOPPLER_BINS, NUM_RANGE_BINS};
use std::f32::consts::PI;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::broadcast;
use weft_sdf::{build_inference_engine, WeftConfig, WeftEngine};

#[derive(Parser, Debug)]
#[command(name = "glint-sdf-server", about = "GlintSDF 6G ISAC Sensing Data Function Microservice")]
struct Args {
    /// Address to bind the HTTP/WebSocket Sensing Exposure API.
    #[arg(long, default_value = "0.0.0.0:8080")]
    bind: SocketAddr,

    /// Number of simulated gNB cells feeding CleaveSDF.
    #[arg(long, default_value_t = 4)]
    cells: usize,

    /// Optional ONNX model path for `OrtInferenceEngine`.
    #[arg(long)]
    onnx_model: Option<PathBuf>,

    /// Enable built-in live synthetic multi-cell RF stream generator.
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

    if args.demo_stream {
        let num_cells = args.cells;
        std::thread::spawn(move || {
            let mut cpi = 0usize;
            loop {
                for sym in 0..NUM_DOPPLER_BINS {
                    for h in cell_handles.iter_mut() {
                        // Drain comm ring to keep demo loop healthy
                        while h.comm_rx.pop().is_ok() {}
                        let mut taps = [Complex32::default(); NUM_RANGE_BINS];
                        taps[6] = Complex32::new(0.8, 0.2); // static clutter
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
                let _ = num_cells;
            }
        });
    }

    let state = ExposureState {
        alert_tx,
        telemetry,
    };
    let app = build_router(state);

    println!(
        "[GlintSDF] Sensing Exposure API listening on http://{} (cells={}, backend={})",
        args.bind, args.cells, backend
    );
    println!("  - GET  /health");
    println!("  - GET  /v1/telemetry");
    println!("  - WS   /v1/ws/alerts?max_range_m=15&min_confidence=0.7");

    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .expect("failed to bind TCP listener");
    axum::serve(listener, app).await.expect("server error");
}
