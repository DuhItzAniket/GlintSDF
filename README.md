<div align="center">

# GlintSDF

**Lock-Free Rust Sensing Data Function (SDF) for Real-Time 6G Integrated Sensing and Communications (ISAC)**

[![CI](https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DuhItzAniket/GlintSDF?color=0A66C2)](https://github.com/DuhItzAniket/GlintSDF/releases)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange.svg?logo=rust)](Cargo.toml)
[![Clippy](https://img.shields.io/badge/Clippy-0_warnings-brightgreen.svg)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg)

*Zero-GC, zero-allocation baseband 2D Range-Doppler DSP · Live 19.4 KiB ONNX Runtime (`ort`) spatial AI · Damped 2D Gauss-Newton multi-cell trilateration (0.97 m RMSE) · 3GPP-style async WebSocket/REST & gRPC Sensing Exposure API · Validated on 3D NVIDIA Sionna RT (Mitsuba 3) Munich channels.*

</div>

---

## Overview

In **6G Integrated Sensing and Communications (ISAC)**, the same mmWave or sub-THz OFDM waveform simultaneously carries user-plane data and operates as a high-resolution radar to detect and track drones, vehicles, and pedestrians. To expose this capability to safety-critical applications, 3GPP TR 22.837 introduces the **Sensing Data Function (SDF)**.

**GlintSDF** is a production-styled, lock-free Rust SDF microservice engineered for the **NVIDIA 6G Developer Program** to eliminate garbage-collector pauses, mutex stalls, and communication-plane head-of-line blocking under high-rate multi-cell RF sensing bursts.

### Core Systems Invariants
- **Wait-Free Communication Isolation**: [`CleaveSDF`](crates/cleave-sdf/src/ingress.rs) routes live 6G communication frames over a dedicated wait-free `rtrb` SPSC ring buffer while applying an explicit **drop-oldest** backpressure policy on bounded sensing queues — maintaining flat **0.9 μs** communication latency even under 25× sensing bursts.
- **Provably Zero-Allocation Baseband DSP**: [`RangeDopplerProcessor`](crates/cleave-sdf/src/dsp.rs) pre-allocates all `rustfft` plans, scratch buffers, Hann windows, EMA static clutter cancellation state, and CPI matrices once per worker thread — enforced by a custom `#[global_allocator]` proof test in [`crates/cleave-sdf/tests/zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs).
- **Four-Stage Nanosecond Provenance**: Every [`SpatialAlert`](crates/glint-proto/src/frames.rs) carries `(t_rf_ingress_ns, t_cleave_done_ns, t_weft_infer_done_ns, t_alert_emit_ns)` via `quanta` for exact stage-by-stage latency attribution.
- **Non-Blocking Sensing Exposure**: [`glint-exposure`](crates/glint-exposure/src/lib.rs) publishes alerts over a bounded `tokio::sync::broadcast` ring so slow WebSocket subscribers never backpressure baseband DSP or AI inference.

---

## System Architecture

```mermaid
flowchart LR
    RF["6G ISAC Multi-Cell RF Stream<br/>(Mixed Comm + 28 GHz Sionna RT CIR Echoes)"] --> CS["CleaveSDF IngressSplitter<br/>(Lock-Free, Zero-Alloc)"]

    CS -->|"rtrb SPSC (Wait-Free)"| COMM["Live 6G User-Plane<br/>Communication Sink"]
    CS -->|"Bounded Lock-Free Queue<br/>(Drop-Oldest Policy)"| DSP["CleaveSDF DSP Workers<br/>(Zero-Alloc 2D rustfft + Clutter EMA)"]

    DSP -->|"DelayDopplerMap #[repr(C)]<br/>(t_rf_ingress, t_cleave_done)"| INF["WeftSDF Inference Engine<br/>(19.4 KiB DopplerNet ONNX/ORT or CA-CFAR)"]
    INF --> FUSE["MultiCellCorrelator<br/>(2D Gauss-Newton Trilateration<br/>+ 2D Doppler Velocity LS)"]
    FUSE --> TRACK["Lock-Free SpatialTrackTable<br/>(Fixed 64-Slot Alpha-Beta Filter)"]

    TRACK -->|"Non-Blocking Broadcast"| WS["glint-exposure (axum)<br/>WS /v1/ws/alerts & REST /v1/telemetry"]
    TRACK -->|"Zero-Copy #[repr(C)]"| UDP["UdpAlertSink / gRPC<br/>(glint_sdf.proto)"]
```

---

## Verified Benchmarks (3D NVIDIA Sionna RT Munich Dataset)

Evaluated head-to-head on **3D Mitsuba 3 / NVIDIA Sionna RT Munich street-canyon CIR traces** (`28 GHz / 400 MHz`, 240 CPIs × 4 gNB cells = 960 Range-Doppler maps, 4 interleaved communication frames per sensing echo) running our **19.4 KiB Range-Invariant `DopplerNet` ONNX model** (`96.35%` single-cell held-out validation accuracy, `1.000` clutter & pedestrian F1):

| System | Cells | E2E P50 | E2E P99 | GC Cycles | F1 Score | 2D Pos RMSE | RSS Drift (15s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GlintSDF (Lock-Free + CFAR)** | 4 | **291.1 μs** | **720.9 μs** | **0** | **0.993** | **3.84 m** | **0.00 MiB** (29.17 flat) |
| **GlintSDF (Lock-Free + Live ORT)** | 4 | **432.6 μs** | 1,366.0 μs | **0** | **1.000** | **0.97 m** | **+1.41 MiB** (58.05–59.46) |
| GoSDF (Goroutines + GC) | 4 | 556.5 μs | 1,011.2 μs | 2 (6 in 15s) | 0.390 | — | +10.56 MiB (25.27→35.83) |
| PythonSDF (`Queue` + NumPy + ORT) | 4 | 2,032.6 μs | 4,712.5 μs | 570 (15s) | 0.400 | — | +1.78 MiB (73.64→75.42) |
| **GlintSDF (Lock-Free + CFAR)** | 16 | **1,118.2 μs** | 5,881.9 μs | **0** | **0.947** | — | — |
| **GlintSDF (Lock-Free + Live ORT)** | 16 | **1,186.8 μs** | 6,336.5 μs | **0** | **0.989** | — | — |
| GoSDF (Goroutines + GC) | 16 | 1,788.2 μs | 4,288.8 μs | 7 | 0.114 | — | — |
| PythonSDF (`Queue` + NumPy + ORT) | 16 | 26,024.8 μs | 37,032.1 μs | PyGC/GIL | 0.118 | — | — |

- **Sub-Meter 2D Localization (0.97 m RMSE) & 1.000 F1** across 4 ray-traced Munich gNB cells (12.5× lower RMSE than single-cell 12.12 m).
- **21.9×–23.3× lower median latency** than Python at 16 concurrent cells (`1.12–1.19 ms` vs. `26.02 ms`).
- **0.00 MiB RSS drift** across 15s of continuous 4-cell streaming (`GlintSDF CFAR` flat at `29.17 MiB` vs. Go `+10.56 MiB` and Python `75.42 MiB`).
- **Flat 0.9 μs median communication latency** (0 dropped comm frames) from 1× up to 25× sensing burst spikes.

<p align="center">
  <img src="paper_figures/fig1_latency_scaling.png" width="49%" alt="1-16 Cell Latency Scaling"/>
  <img src="paper_figures/fig2_stage_breakdown.png" width="49%" alt="Stage-by-Stage Provenance Breakdown"/>
</p>
<p align="center">
  <img src="paper_figures/fig3_comm_isolation.png" width="49%" alt="Communication-Plane Isolation"/>
  <img src="paper_figures/fig5_memory_stability.png" width="49%" alt="Sustained RSS Memory and Latency Stability"/>
</p>
<p align="center">
  <img src="paper_figures/fig4_range_doppler_heatmap.png" width="82%" alt="3D Sionna RT Munich Range-Doppler Heatmaps"/>
</p>

---

## Workspace & Crate Overview

| Crate / Directory | Role | Key Exports / Entrypoints |
| :--- | :--- | :--- |
| [`crates/glint-proto`](crates/glint-proto) | Zero-copy `#[repr(C)]` ABI, `quanta` clock & gRPC schema | `RadioFrame`, `CirEcho`, `DelayDopplerMap`, `SpatialAlert`, `StageTimestamps`, [`glint_sdf.proto`](crates/glint-proto/proto/glint_sdf.proto) |
| [`crates/cleave-sdf`](crates/cleave-sdf) | Lock-free ingress splitter & zero-alloc 2D FFT DSP | `IngressSplitter`, `RangeDopplerProcessor`, `CleavePipeline`, [`zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs) |
| [`crates/weft-sdf`](crates/weft-sdf) | AI inference (`ort` / CA-CFAR), 2D fusion & tracking | `SensingInferenceEngine`, `OrtInferenceEngine`, `CfarHeuristicEngine`, `MultiCellCorrelator`, `SpatialTrackTable`, `WeftEngine` |
| [`crates/glint-exposure`](crates/glint-exposure) | 3GPP-style async WebSocket/REST alert broker | `BroadcastAlertSink`, `build_router`, `glint-sdf-server` binary |
| [`crates/glint-bench`](crates/glint-bench) | Multi-cell load generator, stress & baseline harness | `glint-bench` binary (`--cells`, `--onnx-model`, `--comm-spike-sweep`, `--stress-secs`) |
| [`baselines/`](baselines) | Cross-language SDF reference baselines | Go 1.24 GC baseline ([`go_sdf_baseline`](baselines/go_sdf_baseline/main.go)) & Python ORT baseline ([`python_sdf_baseline.py`](baselines/python_sdf_baseline.py)) |
| [`sionna_rt_gen/`](sionna_rt_gen) | 3D Sionna RT dataset & ONNX `DopplerNet` pipeline | [`generate_isac_scene.py`](sionna_rt_gen/generate_isac_scene.py), [`train_export_onnx.py`](sionna_rt_gen/train_export_onnx.py), [Colab+ GPU Notebook](https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg) |
| [`scripts/`](scripts) & [`paper/`](paper) | Plotting & optional IEEEtran LaTeX reference draft | [`plot_paper_figures.py`](scripts/plot_paper_figures.py), [`glintsdf_twc.tex`](paper/glintsdf_twc.tex), [`references.bib`](paper/references.bib) |

---

## Quickstart & Reproducibility

### 1. Lint, Test & Build (Zero Warnings)
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
```

### 2. Generate Multi-Cell 6G ISAC Traces & Train `DopplerNet` ONNX
```bash
# GPU / Colab+ with NVIDIA Sionna RT (`sionna-rt` + `mitsuba`):
python3 sionna_rt_gen/generate_isac_scene.py \
  --mode sionna --cells 4 --cpis 240 \
  --out sionna_rt_gen/traces/munich_sionna_4cell.bin

# Or CPU-only synthetic fallback: --mode synthetic

# Train & verify 19.4 KiB Range-Invariant DopplerNet ONNX model
python3 sionna_rt_gen/train_export_onnx.py \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --out sionna_rt_gen/models/range_doppler_cnn.onnx
```

### 3. Run Benchmarks (1–16 Cells, Live ORT, Comm Isolation & 15s RSS Stress Test)
```bash
ORT_LIB=$(python3 -c "import onnxruntime, pathlib; print(next(pathlib.Path(onnxruntime.__file__).parent.glob('capi/libonnxruntime.so*')))")

# GlintSDF (CFAR) + Rust MutexBaseline + Comm-Plane Spike Sweep
./target/release/glint-bench --cells 1,2,4,8,16 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --comm-spike-sweep --json-out bench_cfar.json --comm-json-out comm_isolation.json

# GlintSDF with Live ONNX Runtime (`ort`) + 15s RSS Stability Stress Test
ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench --cells 1,2,4,8,16 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --json-out bench_ort.json

ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench --stress-secs 15 --stress-cells 4 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --stress-json-out rust_ort_stress.json

# Go 1.24 (GC) & Python (ORT) Baselines
(cd baselines/go_sdf_baseline && go run . --cells 1,2,4,8,16 --trace ../../sionna_rt_gen/traces/munich_sionna_4cell.bin --json-out ../../go_scaling.json)
python3 baselines/python_sdf_baseline.py --cells 1,2,4,8,16 --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --json-out python_scaling.json
```

### 4. Launch the Live 3GPP Sensing Exposure Microservice
```bash
./target/release/glint-sdf-server --bind 0.0.0.0:8080 --cells 4
# Endpoints:
#   GET http://localhost:8080/health
#   GET http://localhost:8080/v1/telemetry
#   WS  ws://localhost:8080/v1/ws/alerts?max_range_m=15&min_confidence=0.7
```

---

## 6G Rust & NVIDIA Ecosystem

| Project | Role | Link |
| :--- | :--- | :--- |
| **TESSERON** | Cross-repo integration playground & full GlintSDF architecture/ABI handoff docs | [`DuhItzAniket/TESSERON/GlintSDF`](https://github.com/DuhItzAniket/TESSERON/tree/main/GlintSDF) |
| **BorrowPHY** | Layer-1 memory-safe, zero-copy Rust baseband PHY | [`DuhItzAniket/BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY) |
| **Ferricage** | Sandboxed Wasmtime AOT real-time AI dApps for 6G Distributed Units | [`DuhItzAniket/Ferricage`](https://github.com/DuhItzAniket/Ferricage) |
| **PithRoute** | Semantic-aware 6G core routing & trajectory-aware traffic steering | [`DuhItzAniket/PithRoute`](https://github.com/DuhItzAniket/PithRoute) |
| **NVIDIA Sionna RT** | 3D differentiable ray tracing (Mitsuba 3 Munich urban street canyon) | [`NVlabs/sionna`](https://github.com/NVlabs/sionna) |
| **NVIDIA Aerial** | GPU-accelerated AI-RAN & CUDA baseband framework | [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) · [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework) |

---

## License & Citation

Licensed under the [Apache License 2.0](LICENSE). See [CHANGELOG.md](CHANGELOG.md) for release history and [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{kumar2026glintsdf,
  title   = {GlintSDF: Lock-Free Rust Sensing Data Function for Real-Time 6G Integrated Sensing and Communications},
  author  = {Aniket Kumar},
  version = {0.2.1},
  year    = {2026},
  url     = {https://github.com/DuhItzAniket/GlintSDF}
}
```
