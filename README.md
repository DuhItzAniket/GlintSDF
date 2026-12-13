<div align="center">

# GlintSDF

**A Lock-Free Rust Sensing Data Function (SDF) for Real-Time 6G Integrated Sensing and Communications (ISAC)**

[![CI](https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DuhItzAniket/GlintSDF?color=0A66C2)](https://github.com/DuhItzAniket/GlintSDF/releases)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange.svg?logo=rust)](Cargo.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg)
[![Target Venues](https://img.shields.io/badge/Venues-IEEE_TWC_%7C_ACM_CoNEXT_%7C_IEEE_DySPAN-0A66C2.svg)](paper/glintsdf_twc.tex)

*Zero-GC, zero-allocation baseband Range-Doppler DSP, live 19.4 KiB ONNX Runtime (`ort`) spatial AI inference, 2D Gauss-Newton multi-cell trilateration (0.97 m RMSE), and 3GPP-style Sensing Exposure API — validated on 3D NVIDIA Sionna RT (Mitsuba 3) Munich channels.*

</div>

---

## Overview

In 6G **Integrated Sensing and Communications (ISAC)**, the same mmWave or sub-THz OFDM waveform simultaneously transports user-plane traffic and acts as a high-resolution radar to localize drones, vehicles, and pedestrians. To expose this capability to safety-critical applications, 3GPP TR 22.837 introduces the **Sensing Data Function (SDF)**.

**GlintSDF** is a reference, lock-free Rust SDF microservice engineered to eliminate garbage-collector pauses, mutex contention, and communication-plane head-of-line blocking under high-rate multi-cell RF sensing bursts.

### Strict Systems Invariants
- **Wait-Free Communication Isolation**: [`CleaveSDF`](crates/cleave-sdf/src/ingress.rs) routes live 6G communication payloads onto a dedicated wait-free `rtrb` SPSC ring buffer while applying an explicit **drop-oldest** backpressure policy on bounded sensing queues — maintaining flat **0.9 μs** communication latency even under 25× sensing bursts.
- **Zero-Allocation Baseband DSP**: [`RangeDopplerProcessor`](crates/cleave-sdf/src/dsp.rs) pre-allocates all `rustfft` plans, scratch buffers, Hann windows, EMA clutter subtraction state, and CPI matrices once per worker thread (enforced by [`tests/zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs)).
- **Four-Stage Nanosecond Provenance**: Every emitted [`SpatialAlert`](crates/glint-proto/src/frames.rs) carries `(t_rf_ingress_ns, t_cleave_done_ns, t_weft_infer_done_ns, t_alert_emit_ns)` via `quanta` for exact stage-by-stage latency attribution.

---

## System Architecture

```mermaid
flowchart LR
    RF["6G ISAC Multi-Cell RF Stream<br/>(Mixed Comm + 28 GHz Sionna RT CIR Echoes)"] --> CS["CleaveSDF IngressSplitter<br/>(Lock-Free, Zero-Alloc)"]

    CS -->|"rtrb SPSC (Wait-Free)"| COMM["Live 6G User-Plane<br/>Communication Sink"]
    CS -->|"Bounded Lock-Free Queue<br/>(Drop-Oldest Policy)"| DSP["CleaveSDF DSP Workers<br/>(Zero-Alloc 2D rustfft + Clutter EMA)"]

    DSP -->|"DelayDopplerMap #[repr(C)]<br/>(t_rf_ingress, t_cleave_done)"| INF["WeftSDF Inference Engine<br/>(19.4 KiB DopplerNet ONNX/ORT or CA-CFAR)"]
    INF --> FUSE["MultiCellCorrelator<br/>(2D Gauss-Newton Trilateration<br/>+ 2D Doppler Velocity LS)"]
    FUSE --> TRACK["Lock-Free SpatialTrackTable<br/>(Alpha-Beta Kinematic Filter)"]

    TRACK -->|"Non-Blocking Broadcast"| WS["glint-exposure (axum)<br/>WS /v1/ws/alerts & REST /v1/telemetry"]
    TRACK -->|"Zero-Copy #[repr(C)]"| UDP["UdpAlertSink / gRPC<br/>(glint_sdf.proto)"]
```

---

## Experimental Highlights (3D NVIDIA Sionna RT Munich Dataset)

Evaluated head-to-head on **3D Mitsuba 3 / NVIDIA Sionna RT Munich street-canyon CIR traces** (`28 GHz / 400 MHz`, 240 CPIs × 4 gNB cells = 960 Range-Doppler maps, 4 interleaved communication frames per sensing echo) using our **19.4 KiB Range-Invariant DopplerNet ONNX model** (96.35% single-cell held-out validation accuracy, 1.000 clutter & pedestrian F1):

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

- **Sub-meter (0.97 m) 2D Localization & 1.000 F1** across 4 ray-traced Munich gNB cells (12.5× lower RMSE than single-cell 12.12 m).
- **21.9×–23.3× lower median latency** than Python at 16 concurrent cells (`1.12–1.19 ms` vs. `26.02 ms`).
- **0.00 MiB RSS drift** across 15 seconds of continuous 4-cell streaming (`GlintSDF CFAR` flat at `29.17 MiB` vs. Go `+10.56 MiB` and Python `75.42 MiB`).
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

## Repository Structure

```text
GlintSDF/
├── Cargo.toml                                          # Rust workspace manifest
├── crates/
│   ├── glint-proto/                                    # #[repr(C)] zero-copy frames, quanta clock & gRPC proto
│   │   └── proto/glint_sdf.proto                       # 3GPP-style SensingDataFunction gRPC schema
│   ├── cleave-sdf/                                     # Lock-free ingress splitter (rtrb + drop-oldest) & zero-alloc 2D FFT
│   │   └── tests/zero_alloc_dsp.rs                     # Global-allocator proof of 0 heap allocations in DSP hot loop
│   ├── weft-sdf/                                       # ort (ONNX Runtime) / CA-CFAR, 2D Gauss-Newton fusion & tracking
│   ├── glint-exposure/                                 # Async axum WebSocket (/v1/ws/alerts) & REST (/v1/telemetry) broker
│   └── glint-bench/                                    # 1-16+ cell load gen, RMSE/F1 eval, comm sweep & RSS stress test
├── baselines/
│   ├── go_sdf_baseline/                                # Go 1.24 goroutines + channels + GC baseline & stress harness
│   └── python_sdf_baseline.py                          # Python queue.Queue + NumPy FFT + ONNX Runtime baseline & stress harness
├── sionna_rt_gen/
│   ├── generate_isac_scene.py                          # Dual-mode NVIDIA Sionna RT 1.x/2.x (3D Munich) + synthetic CIR generator
│   ├── train_export_onnx.py                            # Range-Invariant DopplerNet trainer & ONNX opset-18 exporter (19.4 KiB)
│   └── 01_sionna_rt_isac_and_onnx_train.ipynb          # Colab+ GPU notebook for 3D Mitsuba 3 ray tracing & DopplerNet export
├── scripts/
│   └── plot_paper_figures.py                           # Camera-ready IEEE PNG + vector PDF figure generator (Figs 1-5)
├── paper/
│   ├── glintsdf_twc.tex                                # Camera-ready IEEEtran 2-column manuscript
│   └── references.bib                                  # BibTeX bibliography (3GPP TR 22.837, Sionna RT, Aerial, ISAC)
└── paper_figures/                                      # Generated PNG & vector PDF evaluation figures
```

---

## Quickstart & Reproducibility

### 1. Build & Run All Rust Unit + Invariant Proof Tests
```bash
cargo test --workspace
cargo build --workspace --release
```

### 2. Generate 3D Sionna RT (or Synthetic) Traces & Train DopplerNet ONNX
```bash
# On GPU / Colab+ with NVIDIA Sionna RT (`sionna-rt` + `mitsuba`):
python3 sionna_rt_gen/generate_isac_scene.py \
  --mode sionna --cells 4 --cpis 240 \
  --out sionna_rt_gen/traces/munich_sionna_4cell.bin

# Or CPU synthetic fallback: --mode synthetic

# Train & verify 19.4 KiB Range-Invariant DopplerNet ONNX model
python3 sionna_rt_gen/train_export_onnx.py \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --out sionna_rt_gen/models/range_doppler_cnn.onnx
```

### 3. Run All Benchmarks (1–16 Cell Scaling, Comm Isolation & 15s Stability Stress Test)
```bash
ORT_LIB=$(python3 -c "import onnxruntime, pathlib; print(next(pathlib.Path(onnxruntime.__file__).parent.glob('capi/libonnxruntime.so*')))")

# 1. GlintSDF (CFAR) + Rust MutexBaseline + Communication-Plane Isolation Sweep
./target/release/glint-bench --cells 1,2,4,8,16 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --comm-spike-sweep --json-out bench_cfar.json --comm-json-out comm_isolation.json

# 2. GlintSDF with live ONNX Runtime (`ort`) + 15s sustained RSS stability stress tests
ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench --cells 1,2,4,8,16 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --json-out bench_ort.json

./target/release/glint-bench --stress-secs 15 --stress-cells 4 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --stress-json-out rust_cfar_stress.json

ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench --stress-secs 15 --stress-cells 4 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --stress-json-out rust_ort_stress.json

# 3. Go 1.24 (GC) & Python (ORT) Scaling + Stress Baselines
(cd baselines/go_sdf_baseline && \
  go run . --cells 1,2,4,8,16 --trace ../../sionna_rt_gen/traces/munich_sionna_4cell.bin --json-out ../../go_scaling.json && \
  go run . --stress-secs 15 --stress-cells 4 --trace ../../sionna_rt_gen/traces/munich_sionna_4cell.bin --stress-json-out ../../go_stress.json)

python3 baselines/python_sdf_baseline.py --cells 1,2,4,8,16 --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --json-out python_scaling.json
python3 baselines/python_sdf_baseline.py --stress-secs 15 --stress-cells 4 --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --stress-json-out python_stress.json

# 4. Generate all 5 camera-ready IEEE figures (PNG + PDF)
python3 scripts/plot_paper_figures.py \
  --rust-cfar bench_cfar.json --rust-ort bench_ort.json \
  --go-base go_scaling.json --python-base python_scaling.json \
  --comm-sweep comm_isolation.json \
  --rust-cfar-stress rust_cfar_stress.json --rust-stress rust_ort_stress.json \
  --go-stress go_stress.json --python-stress python_stress.json \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --out-dir paper_figures
```

### 4. Launch the Live 3GPP Sensing Exposure Microservice
```bash
./target/release/glint-sdf-server --bind 0.0.0.0:8080 --cells 4
```

---

## NVIDIA 6G Developer Program Ecosystem
- **3D Ray Tracing**: [`NVlabs/sionna`](https://github.com/NVlabs/sionna) — Sionna RT (`PathSolver` / Mitsuba 3) Munich urban street canyon CIR generation
- **AI-RAN & Core Integration**: [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework)
- **GPU-Accelerated Baseband & TensorRT EP**: [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)

---

## Citation

```bibtex
@misc{kumar2026glintsdf,
  title  = {GlintSDF: A Lock-Free Rust Sensing Data Function for Real-Time 6G Integrated Sensing and Communications},
  author = {Aniket Kumar},
  year   = {2026},
  url    = {https://github.com/DuhItzAniket/GlintSDF}
}
```
