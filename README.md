<div align="center">

# GlintSDF

**A Lock-Free Rust Sensing Data Function (SDF) for Real-Time 6G Integrated Sensing and Communications (ISAC)**

[![CI](https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange.svg?logo=rust)](Cargo.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg)
[![Target Venues](https://img.shields.io/badge/Venues-IEEE_TWC_%7C_ACM_CoNEXT_%7C_IEEE_DySPAN-0A66C2.svg)](paper/glintsdf_twc.tex)

*Zero-GC, zero-allocation baseband Range-Doppler DSP, live ONNX Runtime (`ort`) spatial AI inference, 2D Gauss-Newton multi-cell trilateration, and 3GPP-style Sensing Exposure API — engineered for the NVIDIA 6G Developer Program.*

</div>

---

## Overview

In 6G **Integrated Sensing and Communications (ISAC)**, the same mmWave or sub-THz OFDM waveform simultaneously carries user-plane data and acts as a high-resolution radar to detect drones, vehicles, and pedestrians. To expose this spatial awareness to safety-critical applications, 3GPP 6G architecture studies introduce the **Sensing Data Function (SDF)**.

**GlintSDF** is a reference, lock-free Rust SDF microservice designed to eliminate garbage-collector pauses, mutex contention, and communication-plane head-of-line blocking under high-rate multi-cell RF sensing bursts.

### Strict Systems Invariants
- **Wait-Free Communication Isolation**: [`CleaveSDF`](crates/cleave-sdf/src/ingress.rs) routes live 6G communication payloads onto a dedicated wait-free `rtrb` SPSC ring buffer while applying an explicit **drop-oldest** backpressure policy on bounded sensing queues — ensuring live communications never stall during 25× sensing bursts.
- **Zero-Allocation Baseband DSP**: [`RangeDopplerProcessor`](crates/cleave-sdf/src/dsp.rs) pre-allocates all `rustfft` plans, scratch buffers, Hann windows, EMA clutter subtraction state, and CPI matrices once per worker thread (enforced by [`tests/zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs)).
- **Four-Stage Nanosecond Provenance**: Every emitted [`SpatialAlert`](crates/glint-proto/src/frames.rs) carries `(t_rf_ingress_ns, t_cleave_done_ns, t_weft_infer_done_ns, t_alert_emit_ns)` via `quanta` for exact stage-by-stage latency attribution.

---

## System Architecture

```mermaid
flowchart LR
    RF["6G ISAC Multi-Cell RF Stream<br/>(Mixed Comm + 28 GHz CIR Pilot Echoes)"] --> CS["CleaveSDF IngressSplitter<br/>(Lock-Free, Zero-Alloc)"]

    CS -->|"rtrb SPSC (Wait-Free)"| COMM["Live 6G User-Plane<br/>Communication Sink"]
    CS -->|"Bounded Lock-Free Queue<br/>(Drop-Oldest Policy)"| DSP["CleaveSDF DSP Workers<br/>(Zero-Alloc 2D rustfft + Clutter EMA)"]

    DSP -->|"DelayDopplerMap #[repr(C)]<br/>(t_rf_ingress, t_cleave_done)"| INF["WeftSDF Inference Engine<br/>(ort ONNX / TensorRT EP or CA-CFAR)"]
    INF --> FUSE["MultiCellCorrelator<br/>(2D Gauss-Newton Trilateration<br/>+ 2D Doppler Velocity LS)"]
    FUSE --> TRACK["Lock-Free SpatialTrackTable<br/>(Alpha-Beta Kinematic Filter)"]

    TRACK -->|"Non-Blocking Broadcast"| WS["glint-exposure (axum)<br/>WS /v1/ws/alerts & REST /v1/telemetry"]
    TRACK -->|"Zero-Copy #[repr(C)]"| UDP["UdpAlertSink / gRPC<br/>(glint_sdf.proto)"]
```

---

## Experimental Highlights (4 Concurrent 28 GHz / 400 MHz gNB Cells)

Evaluated head-to-head on multi-cell 28 GHz / 400 MHz urban ISAC CIR traces (120 CPIs × 32 slow-time symbols × 64 delay taps, 4 interleaved communication frames per sensing echo):

| System (4 Concurrent Cells) | E2E P50 | E2E P99 | E2E P99.9 | GC Cycles | F1 Score | 2D Pos RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GlintSDF (Lock-Free + CFAR)** | **256.3 μs** | **642.6 μs** | **1,005.1 μs** | **0** | **0.986** | **3.82 m** |
| **GlintSDF (Lock-Free + Live ORT)** | **471.6 μs** | 2,101.2 μs | 3,278.8 μs | **0** | **0.991** | **4.04 m** |
| GoSDF (Goroutines + GC) | 559.3 μs | 1,262.9 μs | 1,744.4 μs | 2 | 0.389 | — |
| PythonSDF (`Queue` + NumPy + ORT) | 1,372.1 μs | 5,027.9 μs | 5,891.3 μs | Python GC/GIL | 0.367 | — |

- **2.2×–5.4× lower median latency** and **2.0×–7.8× lower P99 tail latency** vs. Go (GC) and Python (ORT).
- **3.2× better 2D localization accuracy** (3.82 m vs. 12.27 m single-cell baseline) via damped 2D Gauss-Newton trilateration.
- **Flat 0.9 μs median communication latency** (0 dropped comm frames) from 1× up to 25× sensing burst spikes.

<p align="center">
  <img src="paper_figures/fig1_latency_scaling.png" width="49%" alt="Latency Scaling"/>
  <img src="paper_figures/fig2_stage_breakdown.png" width="49%" alt="Stage Breakdown"/>
</p>
<p align="center">
  <img src="paper_figures/fig3_comm_isolation.png" width="49%" alt="Comm Isolation"/>
  <img src="paper_figures/fig4_range_doppler_heatmap.png" width="49%" alt="Range-Doppler Heatmaps"/>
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
│   └── glint-bench/                                    # Multi-cell load generator, RMSE/F1 eval, comm sweep & Mutex baseline
├── baselines/
│   ├── go_sdf_baseline/                                # Go 1.24 goroutines + channels + GC baseline
│   └── python_sdf_baseline.py                          # Python queue.Queue + NumPy FFT + ONNX Runtime baseline
├── sionna_rt_gen/
│   ├── generate_isac_scene.py                          # Dual-mode NVIDIA Sionna RT (3D Munich) + synthetic CIR generator
│   ├── train_export_onnx.py                            # Range-Doppler neural classifier trainer & ONNX opset-17 exporter
│   └── 01_sionna_rt_isac_and_onnx_train.ipynb          # Colab+ GPU notebook for 3D Mitsuba 3 ray tracing & PyTorch CNN
├── scripts/
│   └── plot_paper_figures.py                           # Camera-ready IEEE PNG + vector PDF figure generator
├── paper/
│   └── glintsdf_twc.tex                                # IEEEtran 2-column manuscript draft
└── paper_figures/                                      # Generated PNG & vector PDF evaluation figures
```

---

## Quickstart & Reproducibility

### 1. Build & Run All Rust Unit + Invariant Proof Tests
```bash
cargo test --workspace
cargo build --workspace --release
```

### 2. Generate Multi-Cell 6G ISAC CIR Traces & Train ONNX Model
```bash
# Synthetic 28 GHz / 400 MHz 4-cell trace (CPU fallback)
python3 sionna_rt_gen/generate_isac_scene.py \
  --mode synthetic --cells 4 --cpis 120 \
  --out sionna_rt_gen/traces/munich_isac_4cell.bin

# Train & export ONNX classifier ([1, 1, 32, 64] -> [1, 4] logits)
python3 sionna_rt_gen/train_export_onnx.py \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --out sionna_rt_gen/models/range_doppler_cnn.onnx
```
> **GPU 3D Ray Tracing**: Open [`01_sionna_rt_isac_and_onnx_train.ipynb`](https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg) in **Google Colab+ (T4/L4/A100)** to ray-trace the 3D Munich urban street canyon with **NVIDIA Sionna RT** (`--mode sionna`) and train the PyTorch CNN.

### 3. Run All 4-Way Benchmarks & Regenerate Paper Figures
```bash
# 1. GlintSDF (CFAR) + Rust MutexBaseline + Communication-Plane Isolation Sweep
./target/release/glint-bench --cells 1,2,4 \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --comm-spike-sweep --json-out bench_cfar.json --comm-json-out comm_isolation.json

# 2. GlintSDF with live ONNX Runtime (`ort`)
ORT_DYLIB_PATH=$(python3 -c "import onnxruntime, pathlib; print(next(pathlib.Path(onnxruntime.__file__).parent.glob('capi/libonnxruntime.so*')))") \
./target/release/glint-bench --cells 1,2,4 \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx \
  --json-out bench_ort.json

# 3. Go 1.24 (GC) & Python (ORT) Baselines
(cd baselines/go_sdf_baseline && go run . --cells 1,2,4 --trace ../../sionna_rt_gen/traces/munich_isac_4cell.bin --json-out ../../go_baseline.json)
python3 baselines/python_sdf_baseline.py --cells 1,2,4 --trace sionna_rt_gen/traces/munich_isac_4cell.bin --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --json-out python_baseline.json

# 4. Generate camera-ready PNG + PDF figures
python3 scripts/plot_paper_figures.py \
  --rust-cfar bench_cfar.json --rust-ort bench_ort.json \
  --go-base go_baseline.json --python-base python_baseline.json \
  --comm-sweep comm_isolation.json --out-dir paper_figures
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

## NVIDIA 6G Developer Program Ecosystem
- **3D Ray Tracing**: [`NVlabs/sionna`](https://github.com/NVlabs/sionna) — Sionna RT / Mitsuba 3 Munich urban street canyon CIR generation
- **AI-RAN & Core Integration**: [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework)
- **GPU-Accelerated Baseband & TensorRT EP**: [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)

---

## Citation

If you use **GlintSDF** in your research, please cite:

```bibtex
@misc{kumar2026glintsdf,
  title  = {GlintSDF: A Lock-Free Rust Sensing Data Function for Real-Time 6G Integrated Sensing and Communications},
  author = {Aniket Kumar},
  year   = {2026},
  url    = {https://github.com/DuhItzAniket/GlintSDF}
}
```
