<p align="center">
  <img src="assets/glintsdf_banner.png" alt="GlintSDF — Lock-Free Rust Sensing Data Function for 6G ISAC" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml/badge.svg" alt="GlintSDF CI"/></a>
  <a href="https://github.com/DuhItzAniket/GlintSDF/releases"><img src="https://img.shields.io/github/v/release/DuhItzAniket/GlintSDF?color=76B900&labelColor=0A0D0E" alt="Latest Release"/></a>
  <img src="https://img.shields.io/badge/Rust-2021_Edition-000000?logo=rust&logoColor=white" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/NVIDIA_6G-Sionna_RT_%C2%B7_AI_Aerial-76B900?logo=nvidia&logoColor=white" alt="NVIDIA 6G Program"/>
  <img src="https://img.shields.io/badge/DSP_Hot--Path-0_Heap_Allocs-00D4FF?labelColor=0A0D0E" alt="Zero Heap Allocations"/>
  <img src="https://img.shields.io/badge/Clippy-0_Warnings-10B981?labelColor=0A0D0E" alt="Zero Clippy Warnings"/>
  <a href="https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-FFFFFF?labelColor=0A0D0E" alt="Apache 2.0 License"/></a>
</p>

---

## Overview

In **6G Integrated Sensing and Communications (ISAC)**, a single millimeter-wave or sub-THz OFDM waveform simultaneously carries user-plane communication payloads and acts as a high-resolution radar to detect, classify, and localize drones, vehicles, and pedestrians. To expose this spatial perception to external safety-critical applications, 3GPP TR 22.837 introduces the **Sensing Data Function (SDF)**.

**GlintSDF** is a standalone, lock-free Rust SDF microservice built for the **NVIDIA 6G Developer Program**. It eliminates garbage-collector pauses, mutex stalls, and communication-plane head-of-line blocking under high-rate multi-cell RF sensing bursts—combining wait-free communication isolation (`rtrb`), zero-allocation 2D Range-Doppler FFT processing (`rustfft`), live ONNX Runtime (`ort`) spatial AI (`19.4 KiB` Range-Invariant `DopplerNet`), 2D Gauss-Newton multi-cell trilateration, and a non-blocking 3GPP-style async WebSocket/REST & UDP/gRPC exposure broker.

> **Unified 6G Stack Lineage ([`TESSERON v1.0.0`](https://github.com/DuhItzAniket/TESSERON)):** **GlintSDF** is the ISAC sensing pillar of the four-repo NVIDIA 6G Rust research suite—alongside [`BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY), [`Ferricage`](https://github.com/DuhItzAniket/Ferricage), and [`PithRoute`](https://github.com/DuhItzAniket/PithRoute)—whose architecture evolved directly into **`Kovara` (`kovara-sdf`)**, Engine #3 of the unified sub-250 µs **[`TESSERON`](https://github.com/DuhItzAniket/TESSERON)** 6G AI-RAN stack.

### Strict Systems Invariants
- **Wait-Free Communication Isolation**: [`IngressSplitter`](crates/cleave-sdf/src/ingress.rs) routes live 6G communication frames over a dedicated wait-free `rtrb` SPSC ring buffer while enforcing an explicit **drop-oldest** backpressure policy on bounded sensing queues—keeping live communication latency flat at **0.9 µs** with **0 drops** even under **25× sensing bursts**.
- **Provably Zero-Allocation Baseband DSP**: [`RangeDopplerProcessor`](crates/cleave-sdf/src/dsp.rs) pre-allocates all `rustfft` plans, scratch buffers, Hann windows, EMA static clutter cancellation state, and CPI matrices once per cell worker thread—verified by a custom `#[global_allocator]` integration test ([`tests/zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs)) proving **0 heap allocations** across 50 consecutive CPIs.
- **Four-Stage Nanosecond Provenance**: Every [`SpatialAlert`](crates/glint-proto/src/frames.rs) carries `(t_rf_ingress_ns, t_cleave_done_ns, t_weft_infer_done_ns, t_alert_emit_ns)` via a monotonic `quanta` clock for exact stage-by-stage latency attribution.
- **Non-Blocking Sensing Exposure**: [`glint-exposure`](crates/glint-exposure/src/lib.rs) bridges `WeftSDF` to external WebSocket subscribers over a bounded `tokio::sync::broadcast` ring so slow clients never backpressure RF DSP or AI inference.

---

## System Architecture

<p align="center">
  <img src="assets/glintsdf_architecture.svg" alt="GlintSDF Lock-Free Pipeline Architecture" width="100%"/>
</p>

### How GlintSDF Integrates Inside the **TESSERON** 6G AI-RAN Ecosystem

All four standalone NVIDIA 6G Rust prototypes were unified into **[`TESSERON`](https://github.com/DuhItzAniket/TESSERON)** (`v1.0.0`), closing the full **Spatial-to-Semantic 6G loop (`Sense → Calibrate → Control → Decode → Route`) in `184.82 µs` P50** inside a single `250 µs` ($\mu=2$) 28 GHz FR2 slot:

```mermaid
flowchart LR
    subgraph SENS["ISAC Sensing Pillar"]
        GLINT["GlintSDF (this repo)<br/>-> TESSERON Engine 3: Kovara<br/>Lock-Free 2D FFT · DopplerNet · 2D/3D Fusion"]
    end

    subgraph PHY["Neural PHY Pillar"]
        BORROW["BorrowPHY (v2.0.0)<br/>-> TESSERON Engine 2: Kymara<br/>Affine Typestate CUDA-Graph · TensorRT FP16"]
    end

    subgraph DU["Real-Time DU Control Pillar"]
        FERRI["Ferricage (v1.2.0)<br/>-> TESSERON Engine 4: Apsidal<br/>Wasmtime AOT SIMD128 Sandbox (<200 ns Swap)"]
    end

    subgraph UPF["Semantic Transport Pillar"]
        PITH["PithRoute (v1.0.1)<br/>-> TESSERON Engine 5: Oktara<br/>TBS-Atomic Tensor Pruner · QUIC RFC 9221"]
    end

    ZEV["TESSERON Substrate: Zevrik (64B Seqlock + Aerial E3 /dev/shm) & Collima (Sionna 2.2.1 DTIL RCU Twin)"]

    BORROW -->|"CIR Echoes + Comm"| GLINT
    GLINT -->|"SpatialAlert / Blockage TTA"| FERRI
    FERRI -->|"Sub-ms MCS / Beam / Profile Grant"| BORROW
    FERRI -->|"Pre-Blockage Prune Hint"| PITH
    GLINT -.-> ZEV
    BORROW -.-> ZEV
    FERRI -.-> ZEV
    PITH -.-> ZEV
```

| Repository | Release | TESSERON Engine | Architectural Role in the 6G AI-RAN Stack |
| :--- | :---: | :--- | :--- |
| **[`TESSERON`](https://github.com/DuhItzAniket/TESSERON)** | `v1.0.0` | **All 6 Engines** (`Zevrik`, `Kymara`, `Kovara`, `Apsidal`, `Oktara`, `Collima`) | Unified sub-250 µs Spatial-to-Semantic 6G AI-RAN stack (`184.82 µs` P50, `97.75%` slot hit rate, `1.31%` 28 GHz NLoS BLER, NVIDIA Aerial E3 `/dev/shm` + Sionna 2.2.1 DTIL). |
| **[`GlintSDF`](https://github.com/DuhItzAniket/GlintSDF)** *(this repo)* | `v0.2.2` | **`Kovara`** (`kovara-sdf`) | Lock-free 6G ISAC Sensing Data Function: wait-free comm/sensing split, zero-alloc 2D Range-Doppler FFT, `19.4 KiB` ONNX `DopplerNet`, 2D Gauss-Newton trilateration (`0.97 m` RMSE). *(In TESSERON's 6-way ablation, removing `Kovara` increases 28 GHz NLoS BLER from `1.31% → 76.58%` and outage from `1.50 ms → 54.00 ms`.)* |
| **[`BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY)** | `v2.0.0` | **`Kymara`** (`kymara-phy`) | Memory-safe, zero-copy Rust runtime for NVIDIA Sionna 5G/6G neural receivers via TensorRT 10/11 FP16 DMA with compile-time affine typestate CUDA stream safety (`128 µs` $\mu=2$ real-time). |
| **[`Ferricage`](https://github.com/DuhItzAniket/Ferricage)** | `v1.2.0` | **`Apsidal`** (`apsidal-sdk` / `apsidal-du`) | Deterministic, zero-alloc Rust + WebAssembly (`wasmtime` AOT SIMD128) sandbox for sub-millisecond AI dApps inside 6G O-RAN Distributed Units (`< 200 ns` fault containment swap). |
| **[`PithRoute`](https://github.com/DuhItzAniket/PithRoute)** | `v1.0.1` | **`Oktara`** (`oktara-upf`) | Memory-safe, zero-copy Rust 6G Semantic User Plane Function (`GistUPF` + `PareUPF`, QUIC RFC 9221 datagrams) with NVIDIA Sionna 5G NR LDPC and split-DNN tensor pruning. |

---

## Verified Benchmarks (3D NVIDIA Sionna RT Munich Dataset)

Evaluated head-to-head on **3D Mitsuba 3 / NVIDIA Sionna RT Munich street-canyon CIR traces** (`28 GHz / 400 MHz`, `240 CPIs × 4 gNB cells = 960 Range-Doppler maps`, 4 interleaved 6G communication frames per sensing echo) running our **`19.4 KiB` Range-Invariant `DopplerNet` ONNX model** (`96.35%` single-cell held-out validation accuracy, `1.000` clutter & pedestrian F1):

| System | Cells | E2E P50 | E2E P99 | GC Cycles | F1 Score | 2D Pos RMSE | RSS Drift (15s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GlintSDF (Lock-Free + CFAR)** | 4 | **291.1 µs** | **720.9 µs** | **0** | **0.993** | **3.84 m** | **0.00 MiB** (29.17 flat) |
| **GlintSDF (Lock-Free + Live ORT)** | 4 | **432.6 µs** | 1,366.0 µs | **0** | **1.000** | **0.97 m** | **+1.41 MiB** (58.05–59.46) |
| GoSDF (Goroutines + GC) | 4 | 556.5 µs | 1,011.2 µs | 2 (6 in 15s) | 0.390 | — | +10.56 MiB (25.27→35.83) |
| PythonSDF (`Queue` + NumPy + ORT) | 4 | 2,032.6 µs | 4,712.5 µs | 570 (15s) | 0.400 | — | +1.78 MiB (73.64→75.42) |
| **GlintSDF (Lock-Free + CFAR)** | 16 | **1,118.2 µs** | 5,881.9 µs | **0** | **0.947** | — | — |
| **GlintSDF (Lock-Free + Live ORT)** | 16 | **1,186.8 µs** | 6,336.5 µs | **0** | **0.989** | — | — |
| GoSDF (Goroutines + GC) | 16 | 1,788.2 µs | 4,288.8 µs | 7 | 0.114 | — | — |
| PythonSDF (`Queue` + NumPy + ORT) | 16 | 26,024.8 µs | 37,032.1 µs | PyGC/GIL | 0.118 | — | — |

- **Sub-Meter 2D Localization (`0.97 m` RMSE) & `1.000` F1** across 4 ray-traced Munich gNB cells (**12.5×** lower RMSE than single-cell `12.12 m`).
- **21.9×–23.3× lower median latency** than Python at 16 concurrent cells (`1.12–1.19 ms` vs. `26.02 ms`).
- **0.00 MiB RSS drift** across 15s of continuous 4-cell streaming (`GlintSDF CFAR` flat at `29.17 MiB` vs. Go `+10.56 MiB` and Python `75.42 MiB`).
- **Flat `0.9 µs` median communication latency** (`0` dropped comm frames) from `1×` up to `25×` sensing burst spikes (`37,468` stale sensing echoes cleanly evicted via drop-oldest).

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

| Crate / Directory | Responsibility | Key Exports / Entrypoints |
| :--- | :--- | :--- |
| [`crates/glint-proto`](crates/glint-proto) | Zero-copy `#[repr(C)]` ABI, `quanta` monotonic clock & gRPC schema | `RadioFrame`, `CirEcho`, `DelayDopplerMap`, `SpatialAlert`, `StageTimestamps`, [`glint_sdf.proto`](crates/glint-proto/proto/glint_sdf.proto) |
| [`crates/cleave-sdf`](crates/cleave-sdf) | Lock-free ingress splitter & zero-alloc 2D Range-Doppler DSP | `IngressSplitter`, `RangeDopplerProcessor`, `CleavePipeline`, [`zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs) |
| [`crates/weft-sdf`](crates/weft-sdf) | AI inference (`ort` / CA-CFAR), 2D Gauss-Newton fusion & tracking | `SensingInferenceEngine`, `OrtInferenceEngine`, `CfarHeuristicEngine`, `MultiCellCorrelator`, `SpatialTrackTable`, `WeftEngine` |
| [`crates/glint-exposure`](crates/glint-exposure) | 3GPP-style async WebSocket/REST alert broker | `BroadcastAlertSink`, `build_router`, `glint-sdf-server` binary |
| [`crates/glint-bench`](crates/glint-bench) | Multi-cell load generator, RMSE/F1 eval, spike sweep & RSS stress test | `glint-bench` binary (`--cells`, `--onnx-model`, `--comm-spike-sweep`, `--stress-secs`) |
| [`baselines/`](baselines) | Cross-language SDF reference baselines | Go 1.24 GC baseline ([`go_sdf_baseline`](baselines/go_sdf_baseline/main.go)) & Python ORT baseline ([`python_sdf_baseline.py`](baselines/python_sdf_baseline.py)) |
| [`sionna_rt_gen/`](sionna_rt_gen) | 3D Sionna RT dataset generator & `DopplerNet` ONNX pipeline | [`generate_isac_scene.py`](sionna_rt_gen/generate_isac_scene.py), [`train_export_onnx.py`](sionna_rt_gen/train_export_onnx.py), [Colab+ GPU Notebook](https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg) |
| [`scripts/`](scripts) & [`assets/`](assets) | Figure plotting & vector architecture graphics | [`plot_paper_figures.py`](scripts/plot_paper_figures.py), [`glintsdf_banner.png`](assets/glintsdf_banner.png), [`glintsdf_architecture.svg`](assets/glintsdf_architecture.svg) |

---

## Quickstart & Reproducibility

### 1. Lint, Test & Build (Zero Warnings)
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
```

### 2. Generate 3D Sionna RT (or Synthetic) Traces & Train `DopplerNet` ONNX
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

## NVIDIA 6G Developer Program Frameworks
- **3D Electromagnetic Ray Tracing**: [`NVlabs/sionna`](https://github.com/NVlabs/sionna) — Sionna RT (`PathSolver` / Mitsuba 3 Munich urban street canyon)
- **GPU-Accelerated AI-RAN**: [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) · [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework)

---

## License & Citation

Licensed under the [Apache License 2.0](LICENSE). See [CHANGELOG.md](CHANGELOG.md) for release history, [`TESSERON` Legacy Dossier](https://github.com/DuhItzAniket/TESSERON/blob/main/docs/legacy_dossiers/GlintSDF/README.md) for full ABI handoff notes, and [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{kumar2026glintsdf,
  title   = {GlintSDF: Lock-Free Rust Sensing Data Function for Real-Time 6G Integrated Sensing and Communications},
  author  = {Aniket Kumar},
  version = {0.2.2},
  year    = {2026},
  url     = {https://github.com/DuhItzAniket/GlintSDF}
}
```
