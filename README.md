<p align="center">
  <img src="assets/glintsdf_banner.png" alt="GlintSDF — Lock-Free Rust Sensing Data Function for 6G ISAC" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/GlintSDF/actions/workflows/ci.yml/badge.svg" alt="GlintSDF CI & Security"/></a>
  <a href="https://github.com/DuhItzAniket/GlintSDF/releases"><img src="https://img.shields.io/github/v/release/DuhItzAniket/GlintSDF?color=76B900&labelColor=0A0D0E" alt="Latest Release"/></a>
  <img src="https://img.shields.io/badge/Rust-forbid(unsafe__code)-000000?logo=rust&logoColor=white" alt="Zero Unsafe Rust"/>
  <img src="https://img.shields.io/badge/NVIDIA_6G-Sionna_RT_%C2%B7_TensorRT_%C2%B7_Nsight-76B900?logo=nvidia&logoColor=white" alt="NVIDIA 6G Program"/>
  <img src="https://img.shields.io/badge/DSP_Hot--Path-0_Heap_Allocs-00D4FF?labelColor=0A0D0E" alt="Zero Heap Allocations"/>
  <img src="https://img.shields.io/badge/Audit-0_CVEs_(214_Crates)-10B981?labelColor=0A0D0E" alt="Zero Vulnerabilities"/>
  <a href="https://colab.research.google.com/drive/1PUU0fAs5OOzZkRWxYw-PKW6_xEvBRS5U"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open GPU Proof Notebook in Colab"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-FFFFFF?labelColor=0A0D0E" alt="Apache 2.0 License"/></a>
</p>

---

## Overview

In **6G Integrated Sensing and Communications (ISAC)**, a single millimeter-wave or sub-THz OFDM waveform simultaneously carries user-plane communication payloads and operates as a multi-static radar to detect, classify, and track drones, vehicles, and pedestrians. To expose this spatial perception to external safety-critical applications, 3GPP TR 22.837 introduces the **Sensing Data Function (SDF)**.

**GlintSDF (`v1.0.0`)** is a memory-safe (`#![forbid(unsafe_code)]`), lock-free Rust SDF microservice engineered for the **NVIDIA 6G Developer Program**. It eliminates garbage-collector pauses, mutex stalls, and communication-plane head-of-line blocking under high-rate multi-cell RF sensing spikes—combining wait-free communication isolation (`rtrb`), zero-allocation 3GPP NR OFDM reciprocal pilot & 2D Range-Doppler FFT processing (`rustfft`), $O(1)$ Summed-Area-Table 2D CA-CFAR with parabolic sub-bin peak interpolation, batched `16×16` micro-Doppler 2D ConvNet inference via live ONNX Runtime (`ort`), 4-cell circle-intersection Gauss-Newton trilateration, a 4D Constant-Velocity Extended Kalman Filter (`MultiTargetEkf`) with exact Hungarian assignment, and live `tonic` gRPC + `axum` WebSocket/Prometheus + binary UDP ingress interfaces.

> **Unified 6G Stack Lineage ([`TESSERON v1.0.0`](https://github.com/DuhItzAniket/TESSERON)):** **GlintSDF** is the ISAC sensing pillar of the four-repo NVIDIA 6G Rust research suite—alongside [`BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY), [`Ferricage`](https://github.com/DuhItzAniket/Ferricage), and [`PithRoute`](https://github.com/DuhItzAniket/PithRoute)—whose architecture evolved directly into **`Kovara` (`kovara-sdf`)**, Engine #3 of the unified sub-250 µs **[`TESSERON`](https://github.com/DuhItzAniket/TESSERON)** 6G AI-RAN stack.

### Strict Systems & Security Invariants (`v1.0.0`)
- **Zero-`unsafe` & Zero-CVE Supply Chain**: Every production crate enforces `#![forbid(unsafe_code)]`, using `bytemuck::Pod` for wire framing, `CirEcho::is_finite_valid()` to drop `NaN`/`Inf` RF packets, bounded subscriber caps (`MAX_WS_SUBSCRIBERS = 128`, `MAX_GRPC_SUBSCRIBERS = 128`), and continuous `RustSec` (`0/214` crates flagged) + `pip-audit` (`0` CVEs) verification. See [`SECURITY.md`](SECURITY.md).
- **Wait-Free Communication Isolation**: [`IngressSplitter`](crates/cleave-sdf/src/ingress.rs) routes live 6G communication frames over a dedicated wait-free `rtrb` SPSC ring buffer while enforcing **drop-oldest** backpressure on bounded sensing queues—holding live communication latency flat at **0.35 µs P50** (`0` comm drops) under **25× sensing bursts** (vs. **185.0 µs P50 / 15.5 ms P99** in a shared `Mutex` FIFO).
- **Provably Zero-Allocation Baseband DSP**: [`RangeDopplerProcessor`](crates/cleave-sdf/src/dsp.rs) supports both delay-domain CIR echoes (**45.2 µs/CPI**) and 3GPP NR OFDM reciprocal frequency-domain pilot estimation (`H = Y·conj(X)/(|X|²+ε)`, **53.1 µs/CPI**) plus 4-element ULA Bartlett AoA beamforming—verified at **0 heap allocations** across 50 CPIs by [`tests/zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs).
- **Multi-Target Radar DSP + EKF Tracking (`6.92 µs` 4-cell fusion)**: [`CaCfar2DEngine`](crates/weft-sdf/src/inference.rs) computes exact Neyman-Pearson 2D sliding-window CA-CFAR via a periodic Summed-Area Table (**76.5 µs/map**) with micro-Doppler sideband suppression and parabolic sub-bin interpolation, feeding a 4-epoch [`MultiCellCorrelator`](crates/weft-sdf/src/fusion.rs) and Joseph-stabilized [`MultiTargetEkf`](crates/weft-sdf/src/fusion.rs) with Kuhn-Munkres Hungarian association, Mahalanobis $\chi^2$ gating, $M$-of-$N$ confirmation, and NLoS coasting.
- **Four-Stage Nanosecond Provenance**: Every 88-byte [`SpatialAlert`](crates/glint-proto/src/frames.rs) carries `(t_rf_ingress_ns, t_cleave_done_ns, t_weft_infer_done_ns, t_alert_emit_ns)` via a monotonic `quanta` clock alongside `aoa_deg`, `pos_std_m`, and `track_confirmed`.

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
        GLINT["GlintSDF (v1.0.0, this repo)<br/>-> TESSERON Engine 3: Kovara<br/>OFDM/CIR 2D FFT · 2D CA-CFAR · 16x16 CNN · Multi-Target EKF"]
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

    BORROW -->|"CIR / OFDM Pilots + Comm"| GLINT
    GLINT -->|"SpatialAlert / EKF Covariance"| FERRI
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
| **[`GlintSDF`](https://github.com/DuhItzAniket/GlintSDF)** *(this repo)* | `v1.0.0` | **`Kovara`** (`kovara-sdf`) | Zero-`unsafe` lock-free 6G ISAC Sensing Data Function: OFDM/CIR 2D FFT, $O(1)$ SAT 2D CA-CFAR, `60.0 KiB` batched `16×16` Micro-Doppler 2D CNN, 4-cell trilateration & 4D EKF+Hungarian tracker, live `tonic` gRPC + WS/Prometheus + UDP ingress. *(In TESSERON's 6-way ablation, removing `Kovara` raises 28 GHz NLoS BLER from `1.31% → 76.58%`.)* |
| **[`BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY)** | `v2.0.0` | **`Kymara`** (`kymara-phy`) | Memory-safe, zero-copy Rust runtime for NVIDIA Sionna 5G/6G neural receivers via TensorRT 10/11 FP16 DMA with compile-time affine typestate CUDA stream safety (`128 µs` $\mu=2$ real-time). |
| **[`Ferricage`](https://github.com/DuhItzAniket/Ferricage)** | `v1.2.0` | **`Apsidal`** (`apsidal-sdk` / `apsidal-du`) | Deterministic, zero-alloc Rust + WebAssembly (`wasmtime` AOT SIMD128) sandbox for sub-millisecond AI dApps inside 6G O-RAN Distributed Units (`< 200 ns` fault containment swap). |
| **[`PithRoute`](https://github.com/DuhItzAniket/PithRoute)** | `v1.0.1` | **`Oktara`** (`oktara-upf`) | Memory-safe, zero-copy Rust 6G Semantic User Plane Function (`GistUPF` + `PareUPF`, QUIC RFC 9221 datagrams) with NVIDIA Sionna 5G NR LDPC and split-DNN tensor pruning. |

---

## Verified `v1.0.0` Benchmarks (Multi-Target, Overlapping Speeds, $1/R^4$ Path Loss & NLoS)

Evaluated head-to-head on **`TRACE_VERSION = 2` multi-target 28 GHz / 400 MHz urban traces** (`2–3` simultaneous moving targets per CPI with **overlapping bulk velocities**, $1/R^4$ Radar Range Equation scaling, fractional-delay sinc leakage, UAV rotor harmonics, vehicle extended range chassis, pedestrian sinusoidal gait sidebands, and `8%` partial NLoS cell shadowing) on a 2-vCPU Linux `x86_64` host:

### 1. Multi-Cell Latency, Tracking & Classification (4 Concurrent gNBs)

| System (4 gNBs, Multi-Target v2 Trace) | E2E P50 | E2E P99 | GC Cycles | Fused Cls Acc | 2D Pos RMSE | OSPA ($c=4$ m) | RSS Drift (12s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GlintSDF (Lock-Free + 2D CA-CFAR + EKF)** | **769.5 µs** | **2,773.0 µs** | **0** | 57.8% | **0.91 m** | **2.23 m** | **+0.00 MiB** (51.77 flat) |
| **GlintSDF (Lock-Free + Batched `16×16` ORT CNN)** | **1,798.1 µs** | **6,918.1 µs** | **0** | **89.2%** *(+31.4%)* | **0.92 m** | **2.24 m** | +1.57 MiB (ORT arena) |
| **GlintSDF + ORT (`Zero-Shot Unseen Étoile Scene`)** | **1,362.9 µs** | **4,771.8 µs** | **0** | **85.2%** | **1.06 m** | **2.01 m** | — |
| `MutexBaseline` (Locked + Same 2D CA-CFAR + EKF) | 1,361.9 µs | 4,870.1 µs | 0 | 59.2% | 0.95 m | 2.30 m | — |
| `GoSDF` (Goroutines + 2D CA-CFAR + GC) | 7,543.3 µs | 11,450.9 µs | 4 | — | — | — | +5.5 MiB (GC sawtooth) |
| `PythonSDF` (`Queue` + NumPy + `16×16` ORT) | 2,643.8 µs | 10,399.4 µs | PyGC/GIL | — | — | — | +2.0 MiB |

- **Micro-Doppler AI Advantage Under Overlapping Speeds**: Classical heuristics plateau at `57.8%` when slow vehicles, pedestrians, and loitering UAVs share `2–4 m/s` radial velocities. Our **`60.0 KiB` 2D Micro-Doppler ConvNet** (`16×16` peak-normalized patches) + 4-cell voting + EKF temporal smoothing reaches **`89.2%`** in-scene (Munich), **`94.6%`** at `+25 dB` SNR, and **`85.2%`** **zero-shot on an unseen urban layout (`Étoile`)** (+14.1% above single-cell `71.1%` patch accuracy).
- **8-Cell Tail-Latency Resilience**: Under 8-cell contention, `GlintSDF (2D CA-CFAR)` holds **`8.90 ms` P99** while `MutexBaseline` degrades to **`79.50 ms` P99** (**8.9× higher tail latency**).
- **Communication-Plane Isolation (`25×` Sensing Flood)**: `GlintSDF` maintains **`0.35 µs` P50 / `50.6 µs` P99** live comm latency (`0` drops, `37,468` stale sensing echoes evicted) vs. **`185.0 µs` P50 / `15,491.1 µs` P99** for a shared `Mutex` FIFO (**528× lower P50, 306× lower P99**).

### 2. Criterion Hot-Path Microbenchmarks (Single-Thread Release `x86_64`)

| Microbenchmark Kernel | Median Time | Heap Allocations |
| :--- | ---: | ---: |
| `cleave_cpi_cir_32x64` (EMA clutter + Hann + 32×64 Doppler FFT) | **45.2 µs** | **0** (proven) |
| `cleave_cpi_ofdm_reciprocal_32x64` (NR pilot `Y/X` + Range IFFT + Doppler FFT) | **53.1 µs** | **0** (proven) |
| `weft_2d_ca_cfar_sat_32x64` ($O(1)$ SAT 2D CA-CFAR + NMS + sub-bin interp) | **76.5 µs** | **0** |
| `weft_4cell_fusion_and_ekf_2targets` (4-cell circle trilateration + 4D EKF + Hungarian) | **6.92 µs** | **0** |

<p align="center">
  <img src="paper_figures/fig1_latency_scaling.png" width="49%" alt="1-8 Cell Latency Scaling"/>
  <img src="paper_figures/fig2_stage_breakdown.png" width="49%" alt="Stage-by-Stage Provenance Breakdown"/>
</p>
<p align="center">
  <img src="paper_figures/fig3_comm_isolation.png" width="49%" alt="Communication-Plane Isolation"/>
  <img src="paper_figures/fig5_memory_stability.png" width="49%" alt="Sustained RSS Memory and Latency Stability"/>
</p>
<p align="center">
  <img src="paper_figures/fig6_snr_ospa_ablation.png" width="90%" alt="SNR Sensitivity Ablation: OSPA, MOTA, F1, and Micro-Doppler CNN vs Heuristic"/>
</p>
<p align="center">
  <img src="paper_figures/fig4_range_doppler_heatmap.png" width="96%" alt="Multi-Target 2D Range-Doppler and 16x16 Micro-Doppler Patches"/>
</p>

---

## Workspace & Crate Overview

| Crate / Directory | Policy | Responsibility | Key Exports / Entrypoints |
| :--- | :---: | :--- | :--- |
| [`crates/glint-proto`](crates/glint-proto) | `forbid(unsafe)` | Zero-copy `bytemuck::Pod` ABI, `quanta` clock & gRPC schema | `RadioFrame`, `CirEcho`, `DelayDopplerMap`, `SpatialAlert`, `GroundTruthFrame`, [`glint_sdf.proto`](crates/glint-proto/proto/glint_sdf.proto) |
| [`crates/cleave-sdf`](crates/cleave-sdf) | `forbid(unsafe)` | Lock-free ingress splitter, NaN sanitizer, OFDM/CIR 2D FFT & ULA AoA | `IngressSplitter`, `RangeDopplerProcessor`, `estimate_ula_aoa_deg`, [`zero_alloc_dsp.rs`](crates/cleave-sdf/tests/zero_alloc_dsp.rs), [`dsp_bench.rs`](crates/cleave-sdf/benches/dsp_bench.rs) |
| [`crates/weft-sdf`](crates/weft-sdf) | `forbid(unsafe)` | $O(1)$ SAT 2D CA-CFAR, batched `16×16` ORT CNN, 4-epoch fusion & EKF | `CaCfar2DEngine`, `OrtInferenceEngine`, `MultiCellCorrelator`, `MultiTargetEkf`, [`fusion_bench.rs`](crates/weft-sdf/benches/fusion_bench.rs) |
| [`crates/glint-exposure`](crates/glint-exposure) | `forbid(unsafe)` | Live `tonic` gRPC, `axum` WS/REST, Prometheus `/metrics` & UDP RF ingress | `GlintGrpcService`, `BroadcastAlertSink`, `spawn_udp_radio_ingress`, `glint-exposure` server |
| [`crates/glint-bench`](crates/glint-bench) | `forbid(unsafe)` | Multi-cell load generator, Hungarian OSPA/MOTA/F1, spike sweep & RSS stress | `glint-bench` binary (`--cells`, `--trace`, `--onnx-model`, `--comm-spike-sweep`, `--stress-secs`) |
| [`baselines/`](baselines) | — | Cross-language SDF baselines (`TRACE_VERSION = 2` + 2D CA-CFAR / ORT) | Go 1.24 GC baseline ([`go_sdf_baseline`](baselines/go_sdf_baseline/main.go)) & Python ORT baseline ([`python_sdf_baseline.py`](baselines/python_sdf_baseline.py)) |
| [`sionna_rt_gen/`](sionna_rt_gen) | — | Multi-target `v2` Sionna RT / synthetic generator, `16×16` CNN & GPU proof notebook | [`generate_isac_scene.py`](sionna_rt_gen/generate_isac_scene.py), [`train_export_onnx.py`](sionna_rt_gen/train_export_onnx.py), [Colab+ GPU Proof Notebook](https://colab.research.google.com/drive/1PUU0fAs5OOzZkRWxYw-PKW6_xEvBRS5U) |
| [`docs/`](docs) & [`SECURITY.md`](SECURITY.md) | — | NVIDIA DevTools GPU evidence guide & memory-safety / CVE audit posture | [`NVIDIA_DEVTOOLS_EVIDENCE.md`](docs/NVIDIA_DEVTOOLS_EVIDENCE.md), [`SECURITY.md`](SECURITY.md) |

---

## Quickstart & Reproducibility

### 1. Lint, Test, Benchmark & Security Audit
```bash
# Requires protobuf-compiler (protoc) for tonic gRPC codegen
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo bench --workspace -- --quick
cargo build --workspace --release

# Dependency vulnerability audits
cargo audit
pip-audit --desc=off
```

### 2. Generate Dual-Scene Multi-Target Traces & Train `16×16` Micro-Doppler 2D CNN
```bash
# Generate Munich & unseen Étoile v2 traces (--mode sionna on GPU, --mode synthetic on CPU)
python3 sionna_rt_gen/generate_isac_scene.py --mode synthetic --scene munich --cells 4 --cpis 240 --snr-db 22.0 --out sionna_rt_gen/traces/munich_v2_4cell.bin
python3 sionna_rt_gen/generate_isac_scene.py --mode synthetic --scene etoile --cells 4 --cpis 160 --snr-db 22.0 --seed 99 --out sionna_rt_gen/traces/etoile_v2_4cell.bin

# Train 60 KiB 2D Micro-Doppler CNN on Munich & evaluate zero-shot on unseen Étoile
python3 sionna_rt_gen/train_export_onnx.py \
  --trace sionna_rt_gen/traces/munich_v2_4cell.bin \
  --test-trace sionna_rt_gen/traces/etoile_v2_4cell.bin \
  --out sionna_rt_gen/models/micro_doppler_cnn_16x16.onnx
```

### 3. Run Benchmarks, Cross-Scene Eval & SNR Ablation
```bash
ORT_LIB=$(python3 -c "import onnxruntime, pathlib; print(next(pathlib.Path(onnxruntime.__file__).parent.glob('capi/libonnxruntime.so*')))")

# GlintSDF (2D CA-CFAR) + fair MutexBaseline + Comm-Plane Spike Sweep + 12s RSS Stability
./target/release/glint-bench --cells 1,2,4,8 --pace-us 55 \
  --trace sionna_rt_gen/traces/munich_v2_4cell.bin \
  --comm-spike-sweep --stress-secs 12 --stress-cells 4

# GlintSDF with Live Batched 16x16 Micro-Doppler ORT CNN (Munich & Zero-Shot Étoile)
ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench --cells 1,2,4,8 --pace-us 55 --skip-mutex \
  --trace sionna_rt_gen/traces/munich_v2_4cell.bin \
  --onnx-model sionna_rt_gen/models/micro_doppler_cnn_16x16.onnx

# Full -5 dB to +25 dB SNR Sensitivity Ablation
python3 scripts/run_snr_ablation.py
```

### 4. Launch the Live 3GPP Sensing Exposure Microservice (REST + WS + gRPC + Prometheus + UDP)
```bash
./target/release/glint-exposure --bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051 --cells 4
# Optional live binary UDP RadioFrame ingress: --udp-ingress 0.0.0.0:9000
# Endpoints:
#   GET  http://localhost:8080/health
#   GET  http://localhost:8080/v1/telemetry
#   GET  http://localhost:8080/metrics              (Prometheus exposition)
#   WS   ws://localhost:8080/v1/ws/alerts?max_range_m=15&min_confidence=0.7
#   gRPC grpc://localhost:50051  glint.sdf.v1.SensingDataFunction/{SubscribeSpatialAlerts,GetTelemetry}
```

---

## NVIDIA 6G Developer Program Frameworks & Verified A100 GPU Evidence

- **3D Electromagnetic Ray Tracing**: [`NVlabs/sionna`](https://github.com/NVlabs/sionna) — Sionna RT (`PathSolver` / Mitsuba 3 `munich` & `etoile` 3D scenes)
- **GPU-Accelerated AI-RAN**: [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) · [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework)
- **Verified NVIDIA A100-SXM4-80GB Proof ([`docs/NVIDIA_DEVTOOLS_EVIDENCE.md`](docs/NVIDIA_DEVTOOLS_EVIDENCE.md))**:
  - **Hardware & SDKs** ([`gpu_env_proof.txt`](docs/evidence/gpu_env_proof.txt)): `NVIDIA A100-SXM4-80GB` (`Driver 580.82.07`, `CUDA 13.0 / V13.0.88`, `NVIDIA Nsight Systems 2025.3.1.0`).
  - **3D Sionna RT Cross-Scene Validation** ([`sionna_cross_scene_metrics.json`](docs/evidence/sionna_cross_scene_metrics.json)): Trained on 3D ray-traced **Munich** (`82.63%` patch → **`89.5%`** 4-cell EKF fused accuracy, `0.94 m` RMSE) and evaluated **zero-shot on unseen 3D Étoile** (`71.40%` patch → **`85.5%`** 4-cell EKF fused accuracy, `1.07 m` RMSE).
  - **Nsight Systems A100 Kernel Profile** ([`nsys_stats_summary.txt`](docs/evidence/nsys_stats_summary.txt)): **`44.4 µs`** pure A100 GPU compute (`implicit_convolve_sgemm`, `cudnn::pooling_fw_4d_kernel`, `cublasGemv`) + **`6.69 µs`** H2D/D2D/D2H transfers per inference, revealing `~106 µs` eager host `cudaLaunchKernel` overhead (`157.1 µs` eager CUDA EP vs. `122.4 µs` L1-resident CPU EP) and motivating CUDA Graph / TensorRT kernel fusion for large multi-cell batches.
  - **Reproduce on Colab+ GPU**: [`02_sionna_rt_3d_moving_mesh_and_nsight.ipynb`](https://colab.research.google.com/drive/1PUU0fAs5OOzZkRWxYw-PKW6_xEvBRS5U)

<p align="center">
  <img src="docs/evidence/munich_3d_raytraced.png" width="49%" alt="NVIDIA Sionna RT 3D Munich Scene on A100"/>
  <img src="docs/evidence/etoile_3d_raytraced.png" width="49%" alt="NVIDIA Sionna RT 3D Etoile Multipath Rays on A100"/>
</p>

---

## License & Citation

Licensed under the [Apache License 2.0](LICENSE). See [CHANGELOG.md](CHANGELOG.md) for release history, [SECURITY.md](SECURITY.md) for security invariants, [`TESSERON` Legacy Dossier](https://github.com/DuhItzAniket/TESSERON/blob/main/docs/legacy_dossiers/GlintSDF/README.md) for ABI handoff notes, and [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{kumar2026glintsdf,
  title   = {GlintSDF: Lock-Free Rust Sensing Data Function for Real-Time 6G Integrated Sensing and Communications},
  author  = {Aniket Kumar},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/DuhItzAniket/GlintSDF}
}
```
