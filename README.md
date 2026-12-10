# GlintSDF

**Lock-Free Rust Sensing Data Function (SDF) Microservice for 6G Integrated Sensing and Communications (ISAC)**

Targeting **IEEE Transactions on Wireless Communications (TWC)** / **ACM CoNEXT** / **IEEE DySPAN**, GlintSDF ingests high-rate 6G OFDM mixed communication + RF sensing echo streams across multiple gNB cells, computes zero-allocation 2D Range-Doppler heatmaps, fuses multi-cell spatial AI detections (`ort` ONNX Runtime / TensorRT EP), and emits real-time `SpatialAlert`s with nanosecond provenance timestamps—without GC pauses, mutex stalls, or communication-plane degradation.

## Workspace Layout

```text
GlintSDF/
├── Cargo.toml                                  # Root Rust workspace manifest
├── crates/
│   ├── glint-proto/                            # #[repr(C)] zero-copy frames + quanta nanosecond provenance clock
│   ├── cleave-sdf/                             # Lock-free ingress splitter (rtrb + drop-oldest) & zero-alloc 2D FFT DSP
│   ├── weft-sdf/                               # ort (ONNX Runtime) / CFAR inference, multi-cell fusion, tracking & UDP/channel alerts
│   └── glint-bench/                            # Multi-cell load generator, trace replayer, F1 eval & locked-mutex baseline
└── sionna_rt_gen/
    ├── requirements.txt                        # NVIDIA Sionna RT / Mitsuba 3 / PyTorch / ONNX dependencies (Colab+ GPU)
    └── generate_isac_scene.py                  # Dual-mode 3D Munich Sionna RT + synthetic Doppler-target CIR trace generator
```

## Strict Systems Invariants
1. **Communication-Plane Isolation**: `CleaveSDF` routes live communication traffic (`FrameKind::Communication`) onto a dedicated wait-free `rtrb` SPSC ring buffer and applies a **drop-oldest** backpressure policy on bounded sensing queues so sensing bursts never stall live user traffic.
2. **Zero-Allocation Baseband DSP Loop**: `RangeDopplerProcessor` pre-allocates all `rustfft` plans, scratch buffers, Hann windows, clutter EMA state, and CPI matrices once per worker thread (enforced by `crates/cleave-sdf/tests/zero_alloc_dsp.rs`).
3. **End-to-End Provenance Timestamps**: Every `SpatialAlert` carries `(t_rf_ingress_ns, t_cleave_done_ns, t_weft_infer_done_ns, t_alert_emit_ns)` via `quanta` for exact stage-by-stage stacked-bar latency plots.

## Quickstart

### 1. Build & Run All Tests (including Zero-Allocation & Spike-Isolation Proofs)
```bash
cargo test --workspace
cargo build --workspace --release
```

### 2. Generate a Multi-Cell 6G ISAC Binary Trace
```bash
python3 sionna_rt_gen/generate_isac_scene.py --mode synthetic --cells 4 --cpis 120 --out sionna_rt_gen/traces/munich_isac_4cell.bin
```
*(On Colab+ GPU with NVIDIA Sionna RT installed, pass `--mode sionna` to ray-trace the 3D Munich urban street canyon via Mitsuba 3.)*

### 3. Run the End-to-End Multi-Cell Benchmark (GlintSDF vs. Locked Mutex Baseline)
```bash
./target/release/glint-bench \
  --cells 1,2,4 \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --json-out bench_results.json
```

## NVIDIA 6G Developer Program Integration
- **3D Ray Tracing**: [`NVlabs/sionna`](https://github.com/NVlabs/sionna) (Sionna RT / Mitsuba 3 Munich scene)
- **AI-RAN Context**: [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework) & [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
- **GPU Acceleration**: Colab+ notebook (`01_sionna_rt_isac_and_onnx_train.ipynb`) stored in Google Drive under `GlintSDF/notebooks/` for GPU ray tracing, PyTorch Range-Doppler CNN training, and ONNX export.
