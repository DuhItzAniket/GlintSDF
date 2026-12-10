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

### 3. Train & Export the Range-Doppler ONNX Model (CPU or Colab+ GPU)
```bash
python3 sionna_rt_gen/train_export_onnx.py \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --out sionna_rt_gen/models/range_doppler_cnn.onnx
```

### 4. Run End-to-End Benchmarks (GlintSDF CFAR & ONNX Runtime vs. Rust Mutex & Python SDF)
```bash
# GlintSDF (CFAR) + Rust MutexBaseline + Communication-Plane Isolation Sweep
./target/release/glint-bench \
  --cells 1,2,4 \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --comm-spike-sweep \
  --json-out bench_cfar.json \
  --comm-json-out comm_isolation.json

# GlintSDF with live ONNX Runtime (`ort`) inference
ORT_DYLIB_PATH=$(python3 -c "import onnxruntime, pathlib; print(next(pathlib.Path(onnxruntime.__file__).parent.glob('capi/libonnxruntime.so*')))") \
./target/release/glint-bench \
  --cells 1,2,4 \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx \
  --json-out bench_ort.json

# Python SDF baseline (queue.Queue + NumPy FFT + ONNX Runtime)
python3 baselines/python_sdf_baseline.py \
  --cells 1,2,4 \
  --trace sionna_rt_gen/traces/munich_isac_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx \
  --json-out python_baseline.json

# Generate IEEE TWC / ACM CoNEXT paper figures (PNG + PDF)
python3 scripts/plot_paper_figures.py \
  --rust-cfar bench_cfar.json \
  --rust-ort bench_ort.json \
  --python-base python_baseline.json \
  --comm-sweep comm_isolation.json \
  --out-dir paper_figures
```

## NVIDIA 6G Developer Program Integration
- **3D Ray Tracing**: [`NVlabs/sionna`](https://github.com/NVlabs/sionna) (Sionna RT / Mitsuba 3 Munich scene)
- **AI-RAN Context**: [`NVIDIA/aerial-framework`](https://github.com/NVIDIA/aerial-framework) & [`NVIDIA/aerial-cuda-accelerated-ran`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
- **GPU Acceleration**: Colab+ notebook (`01_sionna_rt_isac_and_onnx_train.ipynb`) stored in Google Drive under `GlintSDF/notebooks/` for GPU ray tracing, PyTorch Range-Doppler CNN training, and ONNX export.
