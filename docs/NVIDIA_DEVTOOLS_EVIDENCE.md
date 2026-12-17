# NVIDIA 6G Developer Program & DevTools Verification Evidence

This document provides an auditable provenance checklist separating **automated GPU proof artifacts** (generated directly on NVIDIA GPU hardware via Colab+ Notebook 02) from **manual account/GUI screenshots** captured by the researcher.

> **Research Integrity Policy**: GlintSDF never fabricates GPU metrics, Nsight traces, or screenshots. Every CPU-reproduced figure in `benchmarks/` is clearly labeled as CPU-only (`x86_64` ORT CPU EP), while all NVIDIA GPU, Sionna RT 3D ray-tracing, TensorRT FP16, and Nsight Systems artifacts are produced on real NVIDIA GPU hardware and archived under Google Drive `MyDrive/GlintSDF/nvidia_devtools_proof/`.

---

## 1. Automated NVIDIA GPU Proof Artifacts (Notebook 02)

Run **`sionna_rt_gen/02_sionna_rt_3d_moving_mesh_and_nsight.ipynb`** on an NVIDIA GPU runtime (Colab+ T4 / L4 / A100) to automatically generate and archive the following timestamped proof files into `MyDrive/GlintSDF/nvidia_devtools_proof/`:

| Artifact File | NVIDIA Tool / SDK Verified | What It Proves |
| :--- | :--- | :--- |
| `gpu_env_proof.txt` | `nvidia-smi`, `nvcc`, CUDA, TensorRT, Sionna RT | Authentic NVIDIA GPU SKU, driver version, CUDA toolkit, and installed NVIDIA 6G SDK versions |
| `munich_3d_raytraced.png` | NVIDIA Sionna RT + Mitsuba 3 GPU Ray Tracer | Real 3D Munich urban street-canyon geometry with 4 gNB arrays and ray-traced multipath propagation |
| `etoile_3d_raytraced.png` | NVIDIA Sionna RT + Mitsuba 3 GPU Ray Tracer | Second distinct 3D urban scene (Place de l'Étoile) used for zero-shot cross-scene ML evaluation |
| `munich_sionna_v2_4cell.bin` | Sionna RT `PathSolver` + `TRACE_VERSION = 2` | Multi-target ray-traced CIR dataset with `1/R^4` path loss, fractional-delay leakage, and micro-Doppler |
| `etoile_sionna_v2_4cell.bin` | Sionna RT `PathSolver` + `TRACE_VERSION = 2` | Unseen cross-scene evaluation dataset |
| `micro_doppler_cnn_16x16.onnx` | ONNX Runtime / NVIDIA TensorRT FP16 | Exported `16×16` 2D Micro-Doppler ConvNet weights + cross-scene accuracy JSON |
| `tensorrt_fp16_benchmark.json` | NVIDIA TensorRT (`trtexec` / ORT TensorRT EP) | Head-to-head P50/P99 latency comparison: CPU EP vs CUDA EP vs TensorRT FP16 |
| `glintsdf_nsys.nsys-rep` | NVIDIA Nsight Systems (`nsys profile`) | Full timeline capture of Sionna RT + TensorRT inference kernels |
| `nsys_stats_summary.txt` | NVIDIA Nsight Systems (`nsys stats`) | Verified CUDA kernel summary, GPU utilization, and memory transfer breakdown |

---

## 2. Recommended Manual Account & GUI Screenshots (Research Contrast)

To establish complete institutional and NVIDIA 6G Developer Program contrast in a thesis appendix or lab review slide deck, capture these **3 manual screenshots** from your own signed-in sessions and place them in `docs/evidence/` (or `MyDrive/GlintSDF/nvidia_devtools_proof/manual_screenshots/`):

1. **`01_nvidia_6g_dev_program_enrollment.png`**:
   - Signed-in screenshot of your **NVIDIA 6G Developer Program** dashboard / NGC account confirmation email or portal page (redact personal email/API keys before committing to a public repo).
2. **`02_colab_gpu_sionna_execution.png`**:
   - Screenshot of Colab+ executing `02_sionna_rt_3d_moving_mesh_and_nsight.ipynb` showing the live GPU RAM/utilization widget, `nvidia-smi` output, and the rendered 3D Munich & Étoile ray-traced scene previews.
3. **`03_nsight_systems_timeline_gui.png`**:
   - Open the exported `glintsdf_nsys.nsys-rep` file in the desktop **NVIDIA Nsight Systems GUI** (free download from `developer.nvidia.com/nsight-systems`) and screenshot the CUDA/TensorRT timeline view contrasting GPU kernel execution against CPU thread activity.

---

## 3. Reproducing CPU Verification Locally

```bash
# 1. Zero-unsafe static lint & full test suite (18 tests including 0-alloc DSP proof)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 2. Security advisory audit (Rust + Python)
cargo audit
pip-audit

# 3. Criterion microbenchmarks (CleaveSDF DSP + WeftSDF 2D SAT CA-CFAR & EKF)
cargo bench --workspace --no-run
```
