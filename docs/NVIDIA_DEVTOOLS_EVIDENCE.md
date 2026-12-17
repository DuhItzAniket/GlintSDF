# NVIDIA 6G Developer Program & DevTools Verification Evidence

This directory (`docs/evidence/`) archives **authentic, timestamped NVIDIA GPU verification artifacts** captured on **2026-12-17 UTC** using an **NVIDIA A100-SXM4-80GB** (`Driver 580.82.07`, `CUDA 13.0 / V13.0.88`, `NVIDIA Nsight Systems 2025.3.1.0`) via [`sionna_rt_gen/02_sionna_rt_3d_moving_mesh_and_nsight.ipynb`](../sionna_rt_gen/02_sionna_rt_3d_moving_mesh_and_nsight.ipynb).

---

## 1. Verified Hardware & NVIDIA SDK Environment (`gpu_env_proof.txt`)

- **GPU**: `NVIDIA A100-SXM4-80GB` (`81,920 MiB` HBM2e, `Driver 580.82.07`)
- **CUDA Compiler**: `nvcc release 13.0, V13.0.88`
- **Profiler**: `NVIDIA Nsight Systems version 2025.3.1.0`
- **3D Ray Tracer**: NVIDIA Sionna RT (`PathSolver` + Mitsuba 3 GPU ray tracing on `sionna.rt.scene.munich` and `sionna.rt.scene.etoile`)
- **Full Raw Proof**: [`docs/evidence/gpu_env_proof.txt`](gpu_env_proof.txt)

---

## 2. Authentic 3D NVIDIA Sionna RT (Mitsuba 3) Ray-Traced Urban Scenes

<p align="center">
  <img src="evidence/munich_3d_raytraced.png" width="49%" alt="NVIDIA Sionna RT 3D Munich Urban Canyon"/>
  <img src="evidence/etoile_3d_raytraced.png" width="49%" alt="NVIDIA Sionna RT 3D Place de l'Etoile Multipath Rays"/>
</p>

- **Left**: [`munich_3d_raytraced.png`](evidence/munich_3d_raytraced.png) — 3D Munich urban canyon rendered via Mitsuba 3 / Sionna RT (`28 GHz / 400 MHz`, 4 gNB transceiver arrays).
- **Right**: [`etoile_3d_raytraced.png`](evidence/etoile_3d_raytraced.png) — 3D Place de l'Étoile multipath propagation rays used as an unseen zero-shot cross-scene evaluation geometry.
- **Archived Binary Datasets (Google Drive `MyDrive/GlintSDF/datasets/`)**: `munich_sionna_v2_4cell.bin` (`15.0 MB`) and `etoile_sionna_v2_4cell.bin` (`10.0 MB`).

---

## 3. NVIDIA Nsight Systems (`nsys`) A100 Kernel Profile Analysis

Captured over 500 continuous inferences of the `60.0 KiB` `16×16` 2D Micro-Doppler CNN (`micro_doppler_cnn_16x16.onnx`) via `nsys profile --stats=true`:
- **Full Binary Timeline (Google Drive `MyDrive/GlintSDF/nvidia_devtools_proof/`)**: `glintsdf_nsys.nsys-rep` (`748 KB`) & `glintsdf_nsys.sqlite` (`1.9 MB`)
- **Full CLI Kernel & Memory Statistics**: [`docs/evidence/nsys_stats_summary.txt`](evidence/nsys_stats_summary.txt)
- **Provider Latency Benchmark**: [`docs/evidence/tensorrt_fp16_benchmark.json`](evidence/tensorrt_fp16_benchmark.json)

| Nsight Systems (`cuda_gpu_kern_sum` / `cuda_gpu_mem_time_sum`) | Calls (500 inf.) | Avg / Call | Per-Inference Cost |
| :--- | ---: | ---: | ---: |
| `implicit_convolve_sgemm` (2× `Conv2d`) | 1,000 | 7.56 µs | **15.11 µs** |
| `op_generic_tensor_kernel` (2× Bias Add) | 1,000 | 3.55 µs | **7.09 µs** |
| `cudnn::pooling_fw_4d_kernel` (2× `MaxPool2d`) | 1,000 | 3.47 µs | **6.94 µs** |
| `onnxruntime::cuda::OP_Relu` (3× `ReLU`) | 1,500 | 2.12 µs | **6.37 µs** |
| `cublasGemv` (`dot_kernel` + `reduce_1Block` + `gemvx`) | 1,500 | 2.96 µs | **8.87 µs** |
| **Total Pure A100 GPU Compute** | **6,000** | — | **44.38 µs** |
| **Total CUDA Memcpy (`H2D` + `D2D` + `D2H`)** | **2,008** | — | **6.69 µs** |
| **Observed Eager `CUDAExecutionProvider` P50 (Host+GPU)** | 2,000 | — | **157.10 µs** |
| **Observed L1-Resident `CPUExecutionProvider` P50** | 2,000 | — | **122.43 µs** |

> **Key Architectural Insight**: Nsight Systems reveals that for an ultra-compact `60 KiB` micro-Doppler CNN at batch size 1, pure A100 GPU compute takes only **`44.4 µs`** (`+6.7 µs` DMA), while eager host dispatch across 12 individual `cudaLaunchKernel` calls adds **`~106 µs`** (`157.1 µs` total vs. `122.4 µs` CPU EP). This empirically validates GlintSDF's hybrid design: executing zero-alloc baseband DSP + small-batch inference directly on L1-resident Rust CPU workers while reserving A100 CUDA Graphs / TensorRT kernel fusion (collapsing 12 launches → 1 graph launch toward the `44 µs` compute floor) for high-cell-count batched workloads and 3D Sionna RT ray tracing.

---

## 4. End-to-End 3D Sionna RT Cross-Scene Generalization (`sionna_cross_scene_metrics.json`)

Trained exclusively on 3D Sionna RT **Munich** (`2,004` train / `501` held-out val patches) and evaluated **zero-shot** on unseen 3D Sionna RT **Étoile** (`1,773` patches) under overlapping bulk velocities, $1/R^4$ path loss, and `8%` NLoS cell occlusion:

| Evaluation Setting | Single-Cell Patch Acc | 4-Cell Fused + EKF Cls Acc | 2D Pos RMSE | OSPA ($c=4$ m) |
| :--- | ---: | ---: | ---: | ---: |
| **3D Sionna RT Munich (In-Scene Held-Out)** | 82.63% | **89.5%** *(vs. 57.8% heuristic)* | **0.94 m** | **2.23 m** |
| **3D Sionna RT Étoile (Zero-Shot Unseen Scene)** | 71.40% | **85.5%** *(+14.1% multi-cell EKF gain)* | **1.07 m** | **2.08 m** |

---

## 5. Optional Manual Screenshots for Thesis / Lab Appendix

All automated GPU proof files above are already archived. For institutional/program contrast in a thesis appendix or slide deck, you may optionally add your own signed-in screenshots to `MyDrive/GlintSDF/nvidia_devtools_proof/manual_screenshots/`:
1. **NVIDIA 6G Developer Program Enrollment Portal** (redact personal email/API keys).
2. **Colab+ A100 Execution Snapshot** showing `nvidia-smi` + inline 3D renders.
3. **Desktop NVIDIA Nsight Systems GUI** opened on `glintsdf_nsys.nsys-rep` showing the A100 CUDA kernel timeline.
