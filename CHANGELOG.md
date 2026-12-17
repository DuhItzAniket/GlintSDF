# Changelog

All notable changes to **GlintSDF** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] — 2026-12-17
### Added
- **Zero-`unsafe` Memory-Safety & Security Hardening**:
  - Enforced `#![forbid(unsafe_code)]` across all 5 production crates (`glint-proto`, `cleave-sdf`, `weft-sdf`, `glint-exposure`, `glint-bench`) plus workspace-wide `clippy::undocumented_unsafe_blocks = "deny"`.
  - Replaced all raw pointer casts with `bytemuck::Pod` / `Zeroable` wire serialization (`RadioFrame`, `SpatialAlert`, `GroundTruthFrame`).
  - Added strict RF packet sanitization (`CirEcho::is_finite_valid()`) rejecting `NaN`/`Inf`/invalid packets at both `IngressSplitter` and UDP ingress.
  - Added bounded subscriber DoS protection (`MAX_WS_SUBSCRIBERS = 128`, `MAX_GRPC_SUBSCRIBERS = 128`), `SECURITY.md`, and CI `rustsec/audit-check@v2` + `pip-audit` gates (0 known Python CVEs).
- **Industry-Grade 6G ISAC Radar DSP (`cleave-sdf`)**:
  - Added 3GPP NR OFDM reciprocal frequency-domain pilot channel estimation (`H[k,n] = Y[k,n]·conj(X[k,n]) / (|X[k,n]|² + ε)`) + fast-time Range IFFT + EMA clutter suppression + slow-time Doppler FFT — verified at **0 heap allocations** across both CIR and OFDM modes (`tests/zero_alloc_dsp.rs`).
  - Added zero-allocation 4-element ULA Bartlett Angle-of-Arrival (AoA) beamformer (`estimate_ula_aoa_deg`).
  - Added `criterion` microbenchmarks (`crates/cleave-sdf/benches/dsp_bench.rs` and `crates/weft-sdf/benches/fusion_bench.rs`).
- **Multi-Target 2D CA-CFAR, Batched `16×16` Micro-Doppler 2D CNN & Constant-Velocity EKF (`weft-sdf`)**:
  - Replaced single-argmax heuristic with true **$O(1)$ Summed-Area-Table 2D Sliding-Window CA-CFAR** (exact Neyman-Pearson threshold $\alpha = N_{\text{train}}(P_{\text{fa}}^{-1/N_{\text{train}}} - 1)$), 2D NMS with micro-Doppler sideband suppression, and 2D parabolic sub-bin peak interpolation (`< 0.15 m` range RMSE).
  - Upgraded `OrtInferenceEngine` to extract peak-normalized **`16×16` local micro-Doppler patches** and run **batched dynamic-shape ONNX 2D ConvNet inference** (`[N, 1, 16, 16] -> [N, 4]`, `60.0 KiB`) across up to 4 simultaneous targets per CPI.
  - Upgraded `MultiCellCorrelator` with a zero-alloc 4-epoch ring buffer and pairwise circle-intersection multi-target association + damped 2D Gauss-Newton trilateration + WLS 2D velocity reconstruction.
  - Replaced the alpha-beta table with a full 4D **Constant-Velocity Extended Kalman Filter (`MultiTargetEkf`)** featuring Joseph-stabilized covariance updates, exact Kuhn-Munkres (Hungarian) global assignment with 4D Mahalanobis $\chi^2$ gating, $M$-of-$N$ track confirmation, NLoS occlusion coasting, and `pos_std_m` uncertainty reporting.
- **Production Sensing Exposure Interfaces (`glint-exposure`)**:
  - Compiled `proto/glint_sdf.proto` via `tonic-build` and implemented live `tonic` gRPC server (`SubscribeSpatialAlerts` server-streaming + `GetTelemetry`).
  - Added Prometheus `/metrics` exposition endpoint (`text/plain; version=0.0.4`) and live binary UDP `RadioFrame` ingress (`spawn_udp_radio_ingress`).
- **Physics-Fidelity `TRACE_VERSION = 2` Dataset, Cross-Scene ML & SNR Ablation**:
  - Removed all artificial Doppler/velocity clamps in `generate_isac_scene.py`; added multi-target trajectories (`2–3` simultaneous targets with overlapping bulk speeds), `$1/R^4$` Radar Range Equation attenuation, fractional-delay sinc leakage, UAV rotor harmonics, vehicle range-extent chassis, pedestrian sinusoidal gait sidebands, partial NLoS cell shadowing, and dual urban scenes (`munich` + `etoile`).
  - Upgraded `glint-bench` with exact Hungarian per-CPI **OSPA**, **MOTA**, **MOTP**, **ID Switches**, **Classification Accuracy**, cooperative spin-paced scheduling, apples-to-apples multi-target `MutexBaseline`, and `-5 dB` to `+25 dB` SNR sensitivity ablation (`fig6_snr_ospa_ablation.png`).
  - Added NVIDIA GPU DevTools proof notebook (`sionna_rt_gen/02_sionna_rt_3d_moving_mesh_and_nsight.ipynb`) and `docs/NVIDIA_DEVTOOLS_EVIDENCE.md`.

## [0.2.2] — 2026-12-13
### Added
- Custom NVIDIA-palette hero banner (`assets/glintsdf_banner.png`) and precision vector SVG pipeline schematic (`assets/glintsdf_architecture.svg`).
- Full **TESSERON v1.0.0** unified 6G AI-RAN stack integration section detailing `GlintSDF → Kovara` lineage alongside `BorrowPHY` (`Kymara`), `Ferricage` (`Apsidal`), and `PithRoute` (`Oktara`).
### Changed
- Removed venue/conference-specific labels from `README.md` to keep the repository venue-neutral.
- Aligned repository topics (`tesseron`, `ai-ran`, `nvidia-aerial`, `nvidia-sionna`, `mmwave`, `zero-allocation`) and homepage link across the 6G Rust ecosystem.

## [0.2.1] — 2026-12-13
### Changed
- Aligned Cargo workspace crate versions (`0.2.1`) and `CITATION.cff` with GitHub release tags.
- Eliminated all Clippy warnings across the entire workspace (`cargo clippy --workspace --all-targets -- -D warnings`).
- Upgraded GitHub Actions CI (`ci.yml`) to enforce zero-warning Clippy linting and Go baseline build verification.
- Polished `README.md` with crate API overview, `TESSERON` multi-repo ecosystem links (`BorrowPHY`, `Ferricage`, `PithRoute`), and release badges.
- Added `CHANGELOG.md`.

## [0.2.0] — 2026-12-13
### Added
- **3D NVIDIA Sionna RT (Mitsuba 3) Munich Evaluation**: Full support for Sionna RT 1.x/2.x `PathSolver` with AGC-normalized 3D specular/diffracted urban multipath (`240 CPIs × 4 gNB cells = 960 Range-Doppler maps`).
- **Range-Invariant `DopplerNet` (19.4 KiB ONNX, opset 18)**: Preserves 100% of 32-bin slow-time Doppler resolution with fast-time range translation invariance (`96.35%` single-cell held-out accuracy, `1.000` fused 4-cell F1, `0.97 m` 2D Position RMSE).
- **1 → 16 Cell Scaling & 15s Sustained RSS Stability Harness**: Added `--pace-us` and `--stress-secs` Linux `/proc/self/statm` RSS + windowed latency stress testing across Rust (`glint-bench`), Go 1.24 (`go_sdf_baseline`), and Python (`python_sdf_baseline.py`).

## [0.1.0] — 2026-12-11
### Added
- Initial 5-crate Rust workspace (`glint-proto`, `cleave-sdf`, `weft-sdf`, `glint-exposure`, `glint-bench`).
- Zero-copy `#[repr(C)]` wire/ring schemas and `quanta` 4-stage nanosecond provenance clock.
- Lock-free `IngressSplitter` (`rtrb` SPSC communication fast-path + drop-oldest bounded sensing queue) and provably zero-allocation 2D Range-Doppler `rustfft` processor (`tests/zero_alloc_dsp.rs`).
