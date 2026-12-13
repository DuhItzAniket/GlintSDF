# Changelog

All notable changes to **GlintSDF** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
- **1 → 16 Cell Scaling & 15s Sustained RSS Stability Harness**: Added `--pace-us` and `--stress-secs` Linux `/proc/self/statm` RSS + windowed latency stress testing across Rust (`glint-bench`), Go 1.24 (`go_sdf_baseline`), and Python (`python_sdf_baseline.py`), demonstrating `0.00 MiB` RSS drift (`GlintSDF CFAR`) and `21.9x–23.3x` faster 16-cell latency vs. Python.
- **5 Camera-Ready Figures & Reference Manuscript**: Generated `fig1`–`fig5` (PNG + vector PDF) and full `IEEEtran` LaTeX draft (`paper/glintsdf_twc.tex` + `paper/references.bib`).

## [0.1.0] — 2026-12-11
### Added
- Initial 5-crate Rust workspace (`glint-proto`, `cleave-sdf`, `weft-sdf`, `glint-exposure`, `glint-bench`).
- Zero-copy `#[repr(C)]` wire/ring schemas and `quanta` 4-stage nanosecond provenance clock.
- Lock-free `IngressSplitter` (`rtrb` SPSC communication fast-path + drop-oldest bounded sensing queue) and provably zero-allocation 2D Range-Doppler `rustfft` processor (`tests/zero_alloc_dsp.rs`).
- Live ONNX Runtime (`ort` `load-dynamic`) & 2D CA-CFAR inference trait, damped 2D Gauss-Newton range trilateration, weighted least-squares 2D Doppler velocity reconstruction, and fixed 64-slot lock-free `SpatialTrackTable`.
- 3GPP-style async `axum` WebSocket (`/v1/ws/alerts`) & REST (`/v1/telemetry`, `/health`) broker (`glint-sdf-server`) + `proto/glint_sdf.proto` gRPC schema.
- Go 1.24 (GC) and Python (Queue + NumPy + ORT) baselines, Colab+ GPU notebook, and GitHub Actions CI.
