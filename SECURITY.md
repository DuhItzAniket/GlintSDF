# Security Policy & Memory-Safety Posture

## Zero-`unsafe` Production Guarantee

Every production crate in the **GlintSDF v1.0.0** workspace enforces `#![forbid(unsafe_code)]` at the crate root:

| Crate | Policy | Wire Deserialization | Concurrency Primitives |
| :--- | :--- | :--- | :--- |
| `crates/glint-proto` | `#![forbid(unsafe_code)]` | `bytemuck::Pod` + `try_pod_read_unaligned` | Immutable value types |
| `crates/cleave-sdf` | `#![forbid(unsafe_code)]` | Fixed `#[repr(C)]` `Copy` structs | `rtrb` SPSC rings + `crossbeam-channel` |
| `crates/weft-sdf` | `#![forbid(unsafe_code)]` | Safe slice views (`TensorRef::from_array_view`) | Single-writer fixed-array EKF & correlator |
| `crates/glint-exposure` | `#![forbid(unsafe_code)]` | `bytemuck::Pod` UDP + `prost`/`tonic` gRPC | Bounded `tokio::sync::broadcast` |
| `crates/glint-bench` | `#![forbid(unsafe_code)]` | `bytemuck::Pod` trace loader | `Arc` + atomic counters |

Workspace-level Clippy further enforces `undocumented_unsafe_blocks = "deny"` so even test-only harnesses (such as the custom `GlobalAlloc` counter in `crates/cleave-sdf/tests/zero_alloc_dsp.rs`) require explicit `// SAFETY:` invariants.

## Network & Input-Boundary Hardening

1. **Adversarial RF Packet Sanitization**:
   - `CirEcho::is_finite_valid()` rejects any sensing frame containing `NaN`, `±Infinity`, or non-positive carrier frequency / bandwidth before it enters the 2D Range-Doppler DSP loop.
   - `spawn_udp_radio_ingress` validates exact datagram length (`size_of::<RadioFrame>()`), valid `FrameKind` discriminant, and finite complex samples, incrementing `glint_malformed_frames_rejected_total` without panicking or allocating.
2. **Bounded Subscriber DoS Protection**:
   - `glint-exposure` enforces atomic hard caps (`MAX_WS_SUBSCRIBERS = 128`, `MAX_GRPC_SUBSCRIBERS = 128`), returning HTTP `503 Service Unavailable` or gRPC `RESOURCE_EXHAUSTED` when saturated.
   - Lagging WebSocket/gRPC subscribers drop stale alerts via `tokio::sync::broadcast` without ever applying backpressure to `WeftEngine` or `CleavePipeline`.
3. **Bounded Memory Hot Path**:
   - Zero heap allocations inside `cleave-sdf` DSP (`tests/zero_alloc_dsp.rs`) and fixed-capacity stack tables in `weft-sdf` (`MAX_CELLS = 64`, `MAX_TRACKS = 32`, `MAX_TARGETS_PER_CPI = 4`) eliminate unbounded memory growth under RF flooding.

## Dependency Vulnerability Auditing

We audit both Rust and Python dependency trees continuously:

```bash
# Rust RustSec Advisory Database audit
cargo audit

# Python PyPA vulnerability audit
pip-audit

# Static lint & safety gate
cargo clippy --workspace --all-targets -- -D warnings
```

## Reporting a Vulnerability

If you discover a security or memory-safety issue in GlintSDF, please open a private security advisory on GitHub (`https://github.com/DuhItzAniket/GlintSDF/security/advisories/new`) with reproduction steps and affected commit hash. We aim to acknowledge reports within 48 hours.
