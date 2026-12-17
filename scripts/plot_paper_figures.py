#!/usr/bin/env python3
"""
Generate publication-grade evaluation figures for GlintSDF v1.0.0:
  1. fig1_latency_scaling.png       — E2E P50/P99 latency vs. cell count
                                      (GlintSDF-CFAR, GlintSDF-ORT, MutexBaseline, GoSDF, PythonSDF)
  2. fig2_stage_breakdown.png       — Stacked-bar stage-by-stage provenance breakdown
                                      (t_rf_ingress -> t_cleave -> t_weft -> t_alert_emit)
  3. fig3_comm_isolation.png        — Live 6G comm P50/P99 latency & sensing drop-oldest rate
                                      under escalating sensing burst spikes (1x -> 25x)
  4. fig4_range_doppler_heatmap.png — Real multi-target 2D Range-Doppler heatmap + zoomed 16x16
                                      micro-Doppler patches (Pedestrian gait / Vehicle chassis / UAV rotors)
  5. fig5_memory_stability.png      — Sustained multi-cell RSS & windowed latency stability (Zero-GC vs GC)
  6. fig6_snr_ospa_ablation.png     — Multi-target OSPA (m), MOTA, Hungarian F1, and Classification
                                      Accuracy vs. RF SNR (-5 dB to +25 dB)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def plot_latency_scaling(rust_cfar: list, rust_ort: list, go_base: list, py_base: list, out_dir: Path) -> None:
    cells = sorted({r["num_cells"] for r in rust_cfar if "GlintSDF" in r["system"]})

    def extract(records, substr, metric):
        vals = []
        for c in cells:
            m = [r["e2e"][metric] for r in records if r["num_cells"] == c and substr in r["system"]]
            vals.append(m[0] if m else np.nan)
        return vals

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=False)

    series = [
        ("GlintSDF (Lock-Free + 2D CA-CFAR)", rust_cfar, "GlintSDF", "#76B900", "s-"),
        ("GlintSDF (Lock-Free + ORT 16×16 CNN)", rust_ort, "GlintSDF", "#0088CC", "o-"),
        ("MutexBaseline (Locked + Same EKF/CFAR)", rust_cfar, "Mutex", "#E67E22", "^--"),
        ("Go SDF (Goroutines + GC)", go_base, "GoSDF", "#8E44AD", "v--"),
        ("Python SDF (Queue+NumPy+ORT)", py_base, "PythonSDF", "#C0392B", "D-."),
    ]

    for ax, metric, title in [
        (axes[0], "p50_us", "Median (P50) Sensing-to-Alert Latency"),
        (axes[1], "p99_us", "Tail (P99) Sensing-to-Alert Latency"),
    ]:
        for label, data, key, color, style in series:
            if not data:
                continue
            y = extract(data, key, metric)
            if all(np.isnan(v) for v in y):
                continue
            ax.plot(cells, y, style, color=color, linewidth=2.0, markersize=6, label=label)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Concurrent gNB Cells (log₂ scale)")
        ax.set_ylabel("Latency (μs, log scale)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(cells)
        ax.set_xticklabels([str(c) for c in cells])
        ax.legend(frameon=True, loc="best")

    fig.suptitle(
        "GlintSDF v1.0.0 Multi-Cell Latency Scaling (Multi-Target EKF + 2D CA-CFAR) vs. Locked/GC Baselines",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_latency_scaling.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_latency_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_stage_breakdown(rust_cfar: list, rust_ort: list, go_base: list, py_base: list, out_dir: Path) -> None:
    avail_cells = sorted({r["num_cells"] for r in rust_ort if "GlintSDF" in r["system"]})
    target_cell = 4 if 4 in avail_cells else max(avail_cells)

    def pick(records, substr):
        for r in records:
            if r["num_cells"] == target_cell and substr in r["system"]:
                return r
        return None

    rows = [
        ("GlintSDF\n(2D CA-CFAR)", pick(rust_cfar, "GlintSDF")),
        ("GlintSDF\n(ORT 16×16)", pick(rust_ort, "GlintSDF")),
        ("MutexBaseline\n(Locked)", pick(rust_cfar, "Mutex")),
        ("Go SDF\n(GC)", pick(go_base, "GoSDF")),
        ("Python SDF\n(NumPy+ORT)", pick(py_base, "PythonSDF")),
    ]
    rows = [(lbl, r) for lbl, r in rows if r is not None]

    labels = [x[0] for x in rows]
    cleave = np.array([x[1]["stage_cleave"]["p50_us"] for x in rows])
    weft = np.array([x[1]["stage_weft"]["p50_us"] for x in rows])
    emit = np.array([x[1]["stage_emit"]["p50_us"] for x in rows])

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    x = np.arange(len(labels))
    w = 0.52

    ax.bar(x, cleave, w, label="Stage 1: CleaveSDF (Ingress + 2D FFT)", color="#0088CC")
    ax.bar(x, weft, w, bottom=cleave, label="Stage 2: WeftSDF (2D CA-CFAR / CNN + EKF Fusion)", color="#FF9F1C")
    ax.bar(x, emit, w, bottom=cleave + weft, label="Stage 3: Alert Emission", color="#76B900")

    for i in range(len(labels)):
        tot = cleave[i] + weft[i] + emit[i]
        ax.text(x[i], tot * 1.03, f"{tot:.1f} μs", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, float(np.max(cleave + weft + emit)) * 1.18)
    ax.set_ylabel("Median Stage Latency (μs)")
    ax.set_title(
        f"End-to-End Provenance Latency Breakdown ({target_cell} Concurrent gNB Cells, Multi-Target v2 Trace)",
        fontweight="bold",
    )
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_stage_breakdown.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_stage_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_comm_isolation(comm_data: list, out_dir: Path) -> None:
    ratios = sorted({p["sensing_burst_ratio"] for p in comm_data})
    glint_p50 = [
        next(p["comm_latency"]["p50_us"] for p in comm_data if p["sensing_burst_ratio"] == r and "GlintSDF" in p["system"])
        for r in ratios
    ]
    mutex_p50 = [
        next(p["comm_latency"]["p50_us"] for p in comm_data if p["sensing_burst_ratio"] == r and "Mutex" in p["system"])
        for r in ratios
    ]
    drops = [
        next(p["sensing_dropped_oldest"] for p in comm_data if p["sensing_burst_ratio"] == r and "GlintSDF" in p["system"])
        for r in ratios
    ]

    fig, ax1 = plt.subplots(figsize=(7.6, 4.2))
    ax1.plot(ratios, glint_p50, "o-", color="#76B900", linewidth=2.4, markersize=7, label="GlintSDF Comm P50 (rtrb + drop-oldest)")
    ax1.plot(ratios, mutex_p50, "s--", color="#C0392B", linewidth=2.4, markersize=7, label="Shared Mutex Queue Comm P50")
    ax1.set_xlabel("Sensing-to-Communication Burst Ratio (×)")
    ax1.set_ylabel("Live 6G Communication Median Latency (μs)")
    ax1.set_ylim(0, max(max(mutex_p50), max(glint_p50), 1.0) * 1.28)
    ax1.set_xticks(ratios)
    ax1.set_xticklabels([f"{r}×" for r in ratios])

    ax2 = ax1.twinx()
    ax2.bar([r + 0.7 for r in ratios], drops, width=1.1, alpha=0.22, color="#0088CC", label="GlintSDF Evicted Stale Sensing Echoes")
    ax2.set_ylabel("Evicted Stale Sensing Echoes (count)", color="#0077B6")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    ax1.set_title("Communication-Plane Latency Isolation Under Sensing Spikes (0 Comm Drops)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_comm_isolation.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_comm_isolation.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_range_doppler_heatmaps(trace_path: Path, out_dir: Path) -> None:
    """Plots full multi-target 2D Range-Doppler scene + zoomed 16x16 micro-Doppler patches."""
    with open(trace_path, "rb") as f:
        magic, ver, n_cells, n_cpis, n_r, n_d, fc, bw, tsym = struct.unpack("<8s5I3f", f.read(40))
        assert magic == b"GLINTSDF"
        hann_d = np.hanning(n_d)[:, None].astype(np.float32)
        range_res = 299_792_458.0 / (2.0 * bw * 1e6)
        lam = 299_792_458.0 / (fc * 1e9)
        vel_res = lam / (2.0 * n_d * tsym * 1e-6)
        half_d = n_d // 2

        full_scene = None
        patches = {}
        best_snr = {}
        for _ in range(n_cpis):
            targets = []
            if ver >= 2:
                _cpi_idx, n_tgt = struct.unpack("<2I", f.read(8))
                for slot in range(4):
                    tid, cls_id, px, py, vx, vy, r0, vr0 = struct.unpack("<IB3x6f", f.read(32))
                    if slot < n_tgt and cls_id != 0:
                        targets.append((cls_id, px, py, vx, vy))
            else:
                _cpi_idx, cls_id, px, py, vx, vy, r0, vr0 = struct.unpack("<IB3x6f", f.read(32))
                if cls_id != 0:
                    targets.append((cls_id, px, py, vx, vy))

            for c in range(n_cells):
                raw = np.frombuffer(f.read(n_d * n_r * 8), dtype="<f4").reshape(n_d, n_r, 2)
                cir = raw[..., 0] + 1j * raw[..., 1]
                cir = cir - cir.mean(axis=0, keepdims=True)
                rd = np.fft.fftshift(np.fft.fft(cir * hann_d, axis=0) / n_d, axes=0)
                pwr_db = 10.0 * np.log10(np.maximum(np.abs(rd) ** 2, 1e-12))
                med_db = float(np.median(pwr_db))

                if c == 0 and full_scene is None and len(targets) >= 3:
                    full_scene = pwr_db.copy()

                gx, gy = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)][c % 4]
                for cls_id, px, py, vx, vy in targets:
                    dx, dy = px - gx, py - gy
                    r_m = math.hypot(dx, dy)
                    r_bin = int(round(r_m / range_res))
                    v_rad = (dx * vx + dy * vy) / max(r_m, 1e-3)
                    d_bin = int(round(half_d + v_rad / vel_res)) % n_d
                    if 2 <= r_bin < n_r - 2 and abs(d_bin - half_d) >= 1:
                        pk = float(pwr_db[d_bin, r_bin])
                        snr = pk - med_db
                        if snr > best_snr.get(cls_id, -1e9):
                            best_snr[cls_id] = snr
                            d_idx = (np.arange(16) - 8 + d_bin) % n_d
                            r_idx = np.clip(np.arange(16) - 8 + r_bin, 0, n_r - 1)
                            patch = pwr_db[np.ix_(d_idx, r_idx)]
                            patches[cls_id] = np.clip((patch - (pk - 40.0)) / 40.0, 0.0, 1.0)

    fig, axes = plt.subplots(1, 4, figsize=(14.6, 3.8))
    fig.subplots_adjust(wspace=0.34)
    extent = [0, n_r * range_res, -(n_d // 2) * vel_res, (n_d // 2) * vel_res]
    if full_scene is not None:
        axes[0].imshow(
            full_scene, aspect="auto", origin="lower", extent=extent, cmap="inferno", vmin=-55, vmax=0
        )
        axes[0].set_title("Full Multi-Target CPI\n(3 Simultaneous Targets)", fontweight="bold", fontsize=10)
        axes[0].set_xlabel("Range (m)")
        axes[0].set_ylabel("Radial Velocity (m/s)")

    titles = {
        1: "Pedestrian (16×16)\nGait Sidebands (±2 bins)",
        2: "Vehicle (16×16)\nExtended Range Chassis",
        3: "UAV (16×16)\nRotor Harmonics (±4 bins)",
    }
    im = None
    for ax, cls_id in zip(axes[1:], [1, 2, 3]):
        if cls_id in patches:
            im = ax.imshow(patches[cls_id], aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)
        ax.set_title(titles[cls_id], fontweight="bold", fontsize=10)
        ax.set_xlabel("Local Range Bin (Δr)")
        ax.set_ylabel("Local Doppler Bin (Δd)")

    if im is not None:
        fig.colorbar(im, ax=axes[1:].ravel().tolist(), label="Peak-Normalized Power [0, 1]", shrink=0.90, pad=0.02)
    fig.suptitle(
        "CleaveSDF 2D Range-Doppler & 16×16 Micro-Doppler Signatures (28 GHz / 400 MHz, Overlapping Speeds)",
        fontweight="bold",
        y=1.05,
    )
    fig.savefig(out_dir / "fig4_range_doppler_heatmap.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_range_doppler_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_memory_stability(
    rust_cfar_stress: list,
    rust_ort_stress: list,
    go_stress: list,
    py_stress: list,
    out_dir: Path,
) -> None:
    if not rust_ort_stress and not rust_cfar_stress:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))

    series = [
        ("GlintSDF (Rust + 2D CA-CFAR, Zero-GC)", rust_cfar_stress, "#76B900", "s-"),
        ("GlintSDF (Rust + ORT 16×16 CNN, Zero-GC)", rust_ort_stress, "#0088CC", "o-"),
        ("Go SDF (Goroutines + GC)", go_stress, "#8E44AD", "v--"),
        ("Python SDF (Queue + NumPy + ORT)", py_stress, "#C0392B", "D-."),
    ]

    for label, data, color, style in series:
        if not data:
            continue
        t = [d["elapsed_s"] for d in data]
        rss = [d["rss_mb"] for d in data]
        p50 = [d["p50_us"] for d in data]
        axes[0].plot(t, rss, style, color=color, linewidth=2.0, markersize=4.5, label=label)
        axes[1].plot(t, p50, style, color=color, linewidth=2.0, markersize=4.5, label=label)

    axes[0].set_title("Process Resident Memory (RSS) Over Time", fontweight="bold")
    axes[0].set_xlabel("Elapsed Continuous Stress Time (s)")
    axes[0].set_ylabel("Process RSS (MiB)")
    axes[0].legend(frameon=True, loc="center right")

    axes[1].set_title("Windowed Median (P50) Latency Stability Over Time", fontweight="bold")
    axes[1].set_xlabel("Elapsed Continuous Stress Time (s)")
    axes[1].set_ylabel("Windowed P50 Latency (μs, log scale)")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=True, loc="center right")

    fig.suptitle("Sustained Multi-Cell Stress Test (4 gNBs, Multi-Target Stream)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_memory_stability.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_memory_stability.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_snr_ablation(snr_data: list, out_dir: Path) -> None:
    if not snr_data:
        return
    snrs = [d["snr_db"] for d in snr_data]
    ospa_ort = [d["ort"]["ospa_m"] for d in snr_data]
    ospa_cfar = [d["cfar"]["ospa_m"] for d in snr_data]
    f1_ort = [d["ort"]["f1"] for d in snr_data]
    mota_ort = [d["ort"]["mota"] for d in snr_data]
    cls_ort = [d["ort"]["class_accuracy"] for d in snr_data]
    cls_cfar = [d["cfar"]["class_accuracy"] for d in snr_data]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))

    axes[0].plot(snrs, ospa_ort, "o-", color="#0088CC", linewidth=2.2, label="GlintSDF + ORT 16×16 CNN (OSPA)")
    axes[0].plot(snrs, ospa_cfar, "s--", color="#76B900", linewidth=2.0, label="GlintSDF + 2D CA-CFAR (OSPA)")
    axes[0].axhline(4.0, color="#888888", linestyle=":", linewidth=1.2, label="OSPA Cutoff c = 4.0 m")
    axes[0].set_title("Multi-Target OSPA Error vs. RF SNR (Lower is Better)", fontweight="bold")
    axes[0].set_xlabel("Reference Post-FFT SNR at 10 m (dB)")
    axes[0].set_ylabel("OSPA Distance (m)")
    axes[0].set_ylim(0, 4.35)
    axes[0].legend(frameon=True, loc="best")

    axes[1].plot(snrs, f1_ort, "o-", color="#76B900", linewidth=2.2, label="Hungarian Detection F1 (ORT)")
    axes[1].plot(snrs, mota_ort, "^-", color="#FF9F1C", linewidth=2.0, label="Multi-Target MOTA (EKF + Hungarian)")
    axes[1].plot(snrs, cls_ort, "s-", color="#0088CC", linewidth=2.2, label="Fused Track Class Accuracy (16×16 CNN)")
    axes[1].plot(snrs, cls_cfar, "d--", color="#8E44AD", linewidth=1.8, label="Fused Track Class Accuracy (Heuristic)")
    axes[1].set_title("Multi-Target Tracking & Micro-Doppler Accuracy vs. SNR", fontweight="bold")
    axes[1].set_xlabel("Reference Post-FFT SNR at 10 m (dB)")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(frameon=True, loc="lower right")

    fig.suptitle(
        "GlintSDF v1.0.0 SNR Sensitivity Ablation (4 gNBs, 2–3 Simultaneous Targets, Overlapping Speeds)",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_snr_ospa_ablation.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig6_snr_ospa_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-cfar", type=Path, required=True)
    parser.add_argument("--rust-ort", type=Path, required=True)
    parser.add_argument("--go-base", type=Path, default=None)
    parser.add_argument("--py-base", type=Path, required=True)
    parser.add_argument("--comm-iso", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--rust-cfar-stress", type=Path, default=None)
    parser.add_argument("--rust-ort-stress", type=Path, default=None)
    parser.add_argument("--go-stress", type=Path, default=None)
    parser.add_argument("--py-stress", type=Path, default=None)
    parser.add_argument("--snr-ablation", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rust_cfar = json.loads(args.rust_cfar.read_text())
    rust_ort = json.loads(args.rust_ort.read_text())
    go_base = json.loads(args.go_base.read_text()) if args.go_base and args.go_base.exists() else []
    py_base = json.loads(args.py_base.read_text())
    comm_iso = json.loads(args.comm_iso.read_text())

    plot_latency_scaling(rust_cfar, rust_ort, go_base, py_base, args.out_dir)
    plot_stage_breakdown(rust_cfar, rust_ort, go_base, py_base, args.out_dir)
    plot_comm_isolation(comm_iso, args.out_dir)
    plot_range_doppler_heatmaps(args.trace, args.out_dir)

    load_opt = lambda p: json.loads(p.read_text()) if p and p.exists() else []
    plot_memory_stability(
        load_opt(args.rust_cfar_stress),
        load_opt(args.rust_ort_stress),
        load_opt(args.go_stress),
        load_opt(args.py_stress),
        args.out_dir,
    )

    if args.snr_ablation and args.snr_ablation.exists():
        plot_snr_ablation(json.loads(args.snr_ablation.read_text()), args.out_dir)

    print(f"[GlintSDF] Generated all publication figures -> {args.out_dir}/")


if __name__ == "__main__":
    main()
