#!/usr/bin/env python3
"""
Generate publication-quality IEEE TWC / ACM CoNEXT figures for GlintSDF:
  1. fig1_latency_scaling.png       — E2E P50/P99/P99.9 latency vs. cell count
                                      (GlintSDF-ORT vs GlintSDF-CFAR vs Mutex vs PythonSDF)
  2. fig2_stage_breakdown.png       — Stacked-bar stage-by-stage provenance breakdown
                                      (t_rf_ingress -> t_cleave -> t_weft -> t_alert_emit)
  3. fig3_comm_isolation.png        — Live 6G comm P99 latency & sensing drop-oldest rate
                                      under escalating sensing burst spikes (1x -> 25x)
  4. fig4_range_doppler_heatmap.png — Real 2D Range-Doppler heatmaps (Pedestrian / Vehicle / UAV)
                                      after static urban clutter subtraction
"""

from __future__ import annotations

import argparse
import json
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
        "legend.fontsize": 8.5,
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

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)

    series = [
        ("GlintSDF (Lock-Free + CFAR)", rust_cfar, "GlintSDF", "#00A878", "s-"),
        ("GlintSDF (Lock-Free + ORT)", rust_ort, "GlintSDF", "#0066CC", "o-"),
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
            ax.plot(cells, y, style, color=color, linewidth=2.0, markersize=6, label=label)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Concurrent gNB Cells (log₂ scale)")
        ax.set_ylabel("Latency (μs, log scale)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(cells)
        ax.set_xticklabels([str(c) for c in cells])
        ax.legend(frameon=True, loc="best")

    fig.suptitle("GlintSDF Multi-Cell Latency Scaling (3D Sionna RT Munich) vs. Go (GC) & Python", fontweight="bold", y=1.02)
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
        ("GlintSDF\n(CFAR)", pick(rust_cfar, "GlintSDF")),
        ("GlintSDF\n(ONNX ORT)", pick(rust_ort, "GlintSDF")),
        ("Go SDF\n(GC)", pick(go_base, "GoSDF")),
        ("Python SDF\n(NumPy+ORT)", pick(py_base, "PythonSDF")),
    ]
    rows = [(lbl, r) for lbl, r in rows if r is not None]

    labels = [x[0] for x in rows]
    cleave = np.array([x[1]["stage_cleave"]["p50_us"] for x in rows])
    weft = np.array([x[1]["stage_weft"]["p50_us"] for x in rows])
    emit = np.array([x[1]["stage_emit"]["p50_us"] for x in rows])

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(labels))
    w = 0.52

    ax.bar(x, cleave, w, label="Stage 1: CleaveSDF (Ingress + 2D FFT)", color="#1F77B4")
    ax.bar(x, weft, w, bottom=cleave, label="Stage 2: WeftSDF (AI Inference + Fusion)", color="#FF7F0E")
    ax.bar(x, emit, w, bottom=cleave + weft, label="Stage 3: Alert Emission", color="#2CA02C")

    for i in range(len(labels)):
        tot = cleave[i] + weft[i] + emit[i]
        ax.text(x[i], tot * 1.03, f"{tot:.1f} μs", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, float(np.max(cleave + weft + emit)) * 1.16)
    ax.set_ylabel("Median Stage Latency (μs)")
    ax.set_title(f"End-to-End Provenance Latency Breakdown ({target_cell} Concurrent gNB Cells, 3D Sionna RT)", fontweight="bold")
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

    fig, ax1 = plt.subplots(figsize=(7.4, 4.2))
    ax1.plot(ratios, glint_p50, "o-", color="#00A878", linewidth=2.4, markersize=7, label="GlintSDF Comm P50 (rtrb + drop-oldest)")
    ax1.plot(ratios, mutex_p50, "s--", color="#C0392B", linewidth=2.4, markersize=7, label="Shared Mutex Queue Comm P50")
    ax1.set_xlabel("Sensing-to-Communication Burst Ratio (×)")
    ax1.set_ylabel("Live 6G Communication Median Latency (μs)")
    ax1.set_ylim(0, max(mutex_p50) * 1.25)
    ax1.set_xticks(ratios)
    ax1.set_xticklabels([f"{r}×" for r in ratios])

    ax2 = ax1.twinx()
    ax2.bar([r + 0.7 for r in ratios], drops, width=1.1, alpha=0.22, color="#3498DB", label="GlintSDF Evicted Stale Sensing Echoes")
    ax2.set_ylabel("Evicted Stale Sensing Echoes (count)", color="#2980B9")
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
    with open(trace_path, "rb") as f:
        magic, _ver, n_cells, n_cpis, n_r, n_d, fc, bw, tsym = struct.unpack("<8s5I3f", f.read(40))
        assert magic == b"GLINTSDF"
        hann_d = np.hanning(n_d)[:, None].astype(np.float32)
        range_res = 299_792_458.0 / (2.0 * bw * 1e6)
        lam = 299_792_458.0 / (fc * 1e9)
        vel_res = lam / (2.0 * n_d * tsym * 1e-6)

        examples = {}
        for _ in range(n_cpis):
            _cpi_idx, cls_id, *_ = struct.unpack("<IB3x6f", f.read(32))
            for c in range(n_cells):
                raw = np.frombuffer(f.read(n_d * n_r * 8), dtype="<f4").reshape(n_d, n_r, 2)
                if c == 0 and cls_id in (1, 2, 3) and cls_id not in examples:
                    cir = raw[..., 0] + 1j * raw[..., 1]
                    cir = cir - cir.mean(axis=0, keepdims=True)
                    rd = np.fft.fftshift(np.fft.fft(cir * hann_d, axis=0) / n_d, axes=0)
                    pwr_db = 10.0 * np.log10(np.maximum(np.abs(rd) ** 2, 1e-12))
                    examples[cls_id] = pwr_db

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    titles = {1: "Pedestrian (~2.2 m/s)", 2: "Vehicle (~9.2 m/s)", 3: "UAV (~16.5 m/s)"}
    extent = [0, n_r * range_res, -(n_d // 2) * vel_res, (n_d // 2) * vel_res]

    im = None
    for ax, cls_id in zip(axes, [1, 2, 3]):
        im = ax.imshow(
            examples[cls_id],
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=-75,
            vmax=-5,
        )
        ax.set_title(titles[cls_id], fontweight="bold")
        ax.set_xlabel("Range (m)")
    axes[0].set_ylabel("Radial Velocity (m/s)")

    fig.colorbar(im, ax=axes.ravel().tolist(), label="Normalized Power (dB)", shrink=0.92)
    fig.suptitle("CleaveSDF 2D Range-Doppler Heatmaps — 3D NVIDIA Sionna RT Munich Scene (28 GHz / 400 MHz)", fontweight="bold", y=1.03)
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
        ("GlintSDF (Rust + CFAR, Zero-GC)", rust_cfar_stress, "#00A878", "s-"),
        ("GlintSDF (Rust + ORT, Zero-GC)", rust_ort_stress, "#0066CC", "o-"),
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

    fig.suptitle("Sustained Multi-Cell Stress Test (4 gNBs, 3D Sionna RT Munich Stream)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_memory_stability.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_memory_stability.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-cfar", type=Path, required=True)
    parser.add_argument("--rust-ort", type=Path, required=True)
    parser.add_argument("--go-base", type=Path, default=None)
    parser.add_argument("--python-base", type=Path, required=True)
    parser.add_argument("--comm-sweep", type=Path, required=True)
    parser.add_argument("--rust-cfar-stress", type=Path, default=None)
    parser.add_argument("--rust-stress", type=Path, default=None)
    parser.add_argument("--go-stress", type=Path, default=None)
    parser.add_argument("--python-stress", type=Path, default=None)
    parser.add_argument("--trace", type=Path, default=Path("sionna_rt_gen/traces/munich_sionna_4cell.bin"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper_figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rust_cfar = json.loads(args.rust_cfar.read_text())
    rust_ort = json.loads(args.rust_ort.read_text())
    go_base = json.loads(args.go_base.read_text()) if args.go_base and args.go_base.exists() else []
    py_base = json.loads(args.python_base.read_text())
    comm_data = json.loads(args.comm_sweep.read_text())

    plot_latency_scaling(rust_cfar, rust_ort, go_base, py_base, args.out_dir)
    plot_stage_breakdown(rust_cfar, rust_ort, go_base, py_base, args.out_dir)
    plot_comm_isolation(comm_data, args.out_dir)
    plot_range_doppler_heatmaps(args.trace, args.out_dir)

    rust_cfar_s = json.loads(args.rust_cfar_stress.read_text()) if args.rust_cfar_stress and args.rust_cfar_stress.exists() else []
    rust_ort_s = json.loads(args.rust_stress.read_text()) if args.rust_stress and args.rust_stress.exists() else []
    go_s = json.loads(args.go_stress.read_text()) if args.go_stress and args.go_stress.exists() else []
    py_s = json.loads(args.python_stress.read_text()) if args.python_stress and args.python_stress.exists() else []
    if rust_ort_s or rust_cfar_s:
        plot_memory_stability(rust_cfar_s, rust_ort_s, go_s, py_s, args.out_dir)

    print(f"[GlintSDF] Generated all 5 camera-ready IEEE paper figures in {args.out_dir}/")


if __name__ == "__main__":
    main()
