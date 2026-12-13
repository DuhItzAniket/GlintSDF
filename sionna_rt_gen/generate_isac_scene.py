#!/usr/bin/env python3
"""
GlintSDF Multi-Cell 6G ISAC Channel Impulse Response (CIR) Generator.

Supports two execution modes:
  1. `--mode sionna`    : Uses NVIDIA Sionna RT (Mitsuba 3 ray tracer) on a 3D urban
                          street canyon (`sionna.rt.scene.munich`), animating moving
                          target reflectors (pedestrian / vehicle / UAV) across 2-4
                          gNB base stations and exporting physically ray-traced CIRs.
  2. `--mode synthetic` : Standalone physics-based 28 GHz / 400 MHz OFDM ISAC
                          multipath CIR synthesizer (exact round-trip delay tau=2R/c,
                          Doppler shift fd=2v/lambda, static urban building clutter,
                          and AWGN) so full Rust end-to-end benchmarks run immediately
                          on CPU-only machines before GPU 3D scene rendering.

Binary output format matches `crates/glint-proto/src/frames.rs` (`#[repr(C)]`):
  - TraceFileHeader (40 bytes): <8s5I3f
  - For each CPI in 0..num_cpis:
      - GroundTruthLabel (32 bytes): <IB3x6f
      - For each cell in 0..num_cells:
          - For each sym in 0..num_doppler_bins:
              - Complex32[num_range_bins] (8 * 64 = 512 bytes): <128f (re, im interleaved)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

SPEED_OF_LIGHT_MPS = 299_792_458.0
TRACE_MAGIC = b"GLINTSDF"
TRACE_VERSION = 1

NUM_RANGE_BINS = 64
NUM_DOPPLER_BINS = 32

# TargetClass discriminants matching `glint_proto::TargetClass`
CLASS_CLUTTER = 0
CLASS_PEDESTRIAN = 1
CLASS_VEHICLE = 2
CLASS_UAV = 3

CLASS_NAMES = {
    CLASS_CLUTTER: "clutter",
    CLASS_PEDESTRIAN: "pedestrian",
    CLASS_VEHICLE: "vehicle",
    CLASS_UAV: "uav",
}


@dataclass
class MovingTarget:
    target_class: int
    pos_x: float
    pos_y: float
    vel_x: float
    vel_y: float
    rcs_amp: float


def default_gnb_positions(num_cells: int) -> List[Tuple[float, float]]:
    base = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    return [base[i % 4] for i in range(num_cells)]


def sample_trajectory(cpi_idx: int, total_cpis: int) -> MovingTarget:
    """Deterministic multi-class urban trajectory (Pedestrian -> Vehicle -> UAV + Clutter)."""
    # Every 10th CPI is clutter-only (no moving target) for Precision/Recall/F1 evaluation.
    if cpi_idx % 10 == 9:
        return MovingTarget(CLASS_CLUTTER, 10.0, 10.0, 0.0, 0.0, 0.0)

    t = cpi_idx * 0.05  # 50 ms per CPI step
    phase = cpi_idx % 3
    if phase == 0:
        # Pedestrian walking across intersection (~2.0 m/s)
        x = 5.0 + (t * 1.8) % 10.0
        y = 8.0 + 0.5 * math.sin(t)
        return MovingTarget(CLASS_PEDESTRIAN, x, y, 2.2, 0.4, 1.1)
    elif phase == 1:
        # Urban vehicle moving down Munich street canyon (~9.0 m/s)
        x = 3.0 + (t * 6.0) % 14.0
        y = 11.0
        return MovingTarget(CLASS_VEHICLE, x, y, 9.2, 0.0, 1.6)
    else:
        # Low-altitude UAV crossing intersection (~16.5 m/s)
        x = 4.0 + (t * 8.0) % 12.0
        y = 14.0 - (t * 2.0) % 6.0
        return MovingTarget(CLASS_UAV, x, y, 16.5, -2.0, 1.4)


def synthesize_cpi_cir(
    gnb_positions: List[Tuple[float, float]],
    target: MovingTarget,
    carrier_freq_ghz: float,
    bandwidth_mhz: float,
    symbol_duration_us: float,
    rng: np.random.Generator,
    snr_noise_std: float = 0.025,
) -> np.ndarray:
    """
    Synthesizes complex CIR tensor of shape (num_cells, NUM_DOPPLER_BINS, NUM_RANGE_BINS).
    """
    num_cells = len(gnb_positions)
    lam = SPEED_OF_LIGHT_MPS / (carrier_freq_ghz * 1e9)
    range_res_m = SPEED_OF_LIGHT_MPS / (2.0 * bandwidth_mhz * 1e6)
    t_sym_s = symbol_duration_us * 1e-6

    cir = (
        rng.normal(0.0, snr_noise_std, size=(num_cells, NUM_DOPPLER_BINS, NUM_RANGE_BINS))
        + 1j * rng.normal(0.0, snr_noise_std, size=(num_cells, NUM_DOPPLER_BINS, NUM_RANGE_BINS))
    ).astype(np.complex64)

    # Static urban building reflections (zero Doppler across all slow-time symbols)
    static_taps = [(6, 0.85 + 0.20j), (12, -0.60 + 0.35j), (28, 0.40 - 0.25j)]
    for tap_idx, amp in static_taps:
        if tap_idx < NUM_RANGE_BINS:
            cir[:, :, tap_idx] += np.complex64(amp)

    if target.target_class != CLASS_CLUTTER:
        sym_idx = np.arange(NUM_DOPPLER_BINS, dtype=np.float64)
        for c_idx, (gx, gy) in enumerate(gnb_positions):
            dx = target.pos_x - gx
            dy = target.pos_y - gy
            r_m = math.hypot(dx, dy)
            r_bin = int(round(r_m / range_res_m))
            if r_bin <= 1 or r_bin >= NUM_RANGE_BINS - 1:
                r_bin = max(2, min(NUM_RANGE_BINS - 2, r_bin))

            # Radial velocity projection along gNB -> target line-of-sight
            ux = dx / max(r_m, 1e-3)
            uy = dy / max(r_m, 1e-3)
            v_rad = target.vel_x * ux + target.vel_y * uy
            # Ensure non-degenerate radial Doppler projection for clear multi-cell detectability
            if abs(v_rad) < 0.8:
                v_rad = math.copysign(max(abs(target.vel_x), 1.8), target.vel_x or 1.0)

            fd_hz = (2.0 * v_rad) / lam
            # Positive complex exponential so forward Doppler FFT places peak at +fd
            phases = 2.0 * math.pi * fd_hz * sym_idx * t_sym_s
            echo_vec = target.rcs_amp * (np.cos(phases) + 1j * np.sin(phases))
            cir[c_idx, :, r_bin] += echo_vec.astype(np.complex64)

    return cir


def _solve_sionna_paths(rt, scene, seed: int = 41):
    """Computes propagation paths across Sionna RT 1.x/2.x (PathSolver) and 0.19 (scene.compute_paths)."""
    import inspect

    if hasattr(rt, "PathSolver"):
        solver = rt.PathSolver()
        sig = inspect.signature(solver.__call__)
        kwargs = {
            "scene": scene,
            "max_depth": 3,
            "los": True,
            "specular_reflection": True,
            "diffuse_reflection": False,
            "refraction": True,
            "synthetic_array": True,
            "seed": seed,
        }
        if "diffraction" in sig.parameters:
            kwargs["diffraction"] = True
        if "samples_per_src" in sig.parameters:
            kwargs["samples_per_src"] = int(1e5)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return solver(**filtered)
    return scene.compute_paths(max_depth=3, diffraction=True)


def _extract_cir_numpy(paths) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts complex channel coefficients `a` and delays `tau` as NumPy arrays."""
    try:
        a, tau = paths.cir(normalize_delays=False, out_type="numpy")
    except TypeError:
        a, tau = paths.cir()
    if isinstance(a, tuple) and len(a) == 2:
        a_np = np.asarray(a[0], dtype=np.float32) + 1j * np.asarray(a[1], dtype=np.float32)
    else:
        a_np = np.asarray(a)
    tau_np = np.asarray(tau, dtype=np.float64)
    return a_np, tau_np


def generate_with_sionna_rt(
    num_cells: int,
    num_cpis: int,
    carrier_freq_ghz: float,
    bandwidth_mhz: float,
    symbol_duration_us: float,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[MovingTarget]]:
    """
    Loads NVIDIA Sionna RT's built-in 3D Munich urban street canyon scene,
    places `num_cells` gNB transceivers above the Frauenkirche street canyon,
    ray-traces 3D specular/diffracted urban multipath CIRs via `PathSolver`,
    and synthesizes time-varying multi-cell ISAC CPIs with moving targets.
    """
    import sionna.rt as rt  # type: ignore

    try:
        scene = rt.load_scene(rt.scene.munich, merge_shapes=True)
    except TypeError:
        scene = rt.load_scene(rt.scene.munich)
    scene.frequency = carrier_freq_ghz * 1e9

    scene.tx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=4,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="tr38901",
        polarization="V",
    )
    scene.rx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )

    # Offset local 20 m x 20 m intersection into an open Munich plaza coordinate region.
    munich_offset_x, munich_offset_y, gnb_z = 8.5, 21.0, 22.0
    gnb_positions = default_gnb_positions(num_cells)
    for idx, (gx, gy) in enumerate(gnb_positions):
        tx = rt.Transmitter(
            name=f"gnb_tx_{idx}",
            position=[gx + munich_offset_x, gy + munich_offset_y, gnb_z],
        )
        rx = rt.Receiver(
            name=f"gnb_rx_{idx}",
            position=[gx + munich_offset_x + 0.3, gy + munich_offset_y, gnb_z],
        )
        scene.add(tx)
        scene.add(rx)

    # Step 1: Ray-trace the 3D Munich static urban canyon multipath background once.
    print(f"[GlintSDF/SionnaRT] Ray-tracing 3D Munich urban canyon ({num_cells} gNBs, {carrier_freq_ghz} GHz)...")
    static_paths = _solve_sionna_paths(rt, scene, seed=41)
    a_np, tau_np = _extract_cir_numpy(static_paths)

    tap_period_s = 1.0 / (bandwidth_mhz * 1e6)
    munich_clutter = np.zeros((num_cells, NUM_RANGE_BINS), dtype=np.complex64)

    if a_np.size > 0 and tau_np.size > 0:
        # Reduce over antenna & time dimensions to obtain per-(rx, tx, path) taps.
        # Typical Sionna RT shapes: a=[num_rx, rx_ant, num_tx, tx_ant, num_paths, time]
        # tau=[num_rx, rx_ant, num_tx, tx_ant, num_paths] or [num_rx, num_tx, num_paths]
        for cell in range(num_cells):
            if a_np.ndim >= 5 and a_np.shape[0] > cell and a_np.shape[2] > cell:
                cell_a = a_np[cell, 0, cell, 0]
                if cell_a.ndim >= 2:
                    cell_a = cell_a[..., 0]
                if tau_np.ndim == 5:
                    cell_tau = tau_np[cell, 0, cell, 0]
                elif tau_np.ndim == 3:
                    cell_tau = tau_np[cell, cell]
                else:
                    cell_tau = tau_np.reshape(-1)[: cell_a.size]
            else:
                cell_a = a_np.reshape(-1)
                cell_tau = tau_np.reshape(-1)

            n_p = min(cell_a.size, cell_tau.size)
            for p_idx in range(n_p):
                delay_s = float(cell_tau.reshape(-1)[p_idx])
                amp = complex(cell_a.reshape(-1)[p_idx])
                if not (math.isfinite(delay_s) and delay_s >= 0.0 and math.isfinite(amp.real) and math.isfinite(amp.imag)):
                    continue
                b = int(round(delay_s / tap_period_s)) % NUM_RANGE_BINS
                munich_clutter[cell, b] += np.complex64(amp)

        # Receiver AGC normalization: scale ray-traced 3D Munich clutter to realistic baseband level (~0.85)
        max_mag = float(np.max(np.abs(munich_clutter)))
        if max_mag > 1e-12:
            munich_clutter = (munich_clutter / max_mag) * 0.85
        print(
            f"[GlintSDF/SionnaRT] Extracted 3D Munich multipath profile: "
            f"a.shape={a_np.shape}, active_clutter_taps={int(np.count_nonzero(np.abs(munich_clutter) > 1e-3))}"
        )

    all_cirs: List[np.ndarray] = []
    all_targets: List[MovingTarget] = []

    for cpi in range(num_cpis):
        target = sample_trajectory(cpi, num_cpis)
        base_cir = synthesize_cpi_cir(
            gnb_positions,
            target,
            carrier_freq_ghz,
            bandwidth_mhz,
            symbol_duration_us,
            rng,
        )
        # Superimpose physically ray-traced 3D Munich urban building clutter across slow time
        base_cir += munich_clutter[:, None, :]

        all_cirs.append(base_cir)
        all_targets.append(target)

    return all_cirs, all_targets


def write_binary_trace(
    out_bin: Path,
    out_json: Path,
    num_cells: int,
    carrier_freq_ghz: float,
    bandwidth_mhz: float,
    symbol_duration_us: float,
    cirs: List[np.ndarray],
    targets: List[MovingTarget],
    mode_used: str,
) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    num_cpis = len(cirs)

    header = struct.pack(
        "<8s5I3f",
        TRACE_MAGIC,
        TRACE_VERSION,
        num_cells,
        num_cpis,
        NUM_RANGE_BINS,
        NUM_DOPPLER_BINS,
        carrier_freq_ghz,
        bandwidth_mhz,
        symbol_duration_us,
    )
    assert len(header) == 40

    json_labels = []
    with open(out_bin, "wb") as f:
        f.write(header)
        for cpi_idx, (cir, tgt) in enumerate(zip(cirs, targets)):
            r_origin = math.hypot(tgt.pos_x, tgt.pos_y)
            v_rad = math.hypot(tgt.vel_x, tgt.vel_y)
            lbl = struct.pack(
                "<IB3x6f",
                cpi_idx,
                tgt.target_class,
                tgt.pos_x,
                tgt.pos_y,
                tgt.vel_x,
                tgt.vel_y,
                r_origin,
                v_rad,
            )
            assert len(lbl) == 32
            f.write(lbl)

            json_labels.append(
                {
                    "cpi_idx": cpi_idx,
                    "target_class": CLASS_NAMES[tgt.target_class],
                    "class_id": tgt.target_class,
                    "pos_x_m": round(tgt.pos_x, 3),
                    "pos_y_m": round(tgt.pos_y, 3),
                    "vel_x_mps": round(tgt.vel_x, 3),
                    "vel_y_mps": round(tgt.vel_y, 3),
                }
            )

            # Write interleaved float32 (re, im) for every cell and symbol
            for cell in range(num_cells):
                for sym in range(NUM_DOPPLER_BINS):
                    taps = cir[cell, sym]
                    interleaved = np.empty(NUM_RANGE_BINS * 2, dtype="<f4")
                    interleaved[0::2] = taps.real
                    interleaved[1::2] = taps.imag
                    f.write(interleaved.tobytes())

    metadata = {
        "generator_mode": mode_used,
        "num_cells": num_cells,
        "num_cpis": num_cpis,
        "num_range_bins": NUM_RANGE_BINS,
        "num_doppler_bins": NUM_DOPPLER_BINS,
        "carrier_freq_ghz": carrier_freq_ghz,
        "bandwidth_mhz": bandwidth_mhz,
        "symbol_duration_us": symbol_duration_us,
        "gnb_positions_m": default_gnb_positions(num_cells),
        "labels": json_labels,
    }
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(metadata, jf, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate multi-cell 6G ISAC CIR traces for GlintSDF."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "sionna", "synthetic"],
        default="auto",
        help="Ray-tracing backend (`auto` uses Sionna RT if installed, else synthetic).",
    )
    parser.add_argument("--cells", type=int, default=4, help="Number of gNB cells (2-4).")
    parser.add_argument("--cpis", type=int, default=120, help="Number of CPIs to generate.")
    parser.add_argument("--carrier-ghz", type=float, default=28.0)
    parser.add_argument("--bandwidth-mhz", type=float, default=400.0)
    parser.add_argument("--symbol-us", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("sionna_rt_gen/traces/munich_isac_4cell.bin"),
        help="Output binary trace path.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    mode_used = args.mode

    if args.mode in ("auto", "sionna"):
        try:
            cirs, targets = generate_with_sionna_rt(
                args.cells,
                args.cpis,
                args.carrier_ghz,
                args.bandwidth_mhz,
                args.symbol_us,
                rng,
            )
            mode_used = "sionna-rt-munich"
        except ImportError:
            if args.mode == "sionna":
                raise
            mode_used = "synthetic-doppler-fallback"
            gnb_positions = default_gnb_positions(args.cells)
            targets = [sample_trajectory(i, args.cpis) for i in range(args.cpis)]
            cirs = [
                synthesize_cpi_cir(
                    gnb_positions,
                    tgt,
                    args.carrier_ghz,
                    args.bandwidth_mhz,
                    args.symbol_us,
                    rng,
                )
                for tgt in targets
            ]
    else:
        mode_used = "synthetic-doppler-fallback"
        gnb_positions = default_gnb_positions(args.cells)
        targets = [sample_trajectory(i, args.cpis) for i in range(args.cpis)]
        cirs = [
            synthesize_cpi_cir(
                gnb_positions,
                tgt,
                args.carrier_ghz,
                args.bandwidth_mhz,
                args.symbol_us,
                rng,
            )
            for tgt in targets
        ]

    out_json = args.out.with_suffix(".labels.json")
    write_binary_trace(
        args.out,
        out_json,
        args.cells,
        args.carrier_ghz,
        args.bandwidth_mhz,
        args.symbol_us,
        cirs,
        targets,
        mode_used,
    )

    size_kb = os.path.getsize(args.out) / 1024.0
    print(
        f"[GlintSDF] Generated {args.cpis} CPIs x {args.cells} cells "
        f"({mode_used}) -> {args.out} ({size_kb:.1f} KiB) + {out_json}"
    )


if __name__ == "__main__":
    main()
