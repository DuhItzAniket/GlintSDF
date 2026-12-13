#!/usr/bin/env python3
"""
Python SDF Microservice Baseline (`queue.Queue` + NumPy 2D FFT + ONNX Runtime)
for head-to-head comparison against GlintSDF in IEEE TWC / ACM CoNEXT evaluation.

Supports both multi-cell scaling (`--cells 1,2,4,8,16`) and sustained RSS +
windowed P99 latency stability stress testing (`--stress-secs 15`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import struct
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort

NUM_DOPPLER_BINS = 32
NUM_RANGE_BINS = 64


def current_rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            rss_pages = int(f.read().split()[1])
        return (rss_pages * 4096.0) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def percentile_stats_us(samples_ns: List[int]) -> dict:
    if not samples_ns:
        return {"p50_us": 0.0, "p99_us": 0.0, "p999_us": 0.0, "mean_us": 0.0}
    arr = np.array(samples_ns, dtype=np.float64) / 1_000.0
    return {
        "p50_us": float(np.percentile(arr, 50)),
        "p99_us": float(np.percentile(arr, 99)),
        "p999_us": float(np.percentile(arr, 99.9)),
        "mean_us": float(arr.mean()),
    }


def load_trace(path: Path):
    with open(path, "rb") as f:
        magic, _ver, n_cells, n_cpis, n_r, n_d, fc, bw, tsym = struct.unpack("<8s5I3f", f.read(40))
        assert magic == b"GLINTSDF"
        echoes = []
        labels = []
        for _ in range(n_cpis):
            cpi_idx, cls_id, px, py, vx, vy, r_o, v_r = struct.unpack("<IB3x6f", f.read(32))
            labels.append((cpi_idx, cls_id, px, py, vx, vy, r_o, v_r))
            cpi_cells = []
            for _c in range(n_cells):
                raw = np.frombuffer(f.read(n_d * n_r * 8), dtype="<f4").reshape(n_d, n_r, 2)
                cpi_cells.append(raw[..., 0] + 1j * raw[..., 1])
            echoes.append(cpi_cells)
    return n_cells, n_cpis, echoes, labels


def run_python_sdf(trace_path: Path, onnx_path: Path, num_cells: int, comm_per_sensing: int, pace_us: int) -> dict:
    _src_cells, n_cpis, echoes, labels = load_trace(trace_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    hann_d = np.hanning(NUM_DOPPLER_BINS)[:, None].astype(np.float32)

    q: queue.Queue = queue.Queue(maxsize=4096)
    done = threading.Event()

    e2e_ns: List[int] = []
    cleave_ns: List[int] = []
    weft_ns: List[int] = []
    emit_ns: List[int] = []
    alerts_count = 0

    def worker():
        nonlocal alerts_count
        cpi_bufs = [[] for _ in range(num_cells)]
        while True:
            try:
                item = q.get(timeout=0.005)
            except queue.Empty:
                if done.is_set():
                    break
                continue
            kind, cid, t_ingress, payload = item
            if kind == 1:
                cpi_bufs[cid].append(payload)
                if len(cpi_bufs[cid]) == NUM_DOPPLER_BINS:
                    mat = np.stack(cpi_bufs[cid], axis=0)
                    cpi_bufs[cid].clear()
                    mat = mat - mat.mean(axis=0, keepdims=True)
                    rd = np.fft.fftshift(np.fft.fft(mat * hann_d, axis=0) / NUM_DOPPLER_BINS, axes=0)
                    pwr_db = 10.0 * np.log10(np.maximum(np.abs(rd) ** 2, 1e-12))
                    t_cleave = time.perf_counter_ns()

                    norm = np.clip((pwr_db + 120.0) / 120.0, 0.0, 1.0).astype(np.float32)
                    logits = sess.run(["logits"], {"range_doppler": norm[None, None, :, :]})[0]
                    cls_pred = int(logits.argmax(axis=1)[0])
                    t_infer = time.perf_counter_ns()

                    if cls_pred != 0:
                        t_emit = time.perf_counter_ns()
                        alerts_count += 1
                        e2e_ns.append(max(1, t_emit - t_ingress))
                        cleave_ns.append(max(1, t_cleave - t_ingress))
                        weft_ns.append(max(1, t_infer - t_cleave))
                        emit_ns.append(max(1, t_emit - t_infer))

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    comm_payload = b"\xAB" * 64
    pace_s = pace_us * 1e-6
    for cpi in range(n_cpis):
        for sym in range(NUM_DOPPLER_BINS):
            for c in range(num_cells):
                src_c = c % len(echoes[cpi])
                for _ in range(comm_per_sensing):
                    q.put((0, c, time.perf_counter_ns(), comm_payload))
                q.put((1, c, time.perf_counter_ns(), echoes[cpi][src_c][sym]))
            if pace_s > 0:
                time.sleep(pace_s)

    done.set()
    t.join()

    expected_pos = sum(1 for lbl in labels if lbl[1] != 0)
    tp = min(alerts_count, expected_pos)
    fp = max(0, alerts_count - expected_pos)
    fn = max(0, expected_pos - alerts_count)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    return {
        "system": "PythonSDF (Queue+NumPy+ORT)",
        "inference_backend": "python-onnxruntime",
        "num_cells": num_cells,
        "cpis_per_cell": n_cpis,
        "alerts_emitted": alerts_count,
        "e2e": percentile_stats_us(e2e_ns),
        "stage_cleave": percentile_stats_us(cleave_ns),
        "stage_weft": percentile_stats_us(weft_ns),
        "stage_emit": percentile_stats_us(emit_ns),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def run_python_stress(trace_path: Path, onnx_path: Path, num_cells: int, duration_secs: int, comm_per_sensing: int, pace_us: int) -> list:
    _src_cells, n_cpis, echoes, _labels = load_trace(trace_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    hann_d = np.hanning(NUM_DOPPLER_BINS)[:, None].astype(np.float32)

    q: queue.Queue = queue.Queue(maxsize=4096)
    done = threading.Event()
    lock = threading.Lock()
    win_e2e: List[int] = []

    def worker():
        cpi_bufs = [[] for _ in range(num_cells)]
        while True:
            try:
                item = q.get(timeout=0.005)
            except queue.Empty:
                if done.is_set():
                    break
                continue
            kind, cid, t_ingress, payload = item
            if kind == 1:
                cpi_bufs[cid].append(payload)
                if len(cpi_bufs[cid]) == NUM_DOPPLER_BINS:
                    mat = np.stack(cpi_bufs[cid], axis=0)
                    cpi_bufs[cid].clear()
                    mat = mat - mat.mean(axis=0, keepdims=True)
                    rd = np.fft.fftshift(np.fft.fft(mat * hann_d, axis=0) / NUM_DOPPLER_BINS, axes=0)
                    pwr_db = 10.0 * np.log10(np.maximum(np.abs(rd) ** 2, 1e-12))
                    norm = np.clip((pwr_db + 120.0) / 120.0, 0.0, 1.0).astype(np.float32)
                    logits = sess.run(["logits"], {"range_doppler": norm[None, None, :, :]})[0]
                    if int(logits.argmax(axis=1)[0]) != 0:
                        lat = max(1, time.perf_counter_ns() - t_ingress)
                        with lock:
                            win_e2e.append(lat)

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    samples = []
    start = time.monotonic()
    next_s = 1
    cpi_idx = 0
    comm_payload = b"\xAB" * 64
    pace_s = pace_us * 1e-6

    while time.monotonic() - start < duration_secs:
        src_cpi = cpi_idx % n_cpis
        for sym in range(NUM_DOPPLER_BINS):
            for c in range(num_cells):
                src_c = c % len(echoes[src_cpi])
                for _ in range(comm_per_sensing):
                    q.put((0, c, time.perf_counter_ns(), comm_payload))
                q.put((1, c, time.perf_counter_ns(), echoes[src_cpi][src_c][sym]))
            if pace_s > 0:
                time.sleep(pace_s)
        cpi_idx += 1

        elapsed = int(time.monotonic() - start)
        if elapsed >= next_s:
            with lock:
                batch = list(win_e2e)
                win_e2e.clear()
            st = percentile_stats_us(batch)
            samples.append(
                {
                    "system": "PythonSDF (Queue+NumPy+ORT)",
                    "elapsed_s": next_s,
                    "rss_mb": round(current_rss_mb(), 2),
                    "alerts_in_window": len(batch),
                    "p50_us": round(st["p50_us"], 2),
                    "p99_us": round(st["p99_us"], 2),
                    "gc_collections": sum(gc.get_count()),
                }
            )
            next_s = elapsed + 1

    done.set()
    t.join()
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", default="1,2,4")
    parser.add_argument("--trace", type=Path, default=Path("sionna_rt_gen/traces/munich_sionna_4cell.bin"))
    parser.add_argument("--onnx-model", type=Path, default=Path("sionna_rt_gen/models/range_doppler_cnn.onnx"))
    parser.add_argument("--comm-per-sensing", type=int, default=4)
    parser.add_argument("--pace-us", type=int, default=30)
    parser.add_argument("--stress-secs", type=int, default=0)
    parser.add_argument("--stress-cells", type=int, default=4)
    parser.add_argument("--json-out", type=Path, default=Path("/tmp/python_baseline_results.json"))
    parser.add_argument("--stress-json-out", type=Path, default=Path("/tmp/python_stability.json"))
    args = parser.parse_args()

    if args.stress_secs > 0:
        samples = run_python_stress(
            args.trace, args.onnx_model, args.stress_cells, args.stress_secs, args.comm_per_sensing, args.pace_us
        )
        args.stress_json_out.write_text(json.dumps(samples, indent=2), encoding="utf-8")
        print(f"Saved Python stability stress series ({len(samples)}s) to {args.stress_json_out}")
        return

    cell_counts = [int(x.strip()) for x in args.cells.split(",") if x.strip()]
    results = []
    print(f"{'System':<28} {'Cells':>5} {'Alerts':>6} {'E2E P50':>9} {'E2E P99':>9} {'E2E P99.9':>9} {'Cleave50':>9} {'Weft50':>9}")
    print("-" * 96)
    for c in cell_counts:
        r = run_python_sdf(args.trace, args.onnx_model, c, args.comm_per_sensing, args.pace_us)
        results.append(r)
        print(
            f"{r['system']:<28} {r['num_cells']:>5} {r['alerts_emitted']:>6} "
            f"{r['e2e']['p50_us']:>7.1f}us {r['e2e']['p99_us']:>7.1f}us {r['e2e']['p999_us']:>7.1f}us "
            f"{r['stage_cleave']['p50_us']:>7.1f}us {r['stage_weft']['p50_us']:>7.1f}us"
        )

    args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Python baseline JSON to {args.json_out}")


if __name__ == "__main__":
    main()
