#!/usr/bin/env python3
"""
GlintSDF v1.0.0 — 2D Micro-Doppler ConvNet Trainer & ONNX Exporter.

Extracts range-invariant, peak-normalized `16x16` local micro-Doppler patches around
every moving target (and hard-negative clutter peaks) from `TRACE_VERSION = 2` (or `v1`)
binary ISAC traces, trains a true 2D Convolutional Neural Network:

  Input: `micro_doppler_patch` [1, 1, 16, 16] (f32, peak-normalized [0, 1])
    -> Conv2d(1 -> 12, k=3x3, pad=1) -> ReLU -> MaxPool2d(2x2)   # [1, 12, 8, 8]
    -> Conv2d(12 -> 24, k=3x3, pad=1) -> ReLU -> MaxPool2d(2x2)  # [1, 24, 4, 4]
    -> Flatten(384) -> Gemm(384 -> 32) -> ReLU -> Gemm(32 -> 4)  # [1, 4] logits

Bit-for-bit aligned with `weft_sdf::extract_micro_doppler_patch`. Supports zero-shot
cross-scene evaluation (`--trace munich_v2.bin --test-trace etoile_v2.bin`) to verify
true micro-Doppler generalization across distinct urban geometries and overlapping speeds.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SPEED_OF_LIGHT_MPS = 299_792_458.0
NUM_DOPPLER_BINS = 32
NUM_RANGE_BINS = 64
MAX_TARGETS_PER_CPI = 4
PATCH_SIZE = 16
NUM_CLASSES = 4  # 0=Clutter, 1=Pedestrian, 2=Vehicle, 3=UAV
CLASS_NAMES = ["clutter", "pedestrian", "vehicle", "uav"]

DEFAULT_GNBS = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]


def extract_micro_doppler_patch(power_db: np.ndarray, peak_d: int, peak_r: int) -> np.ndarray:
    """Bit-for-bit match to `weft_sdf::extract_micro_doppler_patch`."""
    half = PATCH_SIZE // 2
    peak_db = float(power_db[peak_d % NUM_DOPPLER_BINS, min(max(peak_r, 0), NUM_RANGE_BINS - 1)])
    floor_db = peak_db - 45.0
    d_indices = (np.arange(PATCH_SIZE) - half + peak_d) % NUM_DOPPLER_BINS
    r_indices = np.clip(np.arange(PATCH_SIZE) - half + peak_r, 0, NUM_RANGE_BINS - 1)
    patch = power_db[np.ix_(d_indices, r_indices)]
    return np.clip((patch - floor_db) / 45.0, 0.0, 1.0).astype(np.float32)


def load_patch_dataset(trace_path: Path, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads a v1 or v2 binary GLINTSDF trace, runs CleaveSDF-equivalent static clutter
    subtraction + Hann-windowed slow-time Doppler FFT, and extracts `16x16` local
    micro-Doppler patches around each target peak + hard-negative clutter patches.
    """
    rng = np.random.default_rng(seed)
    X_patches = []
    y_labels = []

    with open(trace_path, "rb") as f:
        hdr = f.read(40)
        magic, ver, n_cells, n_cpis, n_r, n_d, fc_ghz, bw_mhz, tsym_us = struct.unpack(
            "<8s5I3f", hdr
        )
        assert magic == b"GLINTSDF", f"Invalid magic: {magic!r}"
        assert n_r == NUM_RANGE_BINS and n_d == NUM_DOPPLER_BINS

        lam = SPEED_OF_LIGHT_MPS / (fc_ghz * 1e9)
        range_res_m = SPEED_OF_LIGHT_MPS / (2.0 * bw_mhz * 1e6)
        vel_res_mps = lam / (2.0 * n_d * tsym_us * 1e-6)
        half_d = n_d // 2
        hann_d = np.hanning(n_d)[:, None].astype(np.float32)

        for _ in range(n_cpis):
            targets = []
            if ver == 2:
                _cpi_idx, n_tgt = struct.unpack("<2I", f.read(8))
                for slot in range(MAX_TARGETS_PER_CPI):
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
                power_db = 10.0 * np.log10(np.maximum(np.abs(rd) ** 2, 1e-12)).astype(np.float32)

                gx, gy = DEFAULT_GNBS[c % 4]
                if not targets:
                    # Extract 2 hard-negative clutter patches per clutter-only cell map
                    # (strongest non-DC noise peak + random background location).
                    masked = power_db.copy()
                    masked[half_d, :] = -140.0
                    masked[:, 0] = -140.0
                    flat_max = int(np.argmax(masked))
                    pd_max, pr_max = divmod(flat_max, n_r)
                    X_patches.append(extract_micro_doppler_patch(power_db, pd_max, pr_max))
                    y_labels.append(0)
                    rd_rand = int(rng.integers(1, n_d - 1))
                    rr_rand = int(rng.integers(4, n_r - 4))
                    X_patches.append(extract_micro_doppler_patch(power_db, rd_rand, rr_rand))
                    y_labels.append(0)
                else:
                    # Also sample 1 clutter patch from a background cell every 3rd CPI for class balance
                    if rng.random() < 0.28:
                        rd_bg = int(rng.integers(1, n_d - 1))
                        rr_bg = int(rng.integers(4, n_r - 4))
                        # Ensure background sample is far from all real targets
                        far = True
                        for _cls, px, py, vx, vy in targets:
                            r_m = math.hypot(px - gx, py - gy)
                            if abs(r_m / range_res_m - rr_bg) < 5.0:
                                far = False
                                break
                        if far:
                            X_patches.append(extract_micro_doppler_patch(power_db, rd_bg, rr_bg))
                            y_labels.append(0)

                    for cls_id, px, py, vx, vy in targets:
                        dx, dy = px - gx, py - gy
                        r_m = math.hypot(dx, dy)
                        r_est = int(round(r_m / range_res_m))
                        if r_est < 2 or r_est >= n_r - 2:
                            continue
                        v_rad = (dx * vx + dy * vy) / max(r_m, 1e-3)
                        d_est = int(round(half_d + v_rad / vel_res_mps)) % n_d
                        # Refine to local 3x3 peak (matches 2D CA-CFAR peak centering)
                        best_d, best_r, best_v = d_est, r_est, -1e9
                        for dd in (-1, 0, 1):
                            nd = (d_est + dd) % n_d
                            if nd == half_d:
                                continue
                            for dr in (-1, 0, 1):
                                nr = min(max(r_est + dr, 1), n_r - 1)
                                if power_db[nd, nr] > best_v:
                                    best_v = float(power_db[nd, nr])
                                    best_d, best_r = nd, nr

                        # Skip severely NLoS-occluded cells where target is buried below noise
                        med_floor = float(np.median(power_db))
                        if best_v - med_floor < 8.5:
                            continue

                        X_patches.append(extract_micro_doppler_patch(power_db, best_d, best_r))
                        y_labels.append(cls_id)

    X = np.stack(X_patches)[:, None, :, :].astype(np.float32)  # (N, 1, 16, 16)
    y = np.array(y_labels, dtype=np.int64)
    return X, y


# --- Vectorized Pure-NumPy 2D ConvNet Primitives (im2col + col2im + MaxPool2x2) ---

def im2col_3x3_pad1(x: np.ndarray) -> np.ndarray:
    """x: (N, C, H, W) -> cols: (N*H*W, C*9)."""
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    cols = np.empty((N, C, 3, 3, H, W), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            cols[:, :, ky, kx, :, :] = xp[:, :, ky : ky + H, kx : kx + W]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * H * W, C * 9)


def col2im_3x3_pad1(dcols: np.ndarray, shape: Tuple[int, int, int, int]) -> np.ndarray:
    N, C, H, W = shape
    cols = dcols.reshape(N, H, W, C, 3, 3).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((N, C, H + 2, W + 2), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            dxp[:, :, ky : ky + H, kx : kx + W] += cols[:, :, ky, kx, :, :]
    return dxp[:, :, 1 : H + 1, 1 : W + 1]


def conv2d_fwd(x: np.ndarray, W: np.ndarray, b: np.ndarray):
    N, C_in, H, W_in = x.shape
    C_out = W.shape[0]
    cols = im2col_3x3_pad1(x)
    w_mat = W.reshape(C_out, -1).T  # (C_in*9, C_out)
    out = (cols @ w_mat + b).reshape(N, H, W_in, C_out).transpose(0, 3, 1, 2)
    return out, cols


def conv2d_bwd(dout: np.ndarray, cols: np.ndarray, x_shape, W: np.ndarray):
    N, C_out, H, W_in = dout.shape
    dout_2d = dout.transpose(0, 2, 3, 1).reshape(N * H * W_in, C_out)
    dW = (dout_2d.T @ cols).reshape(W.shape)
    db = dout_2d.sum(axis=0)
    dcols = dout_2d @ W.reshape(C_out, -1)
    dx = col2im_3x3_pad1(dcols, x_shape)
    return dx, dW, db


def maxpool2x2_fwd(x: np.ndarray):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // 2, W // 2, 4)
    idx = xr.argmax(axis=-1)
    out = xr.max(axis=-1)
    return out, idx


def maxpool2x2_bwd(dout: np.ndarray, idx: np.ndarray):
    N, C, H2, W2 = dout.shape
    dxr = np.zeros((N, C, H2, W2, 4), dtype=np.float32)
    np.put_along_axis(dxr, idx[..., None], dout[..., None], axis=-1)
    return dxr.reshape(N, C, H2, W2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H2 * 2, W2 * 2)


def forward_cnn(x: np.ndarray, params):
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    c1, cols1 = conv2d_fwd(x, W1, b1)
    r1 = np.maximum(c1, 0.0)
    p1, idx1 = maxpool2x2_fwd(r1)

    c2, cols2 = conv2d_fwd(p1, W2, b2)
    r2 = np.maximum(c2, 0.0)
    p2, idx2 = maxpool2x2_fwd(r2)

    flat = p2.reshape(x.shape[0], -1)  # (N, 384)
    z3 = flat @ W3 + b3
    a3 = np.maximum(z3, 0.0)
    logits = a3 @ W4 + b4
    cache = (x.shape, cols1, c1, p1.shape, idx1, cols2, c2, idx2, flat, z3, a3)
    return logits, cache


def train_microdoppler_cnn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 90,
    batch_size: int = 96,
    lr: float = 3.5e-3,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)

    # Kaiming He initialization
    W1 = rng.normal(0.0, math.sqrt(2.0 / 9.0), size=(12, 1, 3, 3)).astype(np.float32)
    b1 = np.zeros(12, dtype=np.float32)
    W2 = rng.normal(0.0, math.sqrt(2.0 / (12 * 9)), size=(24, 12, 3, 3)).astype(np.float32)
    b2 = np.zeros(24, dtype=np.float32)
    W3 = rng.normal(0.0, math.sqrt(2.0 / 384), size=(384, 32)).astype(np.float32)
    b3 = np.zeros(32, dtype=np.float32)
    W4 = rng.normal(0.0, math.sqrt(2.0 / 32), size=(32, NUM_CLASSES)).astype(np.float32)
    b4 = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3, W4, b4]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 3e-4

    counts = np.bincount(y_tr, minlength=NUM_CLASSES).astype(np.float32)
    cls_w = (counts.sum() / (NUM_CLASSES * np.maximum(counts, 1.0))).astype(np.float32)

    best_val_acc = -1.0
    best_params = [p.copy() for p in params]
    step = 0
    N = len(X_tr)

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = len(idx)

            # Mild data augmentation: random +/-1 Doppler/range jitter + tiny noise
            if rng.random() < 0.5:
                shift_d = int(rng.integers(-1, 2))
                xb = np.roll(xb, shift_d, axis=2)
            xb = np.clip(xb + rng.normal(0.0, 0.015, size=xb.shape).astype(np.float32), 0.0, 1.0)

            logits, cache = forward_cnn(xb, params)
            (x_shape, cols1, c1, p1_shape, idx1, cols2, c2, idx2, flat, z3, a3) = cache

            ls = logits - logits.max(axis=1, keepdims=True)
            ex = np.exp(ls)
            probs = ex / ex.sum(axis=1, keepdims=True)
            y_oh = np.eye(NUM_CLASSES, dtype=np.float32)[yb]
            sw = cls_w[yb][:, None] / bs
            dlogits = (probs - y_oh) * sw

            dW4 = a3.T @ dlogits + wd * params[6]
            db4 = dlogits.sum(axis=0)
            da3 = dlogits @ params[6].T
            dz3 = da3 * (z3 > 0.0)
            dW3 = flat.T @ dz3 + wd * params[4]
            db3 = dz3.sum(axis=0)

            dp2 = (dz3 @ params[4].T).reshape(bs, 24, 4, 4)
            dr2 = maxpool2x2_bwd(dp2, idx2)
            dc2 = dr2 * (c2 > 0.0)
            dp1, dW2, db2 = conv2d_bwd(dc2, cols2, p1_shape, params[2])
            dW2 += wd * params[2]

            dr1 = maxpool2x2_bwd(dp1, idx1)
            dc1 = dr1 * (c1 > 0.0)
            _dx, dW1, db1 = conv2d_bwd(dc1, cols1, x_shape, params[0])
            dW1 += wd * params[0]

            grads = [dW1, db1, dW2, db2, dW3, db3, dW4, db4]
            step += 1
            lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * epoch / epochs)))
            lr_t = max(lr_t, 2e-4)
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1.0 - beta1) * g
                v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                mh = m[i] / (1.0 - beta1**step)
                vh = v[i] / (1.0 - beta2**step)
                p -= lr_t * mh / (np.sqrt(vh) + eps)

        if epoch % 5 == 0 or epoch == epochs:
            val_logits, _ = forward_cnn(X_val, params)
            val_acc = float((val_logits.argmax(axis=1) == y_val).mean())
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]

    tr_logits, _ = forward_cnn(X_tr, best_params)
    tr_acc = float((tr_logits.argmax(axis=1) == y_tr).mean())
    return best_params, tr_acc, best_val_acc


def export_onnx(params, out_path: Path) -> None:
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inp = helper.make_tensor_value_info(
        "micro_doppler_patch", TensorProto.FLOAT, ["batch", 1, PATCH_SIZE, PATCH_SIZE]
    )
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", NUM_CLASSES])

    inits = [
        numpy_helper.from_array(W1.astype(np.float32), name="W1"),
        numpy_helper.from_array(b1.astype(np.float32), name="b1"),
        numpy_helper.from_array(W2.astype(np.float32), name="W2"),
        numpy_helper.from_array(b2.astype(np.float32), name="b2"),
        numpy_helper.from_array(W3.T.astype(np.float32), name="W3"),
        numpy_helper.from_array(b3.astype(np.float32), name="b3"),
        numpy_helper.from_array(W4.T.astype(np.float32), name="W4"),
        numpy_helper.from_array(b4.astype(np.float32), name="b4"),
    ]

    nodes = [
        helper.make_node(
            "Conv", ["micro_doppler_patch", "W1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node(
            "Conv", ["p1", "W2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p2"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W3", "b3"], ["z3"], transB=1),
        helper.make_node("Relu", ["z3"], ["a3"]),
        helper.make_node("Gemm", ["a3", "W4", "b4"], ["logits"], transB=1),
    ]

    graph = helper.make_graph(
        nodes,
        "GlintSDFMicroDoppler2DCNN",
        [inp],
        [out],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def evaluate_ort(model_path: Path, X: np.ndarray, y: np.ndarray):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for i in range(len(X)):
        pred = int(
            sess.run(["logits"], {"micro_doppler_patch": X[i : i + 1]})[0].argmax()
        )
        conf[int(y[i]), pred] += 1

    acc = float(np.trace(conf) / max(1, conf.sum()))
    per_class = {}
    for c in range(NUM_CLASSES):
        tp = int(conf[c, c])
        fp = int(conf[:, c].sum() - tp)
        fn = int(conf[c, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        per_class[CLASS_NAMES[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(conf[c, :].sum()),
        }
    return acc, conf, per_class


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & export GlintSDF v1.0.0 16x16 2D Micro-Doppler CNN ONNX."
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("sionna_rt_gen/traces/munich_v2_4cell.bin"),
    )
    parser.add_argument(
        "--test-trace",
        type=Path,
        default=None,
        help="Optional unseen scene trace (e.g., etoile_v2_4cell.bin) for zero-shot cross-scene eval.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("sionna_rt_gen/models/micro_doppler_cnn_16x16.onnx"),
    )
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()

    X, y = load_patch_dataset(args.trace, seed=42)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    split = int(0.8 * len(X))
    X_tr, y_tr = X[perm[:split]], y[perm[:split]]
    X_val, y_val = X[perm[split:]], y[perm[split:]]

    params, tr_acc, _val_acc = train_microdoppler_cnn(
        X_tr, y_tr, X_val, y_val, epochs=args.epochs
    )
    export_onnx(params, args.out)

    val_acc, val_conf, val_per_class = evaluate_ort(args.out, X_val, y_val)
    size_kb = args.out.stat().st_size / 1024.0

    report = {
        "model": "GlintSDFMicroDoppler2DCNN",
        "input_shape": [1, 1, PATCH_SIZE, PATCH_SIZE],
        "model_size_kib": round(size_kb, 2),
        "train_patches": int(len(X_tr)),
        "val_patches": int(len(X_val)),
        "train_acc": round(tr_acc, 4),
        "val_acc_ort": round(val_acc, 4),
        "val_confusion_matrix": val_conf.tolist(),
        "val_per_class": val_per_class,
    }

    print(
        f"[GlintSDF] Exported 2D Micro-Doppler CNN ({size_kb:.1f} KiB) -> {args.out}\n"
        f"  Munich Patches: total={len(X)} (train={len(X_tr)}, val={len(X_val)})\n"
        f"  Train Acc: {tr_acc*100:.2f}% | In-Scene Held-Out Val Acc (ORT): {val_acc*100:.2f}%\n"
        f"  Per-class Val F1: {json.dumps(val_per_class)}"
    )

    if args.test_trace is not None and args.test_trace.exists():
        X_test, y_test = load_patch_dataset(args.test_trace, seed=99)
        cross_acc, cross_conf, cross_per_class = evaluate_ort(args.out, X_test, y_test)
        report["cross_scene_trace"] = str(args.test_trace)
        report["cross_scene_patches"] = int(len(X_test))
        report["cross_scene_acc_ort"] = round(cross_acc, 4)
        report["cross_scene_confusion_matrix"] = cross_conf.tolist()
        report["cross_scene_per_class"] = cross_per_class
        print(
            f"  Cross-Scene Generalization ({args.test_trace.name}, N={len(X_test)}): "
            f"Acc={cross_acc*100:.2f}%\n"
            f"  Cross-Scene Per-class F1: {json.dumps(cross_per_class)}"
        )

    if args.metrics_out:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
