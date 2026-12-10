#!/usr/bin/env python3
"""
Train a compact 2D Range-Doppler Neural Classifier on GlintSDF binary CIR traces
and export a standard ONNX (opset 17) model (`[1, 1, 32, 64] -> [1, 4]` logits)
for real-time execution in `weft-sdf` (`OrtInferenceEngine` via `ort`).

Uses pure NumPy + `onnx` (no heavy GPU dependency required for CPU CI), while
preserving the exact input/output tensor contract used by the Colab+ PyTorch CNN.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

NUM_DOPPLER_BINS = 32
NUM_RANGE_BINS = 64
NUM_CLASSES = 4  # 0=Clutter, 1=Pedestrian, 2=Vehicle, 3=UAV


def load_rd_dataset(trace_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Loads binary GLINTSDF trace and computes normalized 2D Range-Doppler maps."""
    with open(trace_path, "rb") as f:
        hdr = f.read(40)
        magic, _ver, n_cells, n_cpis, n_r, n_d, _fc, _bw, _tsym = struct.unpack("<8s5I3f", hdr)
        assert magic == b"GLINTSDF", f"Invalid magic: {magic!r}"
        assert n_r == NUM_RANGE_BINS and n_d == NUM_DOPPLER_BINS

        hann_d = np.hanning(n_d)[:, None].astype(np.float32)
        X_list = []
        y_list = []

        for _ in range(n_cpis):
            _cpi_idx, cls_id, *_ = struct.unpack("<IB3x6f", f.read(32))
            for _c in range(n_cells):
                raw = np.frombuffer(f.read(n_d * n_r * 8), dtype="<f4").reshape(n_d, n_r, 2)
                cir = raw[..., 0] + 1j * raw[..., 1]
                # Static urban clutter subtraction (matches CleaveSDF)
                cir = cir - cir.mean(axis=0, keepdims=True)
                rd = np.fft.fftshift(np.fft.fft(cir * hann_d, axis=0) / n_d, axes=0)
                pwr_db = 10.0 * np.log10(np.maximum(np.abs(rd) ** 2, 1e-12))
                norm = np.clip((pwr_db + 120.0) / 120.0, 0.0, 1.0).astype(np.float32)
                X_list.append(norm)
                y_list.append(cls_id)

    return np.stack(X_list), np.array(y_list, dtype=np.int64)


def train_mlp_numpy(
    X: np.ndarray,
    y: np.ndarray,
    hidden_dim: int = 48,
    epochs: int = 250,
    lr: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Trains a 2-layer ReLU neural network on flattened 32x64 Range-Doppler maps
    using AdamW-like momentum SGD with L2 regularization.
    """
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    X_flat = X.reshape(N, -1).astype(np.float32)
    D = X_flat.shape[1]

    # Standardize features per dataset (baked into W1/b1 on export or learned directly)
    W1 = (rng.normal(0.0, np.sqrt(2.0 / D), size=(D, hidden_dim))).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = (rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, NUM_CLASSES))).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, dtype=np.float32)

    Y_onehot = np.eye(NUM_CLASSES, dtype=np.float32)[y]

    # Adam state
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    wd = 1e-4

    for epoch in range(1, epochs + 1):
        z1 = X_flat @ W1 + b1
        h1 = np.maximum(z1, 0.0)
        logits = h1 @ W2 + b2
        logits_shift = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(logits_shift)
        probs = exps / exps.sum(axis=1, keepdims=True)

        dlogits = (probs - Y_onehot) / N
        dW2 = h1.T @ dlogits + wd * W2
        db2 = dlogits.sum(axis=0)
        dh1 = dlogits @ W2.T
        dz1 = dh1 * (z1 > 0.0)
        dW1 = X_flat.T @ dz1 + wd * W1
        db1 = dz1.sum(axis=0)

        grads = [dW1, db1, dW2, db2]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            m_hat = m[i] / (1.0 - beta1**epoch)
            v_hat = v[i] / (1.0 - beta2**epoch)
            p -= (lr * 0.05) * m_hat / (np.sqrt(v_hat) + eps)

    preds = (np.maximum(X_flat @ W1 + b1, 0.0) @ W2 + b2).argmax(axis=1)
    acc = float((preds == y).mean())
    return W1, b1, W2, b2, acc


def export_onnx(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inp = helper.make_tensor_value_info(
        "range_doppler", TensorProto.FLOAT, [1, 1, NUM_DOPPLER_BINS, NUM_RANGE_BINS]
    )
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, NUM_CLASSES])

    # Gemm computes Y = A * B^T + C when transB=1
    w1_init = numpy_helper.from_array(W1.T.astype(np.float32), name="W1")
    b1_init = numpy_helper.from_array(b1.astype(np.float32), name="b1")
    w2_init = numpy_helper.from_array(W2.T.astype(np.float32), name="W2")
    b2_init = numpy_helper.from_array(b2.astype(np.float32), name="b2")

    nodes = [
        helper.make_node("Flatten", ["range_doppler"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W1", "b1"], ["fc1"], transB=1),
        helper.make_node("Relu", ["fc1"], ["h1"]),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["logits"], transB=1),
    ]

    graph = helper.make_graph(
        nodes,
        "GlintSDFRangeDopplerNet",
        [inp],
        [out],
        initializer=[w1_init, b1_init, w2_init, b2_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export GlintSDF Range-Doppler ONNX model.")
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("sionna_rt_gen/traces/munich_isac_4cell.bin"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("sionna_rt_gen/models/range_doppler_cnn.onnx"),
    )
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    X, y = load_rd_dataset(args.trace)
    W1, b1, W2, b2, acc = train_mlp_numpy(X, y, hidden_dim=args.hidden, epochs=args.epochs)
    export_onnx(W1, b1, W2, b2, args.out)

    # Verify with onnxruntime immediately
    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    correct = 0
    for i in range(len(X)):
        sample = X[i : i + 1, None, :, :]
        logits = sess.run(["logits"], {"range_doppler": sample})[0]
        if int(logits.argmax(axis=1)[0]) == int(y[i]):
            correct += 1
    ort_acc = correct / len(X)
    print(
        f"[GlintSDF] Trained Range-Doppler ONNX model ({len(X)} maps) -> {args.out} "
        f"(train_acc={acc*100:.1f}%, ort_verified_acc={ort_acc*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
