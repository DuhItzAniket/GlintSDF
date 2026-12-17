#!/usr/bin/env python3
"""
Runs an automated RF SNR Sensitivity Ablation (-5, 0, 5, 10, 15, 20, 25 dB)
measuring multi-target OSPA, MOTA, MOTP, Hungarian F1, and Fused Track Class
Accuracy for both GlintSDF (2D CA-CFAR) and GlintSDF (ORT 16x16 Micro-Doppler CNN).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SNRS = [-5, 0, 5, 10, 15, 20, 25]
TRACE_DIR = Path("/tmp/glint_snr_traces")
MODEL_PATH = Path("sionna_rt_gen/models/micro_doppler_cnn_16x16.onnx")
ORT_DYLIB = "/opt/pyenv/versions/3.12.16/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0"


def main() -> None:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if Path(ORT_DYLIB).exists():
        env["ORT_DYLIB_PATH"] = ORT_DYLIB

    rows = []
    for snr in SNRS:
        trace_path = TRACE_DIR / f"munich_v2_snr_{snr}.bin"
        subprocess.run(
            [
                "python3",
                "sionna_rt_gen/generate_isac_scene.py",
                "--mode",
                "synthetic",
                "--scene",
                "munich",
                "--cells",
                "4",
                "--cpis",
                "120",
                "--snr-db",
                str(snr),
                "--seed",
                str(100 + snr + 10),
                "--out",
                str(trace_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        cfar_json = TRACE_DIR / f"cfar_{snr}.json"
        ort_json = TRACE_DIR / f"ort_{snr}.json"

        subprocess.run(
            [
                "./target/release/glint-bench",
                "--cells",
                "4",
                "--trace",
                str(trace_path),
                "--pace-us",
                "25",
                "--skip-mutex",
                "--json-out",
                str(cfar_json),
            ],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "./target/release/glint-bench",
                "--cells",
                "4",
                "--trace",
                str(trace_path),
                "--onnx-model",
                str(MODEL_PATH),
                "--pace-us",
                "25",
                "--skip-mutex",
                "--json-out",
                str(ort_json),
            ],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )

        cfar_r = json.loads(cfar_json.read_text())[0]
        ort_r = json.loads(ort_json.read_text())[0]
        rows.append({"snr_db": snr, "cfar": cfar_r, "ort": ort_r})
        print(
            f"SNR={snr:+3d} dB | ORT: F1={ort_r['f1']:.3f} OSPA={ort_r['ospa_m']:.2f}m "
            f"MOTA={ort_r['mota']:.3f} ClsAcc={ort_r['class_accuracy']:.3f} | "
            f"CFAR: F1={cfar_r['f1']:.3f} OSPA={cfar_r['ospa_m']:.2f}m ClsAcc={cfar_r['class_accuracy']:.3f}"
        )

    out_path = Path("benchmarks/snr_ablation_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\n[GlintSDF] Saved SNR ablation results -> {out_path}")


if __name__ == "__main__":
    main()
