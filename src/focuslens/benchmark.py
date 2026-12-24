"""Bandingkan run: metrik, waktu training, parameter, ukuran, dan kecepatan inferensi CPU.

python -m focuslens.benchmark --runs runs/B0 runs/E1 runs/E2 runs/E3
Output: reports/results/comparison.{json,md}
"""
import argparse
import io
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from focuslens.inference import FRAMES, load_model
from focuslens.landmarks import FaceDescriber
from focuslens.models import FusionNet, count_params
from focuslens.preprocess import DETECTOR, FaceCropper


def median_ms(fn, reps: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def detector_ms(manifest: Path, root: Path, reps: int) -> tuple[float, float]:
    """Waktu BlazeFace dan Face Landmarker per frame."""
    path = root / pd.read_csv(manifest).query("split == 'Test'")["path"].iloc[0]
    ok, bgr = cv2.VideoCapture(str(path)).read()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else np.zeros((480, 640, 3), np.uint8)
    cropper = FaceCropper(DETECTOR)
    faces = cropper.detect(rgb)
    box = faces[0]["box"] if faces else (200, 120, 240, 240)
    describe = FaceDescriber()
    return median_ms(lambda: cropper.detect(rgb), reps), median_ms(lambda: describe(rgb, box), reps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    ap.add_argument("--results", type=Path, default=Path("reports/results"))
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()

    det, landmark = detector_ms(args.manifest, args.root, args.reps)
    rows = []
    for run in args.runs:
        model, cfg = load_model(run / "best.pt")
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        x = torch.zeros(1, FRAMES, 3, 112, 112)
        with torch.inference_mode():
            extra = (torch.zeros(1, FusionNet.BEHAVIOR),) if cfg.get("behavior") else ()
            model_ms = median_ms(lambda: model(x, *extra), args.reps)
        total, trainable = count_params(model)
        summary = json.loads((run / "summary.json").read_text())
        test = args.results / run.name / "Test" / "metrics.json"
        test = json.loads(test.read_text()) if test.exists() else {}
        rows.append({
            "exp": cfg["exp"], "backbone": cfg["backbone"], "temporal": cfg["temporal"],
            "class_weight": cfg["class_weight"], "augment": cfg["augment"],
            "val_macro_f1": summary["best_val_macro_f1"], "test_macro_f1": test.get("macro_f1"),
            "test_accuracy": test.get("accuracy"), "best_epoch": summary["best_epoch"],
            "epochs_run": summary["epochs_run"], "train_minutes": summary["train_seconds"] / 60,
            "train_device": cfg["device"], "params_total": total, "params_trainable": trainable,
            "size_mb": buf.getbuffer().nbytes / 2**20, "cpu_ms_per_clip": model_ms,
            # kasus terburuk: model dijalankan di setiap frame kamera
            "fps_worst_case": 1000 / (det + model_ms + (landmark if cfg.get("behavior") else 0)),
        })
        print(f"{cfg['exp']}: {model_ms:.1f} ms/klip, {total:,} param", flush=True)

    meta = {"cpu": platform.processor(), "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
            "detector_ms_per_frame": det, "landmarker_ms_per_frame": landmark, "fps_detector_only": 1000 / det}
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "comparison.json").write_text(json.dumps({"meta": meta, "runs": rows}, indent=2))
    table = pd.DataFrame(rows).round(4)
    md_table = "\n".join(["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
                         + ["| " + " | ".join(map(str, r)) + " |" for r in table.itertuples(index=False)])
    md = (f"# Perbandingan model\n\nCPU: {meta['cpu']}, {meta['torch_threads']} thread, PyTorch {meta['torch']}. "
          f"BlazeFace: {det:.1f} ms/frame, Face Landmarker: {landmark:.1f} ms/frame (hanya E6). "
          f"Waktu model: median {args.reps} kali, satu klip {FRAMES} frame.\n\n" + md_table + "\n")
    (args.results / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
