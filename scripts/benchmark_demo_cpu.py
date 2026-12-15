"""Benchmark local FocusLens video preprocessing and model inference on Validation clips."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .demo_inference import DEFAULT_CHECKPOINT, load_model, predict_video
from .smoke_preprocess import sample_rows


def benchmark(root, manifest, checkpoint, per_class):
    rows = [row for row in sample_rows(manifest, per_class) if row["split"] == "Validation"]
    started = perf_counter()
    model, candidate = load_model(checkpoint)
    load_ms = 1000 * (perf_counter() - started)
    samples = []
    # Warm up once on the same path before measuring the sample.
    predict_video(root / rows[0]["video_path"], model)
    for row in rows:
        result = predict_video(root / row["video_path"], model)
        samples.append({"clip_id": row["clip_id"], "engagement": int(int(row["engagement"]) >= 2), **result})
    successes = [sample for sample in samples if sample["status"] == "cached"]
    if not successes:
        raise RuntimeError("None of the benchmark clips produced a prediction.")
    for sample in successes:
        sample["analysis_ms"] = sample["preprocessing_ms"] + sample["inference_ms"]
    timing = {
        key: {f"p{percentile}": round(float(np.percentile([s[key] for s in successes], percentile)), 2)
              for percentile in (50, 95)}
        for key in ("preprocessing_ms", "inference_ms", "analysis_ms")
    }
    return {"split": "Validation", "device": "CPU", "processor": platform.processor(),
            "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
            "candidate": candidate, "checkpoint_load_ms": round(load_ms, 2),
            "checkpoint_size_bytes": checkpoint.stat().st_size,
            "sampled_clips": len(samples), "predictions_produced": len(successes),
            "timing_ms": timing, "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/manifest.csv"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=3)
    args = parser.parse_args()
    if args.per_class < 1 or args.output.exists():
        parser.error("Choose a positive sample count and a new output path.")
    report = benchmark(args.root, args.manifest, args.checkpoint, args.per_class)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
        target.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
