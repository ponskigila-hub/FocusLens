"""Measure M2 sensitivity to brightness, blur and low resolution on the same Validation clips."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms.functional import gaussian_blur

from .train_b0 import ClipDataset
from .train_mobilenet import MobileNetClipClassifier

# Each condition is applied identically to all 16 frames of every clip; inputs are float in [0, 1].
CONDITIONS = {
    "clean": ("none", None),
    "brightness_0.6": ("brightness", 0.6), "brightness_0.8": ("brightness", 0.8),
    "brightness_1.2": ("brightness", 1.2), "brightness_1.4": ("brightness", 1.4),
    "blur_sigma_1": ("blur", 1.0), "blur_sigma_2": ("blur", 2.0),
    "resolution_56px": ("resolution", 56), "resolution_28px": ("resolution", 28),
}


def perturb(clips, kind, value):
    if kind == "none":
        return clips
    batch, frames = clips.shape[:2]
    flat = clips.flatten(0, 1)
    if kind == "brightness":
        flat = (flat * value).clamp(0, 1)
    elif kind == "blur":
        size = 2 * int(3 * value) + 1
        flat = gaussian_blur(flat, [size, size], [value, value])
    elif kind == "resolution":
        # Simulates a small, distant face upscaled to the model input, as in classroom mode.
        side = flat.shape[-1]
        flat = F.interpolate(F.interpolate(flat, size=value, mode="area"), size=side,
                             mode="bilinear", align_corners=False).clamp(0, 1)
    else:
        raise ValueError(f"Unknown perturbation {kind}")
    return flat.reshape(batch, frames, *flat.shape[1:])


def summarize(matrix, changed, total):
    tp = matrix.diag()
    return {
        "macro_f1": (2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)).mean().item(),
        "accuracy": tp.sum().item() / total,
        "recall_per_class": (tp / matrix.sum(1).clamp_min(1)).tolist(),
        "confusion_matrix": matrix.tolist(),
        "changed_vs_clean": changed,
    }


def check(checkpoint_path, cache, batch_size):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["experiment"] == "M5":
        raise ValueError("This check is RGB only; M5 needs matched landmark features.")
    model = MobileNetClipClassifier(config["trainable_backbone_blocks"],
                                    gru_hidden_size=config.get("gru_hidden_size")).eval()
    model.load_state_dict(checkpoint["model"])
    data = ClipDataset(cache / "Validation")
    matrices = {name: torch.zeros(4, 4, dtype=torch.int64) for name in CONDITIONS}
    changed = dict.fromkeys(CONDITIONS, 0)
    with torch.inference_mode():
        for clips, labels in DataLoader(data, batch_size=batch_size):
            clips = clips.float() / 255
            clean = None
            for name, (kind, value) in CONDITIONS.items():
                prediction = model(perturb(clips, kind, value)).argmax(1)
                clean = prediction if clean is None else clean
                matrices[name] += torch.bincount(4 * labels + prediction, minlength=16).reshape(4, 4)
                changed[name] += int((prediction != clean).sum())
    logged = next(row for row in checkpoint["history"] if row["epoch"] == checkpoint["epoch"])
    logged_matrix = torch.tensor(logged["validation"]["confusion_matrix"])
    return {
        "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"], "split": "Validation",
        "validation_clips": len(data),
        # CPU re-prediction of the GPU-trained checkpoint can differ by a few clips.
        "clean_vs_logged_count_difference": int((matrices["clean"] - logged_matrix).abs().sum()) // 2,
        "conditions": {name: {"kind": kind, "value": value,
                              **summarize(matrices[name], changed[name], len(data))}
                       for name, (kind, value) in CONDITIONS.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("data/processed/runs/mobilenet-full-20261206/M2-full/best.pt"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/frame_cache/f40f993aef2e6c1d"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("data/processed/evaluation/m2-validation-robustness.json"))
    args = parser.parse_args()
    report = check(args.checkpoint, args.cache, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
        target.write("\n")
    for name, item in report["conditions"].items():
        print(f"{name:16} macro-F1 {item['macro_f1']:.4f}  acc {item['accuracy']:.4f}  changed {item['changed_vs_clean']}")
