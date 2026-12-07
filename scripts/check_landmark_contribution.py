"""Measure the contribution of M5 landmark inputs on the locked Validation split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .landmark_dataset import load_landmark_data
from .train_b0 import ClipDataset
from .train_mobilenet import MobileNetClipClassifier


def check(run_path, cache, features):
    best = torch.load(run_path / "best.pt", map_location="cpu", weights_only=True)
    latest = torch.load(run_path / "latest.pt", map_location="cpu", weights_only=True)
    config = best["config"]
    if config["experiment"] != "M5" or latest["config"] != config:
        raise ValueError("Expected best and latest checkpoints from the same M5 run.")
    _, data, _, _, feature_sha = load_landmark_data(
        features, cache, ClipDataset(cache / "Train"), ClipDataset(cache / "Validation"))
    if feature_sha != config["landmark_features_sha256"]:
        raise ValueError("Validation landmarks differ from the training artifact.")
    model = MobileNetClipClassifier(config["trainable_backbone_blocks"], use_landmarks=True).eval()
    (frames, first_landmarks), _ = data[0]
    model.load_state_dict(latest["model"])
    with torch.inference_mode():
        logits = model(frames.unsqueeze(0).float() / 255, first_landmarks.unsqueeze(0))
        if logits.shape != (1, 4) or not torch.isfinite(logits).all():
            raise RuntimeError("Latest checkpoint did not produce four finite logits.")
    model.load_state_dict(best["model"])
    if not model.landmark_classifier.weight.abs().max() > 0:
        raise RuntimeError("Landmark weights did not update during training.")
    fields = {"full": (), "without_eyes": (0, 1, 4, 5), "without_head": (2, 3, 6, 7),
              "rgb_fallback": tuple(range(9))}
    matrices = {name: torch.zeros(4, 4, dtype=torch.int64) for name in fields}
    changed = {name: 0 for name in fields}
    with torch.inference_mode():
        for (frames, landmarks), labels in DataLoader(data, batch_size=config["batch_size"]):
            frames = frames.float() / 255
            coverage = landmarks[:, -1:]
            normalized = (landmarks[:, :-1] - model.landmark_mean) / model.landmark_std
            inputs = torch.cat((torch.where(coverage > 0, normalized, 0.0), coverage), dim=1)
            full_logits = model(frames, landmarks)
            if not torch.isfinite(full_logits).all():
                raise RuntimeError("M5 produced non-finite Validation logits.")
            full_prediction = full_logits.argmax(1)
            for name, columns in fields.items():
                removed = torch.zeros_like(inputs)
                if columns:
                    removed[:, columns] = inputs[:, columns]
                prediction = (full_logits - model.landmark_classifier(removed)).argmax(1)
                matrices[name] += torch.bincount(4 * labels + prediction, minlength=16).reshape(4, 4)
                changed[name] += int((prediction != full_prediction).sum())
    expected = best["history"][-1]["validation"]["confusion_matrix"]
    if matrices["full"].tolist() != expected:
        raise RuntimeError("Reloaded checkpoint metrics differ from the training Validation metrics.")
    metrics = {}
    for name, matrix in matrices.items():
        tp = matrix.diag()
        metrics[name] = {
            "macro_f1": (2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)).mean().item(),
            "accuracy": tp.sum().item() / len(data),
            "confusion_matrix": matrix.tolist(),
            "high_very_high_errors": int(matrix[2, 3] + matrix[3, 2]),
            "changed_predictions": changed[name],
        }
    return {"epoch": best["epoch"], "validation_clips": len(data),
            "checkpoints_reloaded": ["best.pt", "latest.pt"], "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--landmark-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check(args.run, args.cache, args.landmark_features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
        target.write("\n")
    print(json.dumps(report, indent=2))
