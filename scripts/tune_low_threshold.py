"""Tune a low-engagement decision threshold for M2 on Validation; optionally apply it once to Test."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .rescore_merged_labels import rescore
from .train_b0 import ClipDataset
from .train_mobilenet import MobileNetClipClassifier

THRESHOLDS = [round(0.05 + 0.01 * step, 2) for step in range(91)]


def probabilities(model, directory, batch_size):
    data = ClipDataset(directory)
    probs, labels = [], []
    with torch.inference_mode():
        for clips, batch_labels in DataLoader(data, batch_size=batch_size):
            probs.append(model(clips.float() / 255).softmax(1))
            labels.append(batch_labels)
    return torch.cat(probs), torch.cat(labels), [path.stem for path, _ in data.examples]


def predict(probs, threshold):
    # Call the clip "low" when P(Very Low)+P(Low) reaches the threshold, then pick the class within the group.
    low = probs[:, :2].sum(1) >= threshold
    return torch.where(low, probs[:, :2].argmax(1), 2 + probs[:, 2:].argmax(1))


def matrix(labels, predictions):
    return torch.bincount(4 * labels + predictions, minlength=16).reshape(4, 4).tolist()


def tune(probs, labels):
    scored = [(rescore(matrix(labels, predict(probs, t)))["binary"]["low_f1"], -abs(t - 0.5), t) for t in THRESHOLDS]
    return max(scored)[2]


def run(checkpoint_path, cache, batch_size, apply_test):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["experiment"] == "M5":
        raise ValueError("RGB-only script; M5 needs landmark features.")
    model = MobileNetClipClassifier(config["trainable_backbone_blocks"],
                                    gru_hidden_size=config.get("gru_hidden_size")).eval()
    model.load_state_dict(checkpoint["model"])
    probs, labels, clips = probabilities(model, cache / "Validation", batch_size)
    threshold = tune(probs, labels)
    report = {
        "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
        "selection": "threshold maximizing binary low-engagement F1 on Validation; ties go to the value nearest 0.5",
        "threshold": threshold,
        "validation": {"argmax": rescore(matrix(labels, probs.argmax(1))),
                       "tuned": rescore(matrix(labels, predict(probs, threshold)))},
        "validation_probabilities": {clip: [round(p, 6) for p in row] for clip, row in zip(clips, probs.tolist())},
    }
    if apply_test:
        test_probs, test_labels, _ = probabilities(model, cache / "Test", batch_size)
        report["test_note"] = "Second Test evaluation of M2: threshold fixed on Validation before this run."
        report["test"] = {"argmax": rescore(matrix(test_labels, test_probs.argmax(1))),
                          "tuned": rescore(matrix(test_labels, predict(test_probs, threshold)))}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("data/processed/runs/mobilenet-full-20261206/M2-full/best.pt"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/frame_cache/f40f993aef2e6c1d"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--apply-test", action="store_true", help="Run once, after the Validation threshold is final.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.checkpoint, args.cache, args.batch_size, args.apply_test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
        target.write("\n")
    print("threshold", report["threshold"])
    for split in ("validation", "test"):
        for mode, item in report.get(split, {}).items():
            b = item["binary"]
            print(split, mode, "4class mF1 %.4f binary mF1 %.4f low recall %d/%d precision %d/%d" % (
                item["4class"]["macro_f1"], b["macro_f1"], *b["low_recall"], *b["low_precision"]))
