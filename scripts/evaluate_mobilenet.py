"""Evaluate a validation-selected MobileNetV3 checkpoint on cached DAiSEE Test clips."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .audit_frame_cache import audit_cache
from .train_b0 import ClipDataset, run_epoch
from .train_mobilenet import MobileNetClipClassifier


def evaluate(checkpoint_path, cache, manifest, batch_size):
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["experiment"] == "M5":
        raise ValueError("This Test evaluator uses RGB only. M5 requires a matched Test landmark artifact.")
    best = max(checkpoint["history"], key=lambda epoch: epoch["validation"]["macro_f1"])
    if config["max_batches"] or checkpoint["epoch"] != best["epoch"]:
        raise ValueError("Expected a Validation-selected checkpoint from a full training run.")
    if Path(config["cache"].replace("\\", "/")).name != cache.name:
        raise ValueError("Test cache fingerprint differs from the checkpoint's Train/Validation cache.")

    audit = audit_cache(cache, manifest, ("Test",))
    if audit["verification_issues"]:
        raise ValueError(f"Test cache failed verification: {audit['verification_issues'][:5]}")
    with manifest.open(encoding="utf-8", newline="") as source:
        label_statuses = Counter(row["status"] for row in csv.DictReader(source)
                                 if row["split"] == "Test")
    loader = DataLoader(ClipDataset(cache / "Test"), batch_size=batch_size)
    model = MobileNetClipClassifier(config["trainable_backbone_blocks"],
                                    gru_hidden_size=config.get("gru_hidden_size"))
    model.load_state_dict(checkpoint["model"])
    started = perf_counter()
    metrics = run_epoch(model, loader, torch.device("cpu"), max_batches=0)
    elapsed = perf_counter() - started
    per_class = audit["splits"]["Test"]
    if [sum(row) for row in metrics["confusion_matrix"]] != [
        per_class[str(label)]["cached"] for label in range(4)
    ]:
        raise RuntimeError("Evaluated Test support differs from the audited cache.")
    return {
        "experiment": config["experiment"],
        "epoch": checkpoint["epoch"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "validation_macro_f1": best["validation"]["macro_f1"],
        "device": "cpu",
        "torch": str(torch.__version__),
        "batch_size": batch_size,
        "loop_seconds": round(elapsed, 3),
        "test_manifest_statuses": dict(label_statuses),
        "test_preprocessing_by_class": per_class,
        "test_metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/decode.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error("Choose a new output file.")
    result = evaluate(args.checkpoint, args.cache, args.manifest, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2)
        target.write("\n")
    print(json.dumps(result, indent=2))
