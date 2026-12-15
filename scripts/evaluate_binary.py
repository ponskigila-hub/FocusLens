"""Export the Validation-selected binary model and measure it on DAiSEE Test."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .demo_inference import BINARY_LABELS, BinaryHead, SOURCE_M2_CHECKPOINT, load_model, load_source_encoder
from .train_b0 import ClipDataset
from .train_binary_heads import LABELS, metrics


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(model, dataset, batch_size):
    labels, predictions = [], []
    for frames, targets in DataLoader(dataset, batch_size=batch_size):
        logits = model(frames.float().div_(255))
        if logits.shape != (len(targets), 2) or not torch.isfinite(logits).all():
            raise RuntimeError("Expected a finite Low and High score for each clip.")
        labels.append(targets.ge(2).long())
        predictions.append(logits.argmax(dim=1))
    labels, predictions = torch.cat(labels), torch.cat(predictions)
    return metrics(labels, predictions), metrics(labels, torch.ones_like(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE_M2_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new output directory and positive batch size.")
    reference = json.loads((args.run / "validation.json").read_text(encoding="utf-8"))
    if sha256(args.checkpoint) != reference["checkpoint_sha256"]:
        raise ValueError("Source encoder does not match the binary training report.")
    if args.cache.name != Path(reference["cache"].replace("\\", "/")).name:
        raise ValueError("Evaluation cache differs from the binary training cache.")

    candidate = max(("1-to-1", "1-to-2"), key=lambda name: reference["validation"][name]["macro_f1"])
    saved = torch.load(args.run / f"head-{candidate}.pt", weights_only=True, map_location="cpu")
    if saved["labels"] != LABELS:
        raise ValueError("Binary head label order does not match the export format.")
    model, epoch = load_source_encoder(args.checkpoint)
    head = BinaryHead(model.classifier.in_features)
    head.load_state_dict({"mean": saved["mean"], "scale": saved["scale"],
                          **{f"linear.{key}": value for key, value in saved["head"].items()}})
    model.classifier = head
    args.output.mkdir(parents=True, exist_ok=False)
    exported = args.output / "focuslens-binary.pt"
    torch.save({"model": model.state_dict(), "labels": BINARY_LABELS, "candidate": candidate,
                "encoder_sha256": reference["checkpoint_sha256"]}, exported)
    model, _ = load_model(exported)
    started = perf_counter()
    validation, _ = evaluate(model, ClipDataset(args.cache / "Validation"), args.batch_size)
    if validation["confusion_matrix"] != reference["validation"][candidate]["confusion_matrix"]:
        raise RuntimeError("Export did not reproduce the selected Validation confusion matrix.")
    test, baseline = evaluate(model, ClipDataset(args.cache / "Test"), args.batch_size)
    report = {"labels": BINARY_LABELS, "cache": args.cache.name, "candidate": candidate,
              "selection": "Highest Validation macro-F1 of the two trained binary heads",
              "weights_high_low": list(reversed(reference["validation"][candidate]["weights_low_high"])),
              "encoder_epoch": epoch, "checkpoint_sha256": sha256(exported),
              "torch": str(torch.__version__), "batch_size": args.batch_size,
              "validation": validation, "test": test, "test_always_high": baseline,
              "seconds": round(perf_counter() - started, 2)}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
