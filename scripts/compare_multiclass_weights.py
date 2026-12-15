"""Compare four-class loss weights while fine-tuning the same MobileNetV3 blocks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .train_b0 import ClipDataset
from .train_mobilenet import MobileNetClipClassifier, WEIGHTS


@torch.no_grad()
def cache_prefix(model, dataset, path, batch_size):
    prefix = model.features[:model.frozen_blocks]
    loader = DataLoader(dataset, batch_size=batch_size)
    cursor, cached = 0, None
    labels = []
    for frames, targets in loader:
        clips, steps = frames.shape[:2]
        images = frames.flatten(0, 1).float().div_(255)
        features = prefix((images - model.mean) / model.std)
        features = features.reshape(clips, steps, *features.shape[1:])
        if cached is None:
            cached = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                              shape=(len(dataset), *features.shape[1:]))
        cached[cursor:cursor + clips] = features.numpy()
        labels.append(targets)
        cursor += clips
        if cursor % (50 * batch_size) == 0 or cursor == len(dataset):
            print(f"{path.stem} prefix: {cursor}/{len(dataset)} clips", flush=True)
    cached.flush()
    return cached, torch.cat(labels)


def summarize(confusion):
    support = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    correct = confusion.diag()
    recall = (correct.double() / support.clamp_min(1)).tolist()
    precision = (correct.double() / predicted.clamp_min(1)).tolist()
    return {"confusion_matrix": confusion.tolist(), "support": support.tolist(),
            "correct": correct.tolist(), "predicted": predicted.tolist(), "recall": recall,
            "precision": precision, "false_positives": (predicted - correct).tolist(),
            "macro_f1": (2 * correct.double() / (support + predicted).clamp_min(1)).mean().item(),
            "accuracy": correct.sum().item() / support.sum().item()}


def run_split(model, tail, features, labels, batches, optimizer=None, weight=None):
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros(4, 4, dtype=torch.int64)
    with torch.set_grad_enabled(training):
        for (indices,) in batches:
            clips = torch.from_numpy(features[indices.numpy()])
            batch, frames = clips.shape[:2]
            images = clips.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            vectors = model.pool(tail(images)).reshape(batch, frames, -1).mean(dim=1)
            logits = model.classifier(vectors)
            target = labels[indices]
            if training:
                loss = F.cross_entropy(logits, target, weight=weight)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite weighted loss.")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            confusion += torch.bincount(4 * target + logits.detach().argmax(dim=1), minlength=16).reshape(4, 4)
    return summarize(confusion)


def compare(candidate, reference):
    return {"macro_f1_improved": candidate["macro_f1"] > reference["macro_f1"],
            "very_low_detected": candidate["correct"][0] > 0,
            "low_recall_preserved": candidate["recall"][1] >= reference["recall"][1],
            "low_precision_preserved": candidate["precision"][1] >= reference["precision"][1],
            "high_recall_within_5_points": candidate["recall"][2] >= reference["recall"][2] - 0.05,
            "very_high_recall_within_5_points": candidate["recall"][3] >= reference["recall"][3] - 0.05}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Original M2 history.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.output.exists():
        parser.error("Choose positive batch size and epochs and a new output directory.")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if Path(reference["config"]["cache"].replace("\\", "/")).name != args.cache.name:
        raise ValueError("M2 was trained using a different cache.")
    reference_best = max(reference["history"], key=lambda row: row["validation"]["macro_f1"])
    baseline = summarize(torch.tensor(reference_best["validation"]["confusion_matrix"]))

    started = perf_counter()
    torch.manual_seed(args.seed)
    model = MobileNetClipClassifier(2, weights=WEIGHTS).eval().to(memory_format=torch.channels_last)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    tail = model.features[model.frozen_blocks:]
    datasets = [ClipDataset(args.cache / split) for split in ("Train", "Validation")]
    args.output.mkdir(parents=True, exist_ok=False)
    train, train_labels = cache_prefix(model, datasets[0], args.output / "train-prefix.npy", args.batch_size)
    valid, valid_labels = cache_prefix(model, datasets[1], args.output / "validation-prefix.npy", args.batch_size)
    counts = train_labels.bincount(minlength=4).double()
    if counts.numel() != 4 or not counts.all() or valid_labels.bincount().tolist() != baseline["support"]:
        raise ValueError("Unexpected class support in Train or Validation.")
    inverse = counts[2] / counts
    effective = -torch.expm1(counts * np.log(0.999))
    scenarios = {"uniform": [1, 1, 1, 1], "moderate": [4, 2, 1, 1], "sqrt_inverse": inverse.sqrt().tolist(),
                 "effective_number": (effective[2] / effective).tolist(), "inverse_frequency": inverse.tolist()}
    config = {"cache": str(args.cache), "reference": str(args.reference), "seed": args.seed,
              "epochs": args.epochs, "batch_size": args.batch_size, "weights": WEIGHTS.name,
              "classifier_lr": 0.001, "backbone_lr": 0.0001, "train_counts": counts.int().tolist(),
              "validation_counts": baseline["support"], "test_evaluated": False,
              "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
              "prefix_seconds": round(perf_counter() - started, 2)}

    val_batches = DataLoader(TensorDataset(torch.arange(len(valid_labels))), batch_size=args.batch_size)
    outcomes = {}
    for name, ratios in scenarios.items():
        model.load_state_dict(initial)
        train_batches = DataLoader(TensorDataset(torch.arange(len(train_labels))), batch_size=args.batch_size,
                                   shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        optimizer = torch.optim.Adam([{"params": model.classifier.parameters(), "lr": 0.001},
                                      {"params": tail.parameters(), "lr": 0.0001}])
        weight = torch.tensor(ratios, dtype=torch.float32)
        history, best = [], None
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            trained = run_split(model, tail, train, train_labels, train_batches, optimizer, weight)
            validation = run_split(model, tail, valid, valid_labels, val_batches)
            row = {"epoch": epoch, "train": trained, "validation": validation,
                   "seconds": round(perf_counter() - epoch_start, 2)}
            history.append(row)
            if best is None or validation["macro_f1"] > best["validation"]["macro_f1"]:
                best = row
                torch.save({"model": model.state_dict(), "epoch": epoch, "scenario": name,
                            "class_weights_relative_to_high": ratios, "validation": validation},
                           args.output / f"{name}-best.pt")
            print(f"{name} epoch {epoch}: Train F1 {trained['macro_f1']:.4f}, "
                  f"Validation F1 {validation['macro_f1']:.4f} ({row['seconds']:.1f}s)", flush=True)
            (args.output / f"{name}-history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        checks = compare(best["validation"], baseline)
        outcomes[name] = {"class_weights_relative_to_high": ratios, "best": best, "checks": checks,
                          "passed": all(checks.values()), "history": history}
    report = {"config": config, "m2_reference": {"epoch": reference_best["epoch"], **baseline},
              "scenarios": outcomes, "seconds": round(perf_counter() - started, 2)}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
