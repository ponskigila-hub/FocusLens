"""Compare two supervised binary heads on a frozen FocusLens M2 encoder."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .demo_inference import SOURCE_M2_CHECKPOINT, load_source_encoder
from .train_b0 import ClipDataset


LABELS = ("Very Low + Low", "High + Very High")
L2_PENALTY = 0.01


@torch.no_grad()
def encode(model, dataset, batch_size):
    embeddings, labels = [], []
    for frames, targets in DataLoader(dataset, batch_size=batch_size):
        embeddings.append(model.frame_embeddings(frames.float().div_(255)).mean(dim=1))
        labels.append(targets.ge(2).long())
    return torch.cat(embeddings), torch.cat(labels)


def fit_head(features, labels, low_weight):
    head = nn.Linear(features.shape[1], 2, dtype=features.dtype)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    weights = features.new_tensor([low_weight, 1.0])
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(head(features), labels, weight=weights)
        loss = loss + 0.5 * L2_PENALTY * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    if not all(torch.isfinite(parameter).all() for parameter in head.parameters()):
        raise RuntimeError("Binary head produced non-finite parameters.")
    return head


def metrics(labels, predicted):
    matrix = torch.bincount(2 * labels + predicted, minlength=4).reshape(2, 2)
    diagonal = matrix.diag()
    recall = diagonal / matrix.sum(dim=1).clamp_min(1)
    precision = diagonal / matrix.sum(dim=0).clamp_min(1)
    f1 = 2 * diagonal / (matrix.sum(dim=0) + matrix.sum(dim=1)).clamp_min(1)
    return {"confusion_matrix": matrix.tolist(), "macro_f1": f1.mean().item(),
            "accuracy": (diagonal.sum() / matrix.sum()).item(), "low_precision": precision[0].item(),
            "low_recall": recall[0].item(), "low_f1": f1[0].item(),
            "low_false_positives": matrix[1, 0].item(), "low_false_negatives": matrix[0, 1].item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE_M2_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error("Choose a positive batch size and a new output directory.")

    model, epoch = load_source_encoder(args.checkpoint)
    started = perf_counter()
    train, train_labels = encode(model, ClipDataset(args.cache / "Train"), args.batch_size)
    print(f"Encoded {len(train)} Train clips in {perf_counter() - started:.1f}s", flush=True)
    validation, validation_labels = encode(model, ClipDataset(args.cache / "Validation"), args.batch_size)
    print(f"Encoded {len(validation)} Validation clips in {perf_counter() - started:.1f}s total", flush=True)
    if not train_labels.bincount(minlength=2).all() or not validation_labels.bincount(minlength=2).all():
        raise ValueError("Train and Validation must both contain both binary labels.")

    with torch.no_grad():
        baseline = metrics(validation_labels, model.classifier(validation).argmax(dim=1).ge(2).long())
    mean = train.double().mean(dim=0)
    scale = train.double().std(dim=0, correction=0).clamp_min(1e-6)
    train = (train - mean) / scale
    validation = (validation - mean) / scale
    args.output.mkdir(parents=True)
    candidates = {}
    for key, low_weight in (("1-to-1", 1), ("1-to-2", 2)):
        head = fit_head(train, train_labels, low_weight)
        with torch.no_grad():
            result = metrics(validation_labels, head(validation).argmax(dim=1))
        result["weights_low_high"] = [low_weight, 1]
        result["passes_baseline"] = (result["macro_f1"] > baseline["macro_f1"]
                                     and result["low_recall"] > baseline["low_recall"]
                                     and result["low_precision"] >= baseline["low_precision"])
        candidates[key] = result
        torch.save({"head": head.state_dict(), "mean": mean, "scale": scale, "labels": LABELS},
                   args.output / f"head-{key}.pt")

    eligible = [key for key, result in candidates.items() if result["passes_baseline"]]
    report = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": epoch,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "cache": str(args.cache), "labels": LABELS, "train_support": train_labels.bincount().tolist(),
              "validation_support": validation_labels.bincount().tolist(), "l2_penalty": L2_PENALTY,
              "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
              "max_lbfgs_iterations": 100, "batch_size": args.batch_size,
              "validation": {"always_high": metrics(validation_labels, torch.ones_like(validation_labels)),
                             "m2_merged": baseline, **candidates},
              "selected": max(eligible, key=lambda key: candidates[key]["macro_f1"], default=None),
              "test_evaluated": False, "seconds": round(perf_counter() - started, 2)}
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
