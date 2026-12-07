"""Check a full FocusLens run against the locked Validation reference."""

import argparse
import json
from pathlib import Path


VALIDATION_SUPPORT = [19, 157, 891, 585]
MAJORITY_RECALL_TOLERANCE = 0.05
PROTOCOL_FIELDS = ("cache", "batch_size", "epochs", "seed", "max_batches", "train_class_counts")


def best_epoch(run):
    history = run["history"]
    config = run["config"]
    if config["max_batches"] or [epoch["epoch"] for epoch in history] != list(range(1, config["epochs"] + 1)):
        raise ValueError("Validation comparison requires a complete training history.")
    results = []
    for epoch in history:
        matrix = epoch["validation"]["confusion_matrix"]
        if [sum(row) for row in matrix] != VALIDATION_SUPPORT:
            raise ValueError("Validation support differs from the locked split.")
        totals = [sum(column) for column in zip(*matrix, strict=True)]
        recall = [matrix[i][i] / VALIDATION_SUPPORT[i] for i in range(4)]
        macro_f1 = sum(2 * matrix[i][i] / (VALIDATION_SUPPORT[i] + totals[i]) for i in range(4)) / 4
        train_draws = [sum(row) for row in epoch["train"]["confusion_matrix"]]
        if sum(train_draws) != sum(config["train_class_counts"]):
            raise ValueError("Training epoch size differs from the locked budget.")
        results.append({
            "epoch": epoch["epoch"], "macro_f1": macro_f1, "recall": recall,
            "accuracy": sum(matrix[i][i] for i in range(4)) / sum(VALIDATION_SUPPORT),
            "confusion_matrix": matrix, "prediction_counts": totals,
            "precision": [matrix[i][i] / totals[i] if totals[i] else 0.0 for i in range(4)],
            "high_very_high_errors": matrix[2][3] + matrix[3][2],
            "train_draws_by_class": train_draws,
        })
    # Use the recorded metric to mirror checkpoint selection, including float32 ties.
    selected = max(range(len(history)), key=lambda i: history[i]["validation"]["macro_f1"])
    return results[selected]


def compare(reference, candidate, require_fewer_high_confusions=False):
    for field in PROTOCOL_FIELDS:
        if reference["config"][field] != candidate["config"][field]:
            raise ValueError(f"Reference and candidate differ on {field}.")
    base = best_epoch(reference)
    trial = best_epoch(candidate)
    checks = {
        "macro_f1_improved": trial["macro_f1"] > base["macro_f1"],
        "very_low_detected": trial["recall"][0] > 0,
        "low_recall_preserved": trial["recall"][1] >= base["recall"][1],
        "high_recall_within_5_points": trial["recall"][2] >= base["recall"][2] - MAJORITY_RECALL_TOLERANCE,
        "very_high_recall_within_5_points": trial["recall"][3] >= base["recall"][3] - MAJORITY_RECALL_TOLERANCE,
    }
    if require_fewer_high_confusions:
        checks["high_very_high_errors_reduced"] = trial["high_very_high_errors"] < base["high_very_high_errors"]
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "validation_support": VALIDATION_SUPPORT,
        "reference": {"experiment": reference["config"]["experiment"], **base},
        "candidate": {"experiment": candidate["config"]["experiment"], **trial},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-fewer-high-confusions", action="store_true")
    args = parser.parse_args()
    report = compare(json.loads(args.reference.read_text(encoding="utf-8")),
                     json.loads(args.candidate.read_text(encoding="utf-8")),
                     args.require_fewer_high_confusions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
        target.write("\n")
    print(json.dumps(report, indent=2))
