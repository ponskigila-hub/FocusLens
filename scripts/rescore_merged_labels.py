"""Re-score saved 4-class confusion matrices as 3-class (Very Low+Low merged) and binary (low vs engaged)."""

import argparse
import json
from pathlib import Path

RUNS = {
    "M0": "data/processed/runs/mobilenet-full-20261206/M0-full",
    "M1": "data/processed/runs/mobilenet-full-20261206/M1-full",
    "M2": "data/processed/runs/mobilenet-full-20261206/M2-full",
    "M3": "data/processed/runs/M3-full-cpu-seed42",
    "M4": "data/processed/runs/M4-gru-cpu-seed42",
    "M5": "data/processed/runs/M5-landmarks-cpu-seed42",
}
TEST = Path("data/processed/evaluation/m2-epoch9-test.json")
OUTPUT = Path("data/processed/evaluation/merged-label-rescoring.json")
# Index = original class 0..3, value = merged class. Merging argmax predictions is exact for these groupings.
SCHEMES = {"3class": (0, 0, 1, 2), "binary": (0, 0, 1, 1)}


def merge(matrix, mapping):
    size = max(mapping) + 1
    merged = [[0] * size for _ in range(size)]
    for actual, row in enumerate(matrix):
        for predicted, count in enumerate(row):
            merged[mapping[actual]][mapping[predicted]] += count
    return merged


def scores(matrix):
    size = len(matrix)
    support = [sum(row) for row in matrix]
    predicted = [sum(row[i] for row in matrix) for i in range(size)]
    tp = [matrix[i][i] for i in range(size)]
    f1 = [2 * tp[i] / (support[i] + predicted[i]) if support[i] + predicted[i] else 0.0 for i in range(size)]
    return {"macro_f1": sum(f1) / size, "accuracy": sum(tp) / sum(support),
            "low_recall": [tp[0], support[0]], "low_precision": [tp[0], predicted[0]],
            "low_f1": f1[0], "confusion_matrix": matrix}


def rescore(matrix):
    return {"4class": scores(matrix), **{name: scores(merge(matrix, mapping)) for name, mapping in SCHEMES.items()}}


def generate(runs=RUNS, test=TEST):
    report = {"validation": {}, "test": {}}
    for name, run in runs.items():
        history = json.loads((Path(run) / "history.json").read_text(encoding="utf-8"))["history"]
        best = max(history, key=lambda row: row["validation"]["macro_f1"])
        report["validation"][name] = {"epoch": best["epoch"], **rescore(best["validation"]["confusion_matrix"])}
    matrix = json.loads(test.read_text(encoding="utf-8"))["test_metrics"]["confusion_matrix"]
    report["test"]["M2"] = rescore(matrix)
    # Always-High predicts class 2 for every clip.
    for split, source in (("validation", report["validation"]["M2"]["4class"]), ("test", report["test"]["M2"]["4class"])):
        support = [sum(row) for row in source["confusion_matrix"]]
        report[split]["always_high"] = rescore([[0, 0, n, 0] for n in support])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = generate()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for split, models in report.items():
        for name, item in models.items():
            row = [f"{scheme} mF1 {item[scheme]['macro_f1']:.4f}" for scheme in ("4class", "3class", "binary")]
            b = item["binary"]
            print(split, name, *row, "| low recall %d/%d precision %d/%d" % (*b["low_recall"], *b["low_precision"]))
