"""Plot Train/Validation loss and macro-F1 per epoch from existing history.json runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUNS = {
    "M0": "data/processed/runs/mobilenet-full-20261206/M0-full",
    "M1": "data/processed/runs/mobilenet-full-20261206/M1-full",
    "M2": "data/processed/runs/mobilenet-full-20261206/M2-full",
    "M3": "data/processed/runs/M3-full-cpu-seed42",
    "M4": "data/processed/runs/M4-gru-cpu-seed42",
    "M5": "data/processed/runs/M5-landmarks-cpu-seed42",
}
OUTPUT = Path("docs/figures")


def curves(history):
    rows = history["history"]
    series = {f"{split}_{metric}": [row[split][metric] for row in rows]
              for split in ("train", "validation") for metric in ("loss", "macro_f1")}
    best = max(rows, key=lambda row: row["validation"]["macro_f1"])
    return [row["epoch"] for row in rows], series, best["epoch"], best["validation"]["macro_f1"]


def generate(runs=RUNS, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.6 * len(runs)), squeeze=False)
    summary = {}
    for (name, run), (loss_ax, f1_ax) in zip(runs.items(), axes):
        history = json.loads((Path(run) / "history.json").read_text(encoding="utf-8"))
        epochs, series, best_epoch, best_f1 = curves(history)
        # Weighted runs train on class-weighted CE; Validation loss is always unweighted.
        weighted = history["config"].get("class_weights") is not None
        loss_ax.plot(epochs, series["train_loss"], "o-", label="Train" + (" (weighted CE)" if weighted else ""))
        loss_ax.plot(epochs, series["validation_loss"], "s-", label="Validation (unweighted CE)")
        f1_ax.plot(epochs, series["train_macro_f1"], "o-", label="Train")
        f1_ax.plot(epochs, series["validation_macro_f1"], "s-", label="Validation")
        for ax in (loss_ax, f1_ax):
            ax.axvline(best_epoch, color="grey", linestyle=":", linewidth=1)
            ax.set_xticks(epochs)
            ax.legend(fontsize=7)
        loss_ax.set_ylabel(f"{name}\nloss")
        f1_ax.set_ylabel("macro-F1")
        f1_ax.set_title(f"{name}: best Validation epoch {best_epoch}, macro-F1 {best_f1:.4f}", fontsize=9)
        summary[name] = {"run": run, "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,
                         "weighted_train_loss": weighted, **series}
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)
    (output / "training_curves.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for name, item in generate(output=args.output).items():
        print(name, "best epoch", item["best_epoch"], "val macro-F1", round(item["best_validation_macro_f1"], 4))
