"""Evaluasi satu run: metrik, confusion matrix, kurva training, error analysis, robustness.

python -m focuslens.evaluate --run runs/E3 --split Test --robustness
Output ke reports/results/<run>/<split>/.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score

from focuslens.dataset import cache_path
from focuslens.eda import load, save
from focuslens.inference import load_model, predict
from focuslens.labels import CLASSES

PERTURB = {
    "gelap (x0,5)": lambda f: (f * 0.5).astype(np.uint8),
    "terang (x1,5)": lambda f: np.clip(f * 1.5, 0, 255).astype(np.uint8),
    "blur (7x7)": lambda f: np.stack([cv2.GaussianBlur(x, (7, 7), 0) for x in f]),
    "resolusi rendah (32px)": lambda f: np.stack([cv2.resize(cv2.resize(x, (32, 32)), (112, 112)) for x in f]),
    "miring 15 derajat": lambda f: np.stack([cv2.warpAffine(x, cv2.getRotationMatrix2D((56, 56), 15, 1), (112, 112),
                                                     borderMode=cv2.BORDER_REFLECT) for x in f]),
}


def run_predictions(model, df, cache, transform=None, batch=32) -> np.ndarray:
    probs = []
    for i in range(0, len(df), batch):
        clips = []
        for r in df.iloc[i:i + batch].itertuples():
            with np.load(cache_path(cache, r.split, r.clip_id)) as z:
                clips.append(transform(z["frames"]) if transform else z["frames"])
        probs.append(predict(model, np.stack(clips)))
    return np.concatenate(probs)


def metrics(y, p) -> dict:
    labels = list(range(len(CLASSES)))
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=labels),
            "per_class": classification_report(y, p, labels=labels, target_names=CLASSES, output_dict=True,
                                               zero_division=0),
            "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist()}


def plot_curves(history: list[dict], out: Path, title: str):
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, name in ((axes[0], "loss", "Loss"), (axes[1], "macro_f1", "Macro-F1")):
        ax.plot(h["epoch"], h[f"train_{key}"], "o-", label="Train")
        ax.plot(h["epoch"], h[f"val_{key}"], "o-", label="Validation")
        ax.set(title=f"{title}: {name}", xlabel="Epoch")
        ax.legend()
    best = h.loc[h["val_macro_f1"].idxmax(), "epoch"]
    axes[1].axvline(best, color="gray", ls="--", lw=1)
    save(fig, out, "curves.png")


def error_analysis(df: pd.DataFrame, cache: Path, out: Path) -> dict:
    df = df.assign(wrong=df["label"] != df["pred"])
    groups = {"label": df["label"], "gender": df["gender"]}
    for k, name in (("brightness", "kecerahan"), ("yaw_abs", "|yaw|"), ("face_ratio", "ukuran wajah")):
        groups[name] = pd.qcut(df[k], 3, labels=["rendah", "sedang", "tinggi"])
    result = {name: df.groupby(g, observed=True)["wrong"].agg(["mean", "size"]).round(3)
              .rename(columns={"mean": "error_rate", "size": "n"}).to_dict(orient="index")
              for name, g in groups.items()}
    pairs = df[df["wrong"]].groupby(["label", "pred"]).size().sort_values(ascending=False)
    result["top_confusions"] = {f"{a} -> {b}": int(n) for (a, b), n in pairs.items()}
    # grid contoh salah: 4 klip untuk 3 pasangan kebingungan terbanyak
    top = pairs.head(3).index.tolist()
    if top:
        fig, axes = plt.subplots(len(top), 4, figsize=(14, 1.15 * len(top) + 0.6), squeeze=False)
        for r, (a, b) in enumerate(top):
            rows = df[(df["label"] == a) & (df["pred"] == b)].sort_values("confidence", ascending=False).head(4)
            for c in range(4):
                ax = axes[r, c]
                ax.set_xticks([]), ax.set_yticks([])
                if c < len(rows):
                    row = rows.iloc[c]
                    with np.load(cache_path(cache, row["split"], row["clip_id"])) as z:
                        ax.imshow(np.concatenate(list(z["frames"][[0, 5, 10, 15]]), axis=1))
                    ax.set_title(f"{row['clip_id']} p={row['confidence']:.2f}", fontsize=8)
            axes[r, 0].set_ylabel(f"{a}\n→ {b}", fontsize=9)
        fig.suptitle("Contoh salah dengan keyakinan tertinggi (asli → prediksi)")
        save(fig, out, "errors.png")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="Test", choices=["Validation", "Test"])
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--robustness", action="store_true")
    args = ap.parse_args()
    out = args.out or Path("reports/results") / args.run.name / args.split
    out.mkdir(parents=True, exist_ok=True)

    model, cfg = load_model(args.run / "best.pt")
    df = load(args.manifest, args.cache / "report.csv", args.root)
    df = df[(df["split"] == args.split) & (df["status"] == "ok")].reset_index(drop=True)
    probs = run_predictions(model, df, args.cache)
    y = df["label_idx"].to_numpy()
    pred = probs.argmax(1)
    df["pred"] = [CLASSES[i] for i in pred]
    df["confidence"] = probs.max(1)
    for i, c in enumerate(CLASSES):
        df[f"p_{c}"] = probs[:, i].round(4)

    result = {"run": str(args.run), "exp": cfg["exp"], "split": args.split, "clips": len(df),
              **metrics(y, pred), "baseline_always_fokus": metrics(y, np.zeros_like(y))}
    result["baseline_always_fokus"].pop("per_class")
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(np.array(result["confusion_matrix"]), display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{cfg['exp']} · {args.split} · macro-F1 {result['macro_f1']:.3f}")
    save(fig, out, "confusion_matrix.png")
    history = args.run / "history.json"
    if history.exists():
        plot_curves(json.loads(history.read_text()), out, cfg["exp"])
    result["error_analysis"] = error_analysis(df, args.cache, out)

    if args.robustness:
        result["robustness"] = {"asli": result["macro_f1"]}
        for name, fn in PERTURB.items():
            p = run_predictions(model, df, args.cache, fn).argmax(1)
            result["robustness"][name] = f1_score(y, p, average="macro", labels=list(range(len(CLASSES))))
            print(f"robustness {name}: macro-F1 {result['robustness'][name]:.4f}", flush=True)

    cols = ["clip_id", "subject", "gender", "label", "pred", "confidence", *[f"p_{c}" for c in CLASSES],
            "brightness", "yaw_abs", "face_ratio"]
    df[cols].to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({k: result[k] for k in ("exp", "split", "clips", "accuracy", "macro_f1")}, default=float))
    print(classification_report(y, pred, labels=list(range(len(CLASSES))), target_names=CLASSES, zero_division=0))


if __name__ == "__main__":
    main()
