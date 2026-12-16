"""EDA: distribusi kelas, peserta, gender, dan kualitas crop. Menulis figur + ringkasan JSON.

python -m focuslens.eda
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from focuslens.dataset import cache_path
from focuslens.labels import AFFECTS, CLASSES

SPLITS = ["Train", "Validation", "Test"]
COLORS = {"Fokus": "#2a9d8f", "Bosan": "#e9c46a", "Terdistraksi": "#e76f51"}


def load(manifest: Path, report: Path, root: Path) -> pd.DataFrame:
    df = pd.read_csv(manifest, dtype={"clip_id": str, "subject": str})
    rep = pd.read_csv(report, dtype={"clip_id": str}).drop(columns=["split", "label"])
    df = df.merge(rep, on="clip_id", how="left")
    gender = {}
    for g, name in (("Female", "Females"), ("Male", "Males")):
        for line in (root / "GenderClips" / name).read_text().split():
            gender[line.strip().rsplit(".", 1)[0]] = g
    df["gender"] = df["clip_id"].map(gender).fillna("Unknown")
    return df


def save(fig, out: Path, name: str):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def class_table(df, by):
    return df.groupby([by, "label"]).size().unstack(fill_value=0).reindex(columns=list(CLASSES), fill_value=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    df = load(args.manifest, args.cache / "report.csv", args.root)
    ok = df[df["status"] == "ok"]
    summary = {}

    # 1. Distribusi kelas per split
    t = class_table(df, "split").reindex(SPLITS)
    summary["classes_per_split"] = t.to_dict(orient="index")
    summary["imbalance_train_fokus_per_terdistraksi"] = round(t.loc["Train", "Fokus"] / t.loc["Train", "Terdistraksi"], 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    t.plot.bar(ax=ax, color=[COLORS[c] for c in CLASSES], rot=0)
    for c in ax.containers:
        ax.bar_label(c, fontsize=8)
    ax.set(title="Distribusi kelas per split", xlabel="", ylabel="Jumlah klip")
    save(fig, figs, "01_class_distribution.png")

    # 2. Label afek asli DAiSEE (Train)
    tr = df[df["split"] == "Train"]
    aff = pd.DataFrame({a: tr[a].value_counts().reindex(range(4), fill_value=0) for a in AFFECTS})
    summary["train_affect_levels"] = aff.to_dict()
    fig, ax = plt.subplots(figsize=(7, 4))
    aff.T.plot.bar(ax=ax, rot=0, colormap="viridis")
    ax.set(title="Label afek asli DAiSEE (Train), level 0-3", ylabel="Jumlah klip")
    ax.legend(title="Level")
    save(fig, figs, "02_affect_levels.png")

    # 3. Kontribusi peserta per kelas: apakah kelas minoritas didominasi sedikit orang?
    per_subj = class_table(tr, "subject")
    summary["subjects"] = {}
    for c in CLASSES:
        s = per_subj[c].sort_values(ascending=False)
        summary["subjects"][c] = {"subjects_with_class": int((s > 0).sum()),
                                  "top5_share": round(s.head(5).sum() / s.sum(), 3)}
    fig, ax = plt.subplots(figsize=(9, 4))
    per_subj.sort_values("Terdistraksi", ascending=False).plot.bar(
        ax=ax, stacked=True, color=[COLORS[c] for c in CLASSES], width=0.9)
    ax.set(title="Klip per peserta (Train), urut menurut jumlah Terdistraksi", xlabel="Peserta", ylabel="Klip")
    ax.set_xticks([])
    save(fig, figs, "03_subjects.png")

    # 4. Gender
    g = class_table(df, "gender")
    summary["gender"] = g.to_dict(orient="index")
    fig, ax = plt.subplots(figsize=(6, 4))
    (g.div(g.sum(axis=1), axis=0) * 100).plot.bar(ax=ax, stacked=True, color=[COLORS[c] for c in CLASSES], rot=0)
    ax.set(title="Proporsi kelas per gender (semua split)", ylabel="%", xlabel="")
    save(fig, figs, "04_gender.png")

    # 5. Kualitas crop
    summary["preprocess_status"] = df["status"].value_counts(dropna=False).to_dict()
    summary["detected_frames"] = ok["detected"].describe().round(2).to_dict()
    quality = {"brightness": "Kecerahan crop (0-255)", "face_ratio": "Lebar wajah / lebar frame",
               "yaw_abs": "|Yaw proxy| (0 = menghadap depan)"}
    summary["quality_by_class"] = {k: ok.groupby("label")[k].describe()[["mean", "25%", "50%", "75%"]]
                                   .round(3).to_dict(orient="index") for k in quality}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (k, title) in zip(axes, quality.items()):
        for c in CLASSES:
            ax.hist(ok.loc[ok["label"] == c, k], bins=40, alpha=0.55, density=True, color=COLORS[c], label=c)
        ax.set(title=title)
    axes[0].legend()
    save(fig, figs, "05_quality.png")

    # 6. Contoh crop per kelas (Train), frame ke-0, 5, 10, 15
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(14, 3.4))
    for r, c in enumerate(CLASSES):
        rows = ok[(ok["split"] == "Train") & (ok["label"] == c)]
        for col, i in enumerate(rng.choice(len(rows), 4, replace=False)):
            row = rows.iloc[i]
            with np.load(cache_path(args.cache, row["split"], row["clip_id"])) as z:
                axes[r, col].imshow(np.concatenate(list(z["frames"][[0, 5, 10, 15]]), axis=1))
            axes[r, col].set_xticks([]), axes[r, col].set_yticks([])
        axes[r, 0].set_ylabel(c)
    fig.suptitle("Contoh crop (4 klip per kelas, frame 0/5/10/15)")
    save(fig, figs, "06_samples.png")

    (args.out / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
