"""Diagnosis overfitting dan uji perbaikan di atas fitur frame yang disimpan. Test tidak pernah dibaca.

python -m focuslens.overfit features                 # fitur ImageNet beku
python -m focuslens.overfit features --run runs/E2   # fitur backbone hasil fine-tuning
python -m focuslens.overfit diagnose
python -m focuslens.overfit fixes
python -m focuslens.overfit geometry                 # titik wajah BlazeFace dari crop
python -m focuslens.overfit inputs                   # penampilan vs perubahan vs geometri
"""
import argparse
import json
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from focuslens.dataset import ClipDataset, cache_path, read_manifest
from focuslens.inference import load_model
from focuslens.landmarks import FEATURES
from focuslens.models import Head, PretrainedCNN
from focuslens.preprocess import FaceCropper

OUT = Path("reports/results/overfit")
BASE = dict(pool="gru", hidden=128, dropout=0.2, wd=1e-4, smooth=0.0, tau=0.0, weight=0.0, calib=False)
REG = dict(pool="mean", dropout=0.5, wd=0.05, smooth=0.1)
# Tiap baris mengubah satu hal dari baris yang disebut di komentarnya.
FIXES = {
    "F0 beku + GRU128": {},                                       # E2 tanpa fine-tuning
    "F1 beku + GRU32": dict(hidden=32),                           # dari F0
    "F2 beku + mean": dict(pool="mean"),                          # dari F0
    "F3 F2 + regularisasi": REG,                                  # dari F2
    "F4 F3 + class weight": dict(**REG, weight=1.0),             # dari F3
    "F5 F3 + logit adjustment": dict(**REG, tau=1.0),             # dari F3
    "F6 F5 + kalibrasi per orang": dict(**REG, tau=1.0, calib=True),  # dari F5
    "F7 F0 + kalibrasi + logit adj.": dict(tau=1.0, calib=True),
}


def calibrate(x: np.ndarray, subject: np.ndarray) -> np.ndarray:
    """Kurangi rata-rata fitur tiap orang. Tidak memakai label, tetapi butuh beberapa klip orang itu."""
    x = x.copy()
    for s in np.unique(subject):
        x[subject == s] -= x[subject == s].mean((0, 1))
    return x


def scores(y: np.ndarray, logits: np.ndarray) -> dict:
    p = torch.from_numpy(logits).softmax(1).numpy()
    return {"macro_f1": f1_score(y, p.argmax(1), average="macro", labels=range(3), zero_division=0),
            "auroc": roc_auc_score(y, p, multi_class="ovr", average="macro", labels=range(3)),
            "recall": recall_score(y, p.argmax(1), average=None, labels=range(3), zero_division=0).tolist()}


def motion(x: np.ndarray) -> np.ndarray:
    """Perubahan antarframe saja; penampilan tetap (identitas, latar) hilang karena dikurangi."""
    return np.concatenate([x.std(1), np.abs(np.diff(x, axis=1)).mean(1)], 1)[:, None]


def geometry(cache: Path, manifest: Path) -> None:
    """Yaw, pitch, roll, dan jarak mata per frame dari titik wajah, ternormalisasi jarak mata."""
    rows = read_manifest(manifest, "Train", cache) + read_manifest(manifest, "Validation", cache)
    det, t0, out = FaceCropper().detector, time.time(), np.full((len(rows), 16, 5), np.nan, np.float32)
    for n, r in enumerate(rows):
        with np.load(cache_path(cache, r["split"], r["clip_id"])) as z:
            frames = z["frames"]
        for t, f in enumerate(frames):
            found = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))).detections
            if found:
                k = np.array([(p.x, p.y) for p in found[0].keypoints])  # mata, mata, hidung, mulut, telinga x2
                mid, eye = k[:2].mean(0), k[1] - k[0]
                d = np.linalg.norm(eye) + 1e-6
                out[n, t] = [(k[2, 0] - mid[0]) / d, (k[2, 1] - mid[1]) / d, (k[3, 1] - mid[1]) / d,
                             np.arctan2(eye[1], eye[0]), d]
    np.save(FEATURES / "geometry.npy", out)
    print(f"{len(rows)} klip, wajah ada di {np.isfinite(out[..., 0]).mean():.1%} frame, {time.time() - t0:.0f} s")


def inputs() -> dict:
    d = load()
    (x, y, s, _), (xv, yv, _, _) = d["Train"], d["Validation"]
    g = np.load(FEATURES / "geometry.npy")
    miss = np.isnan(g[..., :1]).mean(1)
    g = np.where(np.isnan(g), np.nanmedian(g, (0, 1)), g)  # frame tanpa wajah: nilai tengah + kolom proporsi hilang
    g = np.concatenate([g.mean(1), g.min(1), g.max(1), motion(g)[:, 0], miss], 1)[:, None].astype(np.float32)
    g, gv = g[:len(x)], g[len(x):]
    app, appv = x.mean(1, keepdims=True), xv.mean(1, keepdims=True)
    sets = {"penampilan": (app, appv), "perubahan CNN": (motion(x), motion(xv)), "geometri": (g, gv),
            "penampilan + geometri": (np.concatenate([app, g], 2), np.concatenate([appv, gv], 2))}
    r = {}
    for name, (a, b) in sets.items():
        cfg = dict(**REG, weight=0.5)
        cv = [fit(a[i], y[i], a[j], y[j], seed=k, **cfg) for k in range(3)
              for i, j in GroupKFold(5, shuffle=True, random_state=k).split(a, y, s)]
        r[name] = {"cv_train": summarize(cv), "validation": summarize([fit(a, y, b, yv, seed=k, **cfg) for k in range(3)])}
        show(name, r[name])
    return r


def show(name: str, r: dict) -> None:
    c, v = r["cv_train"], r["validation"]
    print(f"{name:32s} CV f1 {c['val_f1']:.3f}+-{c['val_f1_sd']:.3f} auroc {c['val_auroc']:.3f} gap {c['gap']:.3f} | "
          f"Val f1 {v['val_f1']:.3f} auroc {v['val_auroc']:.3f} gap {v['gap']:.3f} recall "
          f"{np.round(v['val_recall'], 2).tolist()} | {v['seconds']:.0f} s, {v['params']} param", flush=True)


def fit(xtr, ytr, xva, yva, seed=42, epochs=20, keep=False, **over) -> dict:
    """keep=True juga mengembalikan model, normalisasi, dan kurva per epoch.

    Epoch tetap, tanpa memilih epoch terbaik di data uji fold, jadi skornya tidak optimistis."""
    c = {**BASE, **over}
    torch.manual_seed(seed)
    t0 = time.time()
    xtr, xva, y = torch.from_numpy(xtr), torch.from_numpy(xva), torch.from_numpy(ytr)
    mu, sd = xtr.mean((0, 1)), xtr.std((0, 1)) + 1e-6
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    prior = torch.bincount(y, minlength=3) / len(y)
    loss_fn = nn.CrossEntropyLoss(weight=(1 / (3 * prior)) ** c["weight"], label_smoothing=c["smooth"])
    model = Head(xtr.shape[-1], c["pool"], c["hidden"], c["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=c["wd"])
    history = []
    for epoch in range(1, epochs + 1):
        t1 = time.time()
        model.train()
        for i in torch.randperm(len(y)).split(64):
            loss = loss_fn(model(xtr[i]) + c["tau"] * prior.log(), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if keep:
            model.eval()
            with torch.inference_mode():
                row = {"epoch": epoch}
                for k, xx, yy in (("train", xtr, ytr), ("val", xva, yva)):
                    z = model(xx)
                    p = z.argmax(1).numpy()
                    row |= {f"{k}_loss": loss_fn(z, torch.from_numpy(yy)).item(), f"{k}_accuracy": float((p == yy).mean()),
                            f"{k}_macro_f1": f1_score(yy, p, average="macro", labels=range(3), zero_division=0)}
            history.append({**row, "seconds": time.time() - t1})
    seconds = time.time() - t0
    model.eval()
    with torch.inference_mode():
        return {"train": scores(ytr, model(xtr).numpy()), "val": scores(yva, model(xva).numpy()),
                "seconds": seconds, "params": sum(p.numel() for p in model.parameters()),
                **({"model": model, "mu": mu, "sd": sd, "history": history} if keep else {})}


def summarize(runs: list[dict]) -> dict:
    f = {k: np.array([r[k]["macro_f1"] for r in runs]) for k in ("train", "val")}
    return {"train_f1": f["train"].mean(), "val_f1": f["val"].mean(), "val_f1_sd": f["val"].std(),
            "gap": (f["train"] - f["val"]).mean(), "val_auroc": np.mean([r["val"]["auroc"] for r in runs]),
            "val_recall": np.mean([r["val"]["recall"] for r in runs], 0).tolist(),
            "seconds": np.mean([r["seconds"] for r in runs]), "params": runs[0]["params"], "runs": len(runs)}


def load(name: str = "imagenet"):
    d = np.load(FEATURES / f"{name}.npz")
    return {s: (d["x"][d["split"] == s], d["y"][d["split"] == s], d["subject"][d["split"] == s],
                d["clip"][d["split"] == s]) for s in ("Train", "Validation")}


def features(run: Path | None, cache: Path, manifest: Path) -> None:
    rows = read_manifest(manifest, "Train", cache) + read_manifest(manifest, "Validation", cache)
    enc = (load_model(run / "best.pt")[0].encoder if run else PretrainedCNN("mobilenet_v3_small")).eval()
    t0, out = time.time(), []
    with torch.inference_mode():
        for x, _ in DataLoader(ClipDataset(rows, cache), batch_size=16, num_workers=4):
            out.append(enc(x.flatten(0, 1)).view(*x.shape[:2], -1).numpy())
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES / f"{run.name if run else 'imagenet'}.npz", x=np.concatenate(out),
             y=np.array([int(r["label_idx"]) for r in rows]),
             **{k: np.array([r[c] for r in rows]) for k, c in (("split", "split"), ("subject", "subject"),
                                                              ("clip", "clip_id"))})
    print(f"{len(rows)} klip, {time.time() - t0:.0f} s")


def identity_probe(x, subject, clip) -> float:
    """Tebak identitas orang: latih di 70% klip awal tiap orang, uji di 30% klip akhirnya."""
    x, train = x.mean(1), np.zeros(len(x), bool)
    keep = np.isin(subject, [s for s in np.unique(subject) if (subject == s).sum() >= 10])
    for s in np.unique(subject[keep]):
        i = np.flatnonzero(subject == s)
        i = i[np.argsort(clip[i].astype(np.int64))]
        train[i[:int(0.7 * len(i))]] = True
    a, b = keep & train, keep & ~train
    sc = StandardScaler().fit(x[a])
    return LogisticRegression(max_iter=300, C=0.01).fit(sc.transform(x[a]), subject[a]).score(sc.transform(x[b]), subject[b])


def similarity(x, subject, clip) -> dict:
    """Kemiripan kosinus rata-rata setelah rata-rata global dikurangi (0 = tidak mirip)."""
    z = x - x.mean((0, 1))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    order = np.lexsort((clip.astype(np.int64), subject))
    m, s, c = z.mean(1)[order], subject[order], clip[order].astype(np.int64)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    near = (s[1:] == s[:-1]) & (np.diff(c) == 1)
    sim, same = m @ m.T, s[:, None] == s[None]
    off = ~np.eye(len(m), dtype=bool)
    return {"frame dalam satu klip": float((z[:, :-1] * z[:, 1:]).sum(-1).mean()),
            "klip berurutan": float((m[1:] * m[:-1]).sum(1)[near].mean()),
            "orang sama": float(sim[same & off].mean()), "orang berbeda": float(sim[~same].mean())}


def diagnose() -> dict:
    d = load()
    (x, y, s, clip), (xv, yv, sv, _) = d["Train"], d["Validation"]
    r = {"similarity": similarity(x, s, clip)}
    r["identity_probe"] = {"tebakan terbanyak": float(max(np.unique(s, return_counts=True)[1]) / len(s))}
    for name in ("imagenet", "E2", "E3"):
        if (FEATURES / f"{name}.npz").exists():
            r["identity_probe"][name] = identity_probe(load(name)["Train"][0], s, clip)
    for tag, cfg in (("GRU128", {}), ("mean+linear", dict(pool="mean"))):
        r[f"cv_acak {tag}"] = summarize([fit(x[a], y[a], x[b], y[b], **cfg)
                                         for a, b in KFold(5, shuffle=True, random_state=42).split(x)])
        r[f"cv_per_orang {tag}"] = summarize([fit(x[a], y[a], x[b], y[b], **cfg)
                                              for a, b in GroupKFold(5, shuffle=True, random_state=42).split(x, y, s)])
    rng = np.random.default_rng(42)
    r["label_acak GRU128"] = summarize([fit(x, rng.permutation(y), xv, yv)])
    r["label_asli GRU128"] = summarize([fit(x, y, xv, yv)])
    people = np.unique(s)
    r["learning_curve"] = {}
    for n in (10, 20, 40, 70):
        runs = []
        for seed in range(3):
            m = np.isin(s, np.random.default_rng(seed).permutation(people)[:n])
            runs.append(fit(x[m], y[m], xv, yv, seed=seed))
        r["learning_curve"][n] = summarize(runs)
    return r


def fixes() -> dict:
    d = load()
    (x, y, s, _), (xv, yv, sv, _) = d["Train"], d["Validation"]
    xc, xvc = calibrate(x, s), calibrate(xv, sv)
    r = {}
    for name, cfg in FIXES.items():
        a, b = (xc, xvc) if cfg.get("calib") else (x, xv)
        cv = [fit(a[i], y[i], a[j], y[j], seed=seed, **cfg) for seed in range(3)
              for i, j in GroupKFold(5, shuffle=True, random_state=seed).split(a, y, s)]
        r[name] = {"cv_train": summarize(cv), "validation": summarize([fit(a, y, b, yv, seed=k, **cfg) for k in range(3)])}
        show(name, r[name])
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("features", "diagnose", "fixes", "geometry", "inputs"))
    ap.add_argument("--run", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    args = ap.parse_args()
    if args.step == "features":
        return features(args.run, args.cache, args.manifest)
    if args.step == "geometry":
        return geometry(args.cache, args.manifest)
    t0 = time.time()
    r = {"diagnose": diagnose, "fixes": fixes, "inputs": inputs}[args.step]()
    r["total_seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.step}.json").write_text(json.dumps(r, indent=2))
    if args.step == "diagnose":
        print(json.dumps(r, indent=1))
    print(f"total {r['total_seconds']:.0f} s")


if __name__ == "__main__":
    main()
