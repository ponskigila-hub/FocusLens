"""E6: fusi penampilan (CNN beku) dan perilaku wajah. Test tidak pernah dibaca di sini.

python -m focuslens.fusion cv       # pilih konfigurasi dengan CV per orang di Train
python -m focuslens.fusion train    # latih konfigurasi terpilih, seed 42/43/44 -> runs/E6*
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from focuslens.landmarks import DIM, FEATURES, summarize
from focuslens.models import FusionNet, count_params
from focuslens.overfit import OUT, fit, load, show
from focuslens.overfit import summarize as average

CFG = dict(dropout=0.5, wd=0.05, smooth=0.1, weight=0.5)  # sama dengan E5
# indeks fitur per frame (urutan blendshape MediaPipe)
GROUPS = {"alis": range(1, 6), "mata": range(9, 23), "mulut, rahang, pipi, hidung": [*range(6, 9), *range(23, 52)],
          "sudut kepala": range(52, 55), "posisi wajah": range(55, 58)}


def behavior(split: str, clips: np.ndarray, path: Path = FEATURES / "landmarks.npz") -> np.ndarray:
    """Statistik perilaku, urut sesuai `clips`."""
    with np.load(path) as d:
        m = d["split"] == split
        pos = {c: i for i, c in enumerate(d["clip"][m])}
        return summarize(d["x"][m][[pos[str(c)] for c in clips]])


def data():
    d = load()
    out = {}
    for s in ("Train", "Validation"):
        x, y, subject, clip = d[s]
        out[s] = (x.mean(1), behavior(s, clip), y, subject)
    return out["Train"], out["Validation"]


def cross_validate(a, b, y, s, yv, **cfg) -> dict:
    a, b = a[:, None], b[:, None]
    cv = [fit(a[i], y[i], a[j], y[j], seed=k, **CFG, **cfg) for k in range(3)
          for i, j in GroupKFold(5, shuffle=True, random_state=k).split(a, y, s)]
    return {"cv_train": average(cv), "validation": average([fit(a, y, b, yv, seed=k, **CFG, **cfg) for k in range(3)])}


def cv() -> None:
    (c, f, y, s), (cv_, fv, yv, _) = data()
    both, bothv = np.hstack([c, f]), np.hstack([cv_, fv])
    lin = dict(pool="mean")
    jobs = {"penampilan": (c, cv_, lin), "perilaku": (f, fv, lin), "fusi linear": (both, bothv, lin),
            "fusi MLP16": (both, bothv, dict(pool="mlp", hidden=16)),
            "fusi MLP64": (both, bothv, dict(pool="mlp", hidden=64)),
            "perilaku MLP32": (f, fv, dict(pool="mlp", hidden=32))}
    for name, idx in GROUPS.items():  # buang satu kelompok dari fitur perilaku
        drop = [k * DIM + i for k in range(5) for i in idx]
        jobs[f"perilaku tanpa {name}"] = (np.delete(f, drop, 1), np.delete(fv, drop, 1), lin)
    r, t0 = {}, time.time()
    for name, (a, b, cfg) in jobs.items():
        r[name] = cross_validate(a, b, y, s, yv, **cfg)
        show(name, r[name])
    r["total_seconds"] = time.time() - t0
    (OUT / "fusion_cv.json").write_text(json.dumps(r, indent=2))


def train(pool: str, hidden: int) -> None:
    (c, f, y, _), (cv_, fv, yv, _) = data()
    a, b = np.hstack([c, f])[:, None], np.hstack([cv_, fv])[:, None]
    for seed in (42, 43, 44):
        r = fit(a, y, b, yv, seed=seed, keep=True, pool=pool, hidden=hidden, **CFG)
        net = FusionNet(pool, hidden)
        net.mu.copy_(r["mu"])
        net.sd.copy_(r["sd"])
        net.head.load_state_dict(r["model"].state_dict())
        total = count_params(net)[0]
        cfg = {"exp": "E6", "backbone": "mobilenet_v3_small (beku)", "temporal": "mean + statistik perilaku",
               "behavior": True, "pool": pool, "hidden": hidden, "class_weight": "sqrt", "augment": False, "seed": seed,
               "epochs": len(r["history"]), "batch": 64, "lr": 1e-3, **CFG, "device": platform.processor(),
               "torch": str(torch.__version__), "params_total": total, "params_trainable": r["params"]}
        out = Path("runs/E6" if seed == 42 else f"runs/seeds/E6-s{seed}")
        out.mkdir(parents=True, exist_ok=True)
        last = r["history"][-1]
        # epoch terakhir dipakai apa adanya; tidak dipilih dari Validation seperti B0-E5
        summary = {"best_val_macro_f1": last["val_macro_f1"], "best_epoch": last["epoch"],
                   "epochs_run": last["epoch"], "train_seconds": r["seconds"]}
        torch.save({"model": net.state_dict(), "config": cfg, "epoch": last["epoch"]}, out / "best.pt")
        for name, obj in (("config", cfg), ("history", r["history"]), ("summary", summary)):
            (out / f"{name}.json").write_text(json.dumps(obj, indent=2))
        print(seed, json.dumps(summary), "AUROC", round(r["val"]["auroc"], 4), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("cv", "train"))
    ap.add_argument("--pool", choices=("mean", "mlp"), default="mean")
    ap.add_argument("--hidden", type=int, default=32)
    args = ap.parse_args()
    cv() if args.step == "cv" else train(args.pool, args.hidden)


if __name__ == "__main__":
    main()
