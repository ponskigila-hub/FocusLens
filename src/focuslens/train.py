"""Latih satu skenario eksperimen.

python -m focuslens.train --exp E2 --cache data/processed/cache --out runs/E2
"""
import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from focuslens.dataset import ClipDataset, read_manifest
from focuslens.labels import CLASSES
from focuslens.models import FocusNet, count_params

# Tiap skenario mengubah satu variabel dari skenario sebelumnya.
EXPERIMENTS = {
    "B0": dict(backbone="scratch", temporal="mean", class_weight=False, augment=False),
    "E1": dict(backbone="mobilenet_v3_small", temporal="mean", class_weight=False, augment=False),
    "E2": dict(backbone="mobilenet_v3_small", temporal="gru", class_weight=False, augment=False),
    "E3": dict(backbone="mobilenet_v3_small", temporal="gru", class_weight=True, augment=True),
    # ablasi E3: class weight dan augmentasi diuji terpisah, masing-masing satu perubahan dari E2
    "E3a": dict(backbone="mobilenet_v3_small", temporal="gru", class_weight=True, augment=False),
    "E3b": dict(backbone="mobilenet_v3_small", temporal="gru", class_weight=False, augment=True),
    "E4": dict(backbone="efficientnet_b0", temporal="gru", class_weight=True, augment=True),
    # E3 tanpa GRU, regularisasi lebih kuat, bobot kelas diredam
    "E5": dict(backbone="mobilenet_v3_small", temporal="mean", class_weight="sqrt", augment=True,
               dropout=0.5, weight_decay=0.05, label_smoothing=0.1),
}


def class_weights(labels: list[int]) -> torch.Tensor:
    counts = Counter(labels)
    n, k = len(labels), len(CLASSES)
    return torch.tensor([n / (k * counts.get(c, 1)) for c in range(k)], dtype=torch.float32)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    model.train(optimizer is not None)
    total, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=scaler is not None):
                logits = model(x)
                loss = loss_fn(logits, y)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total += loss.item() * len(y)
            ys += y.tolist()
            ps += logits.argmax(1).tolist()
    return {"loss": total / len(ys), "macro_f1": f1_score(ys, ps, average="macro", labels=range(len(CLASSES))),
            "accuracy": accuracy_score(ys, ps)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=EXPERIMENTS)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="ambil N klip per split untuk uji cepat")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} sudah berisi; pakai folder output baru")
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = EXPERIMENTS[args.exp]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = {s: read_manifest(args.manifest, s, args.cache) for s in ("Train", "Validation")}
    if args.limit:
        rows = {s: r[:args.limit] for s, r in rows.items()}
    train_ds = ClipDataset(rows["Train"], args.cache, augment=cfg["augment"])
    val_ds = ClipDataset(rows["Validation"], args.cache)
    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = FocusNet(cfg["backbone"], cfg["temporal"], dropout=cfg.get("dropout", 0.2)).to(device)
    backbone = [p for p in model.encoder.parameters() if p.requires_grad]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    # CNN dari nol dilatih penuh dengan LR utama; backbone pretrained memakai LR kecil.
    groups = ([{"params": backbone + rest, "lr": args.lr}] if cfg["backbone"] == "scratch"
              else [{"params": backbone, "lr": args.backbone_lr}, {"params": rest, "lr": args.lr}])
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 1e-4))
    weight = class_weights(train_ds.labels).to(device) if cfg["class_weight"] else None
    if cfg["class_weight"] == "sqrt":
        weight = weight.sqrt()
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.get("label_smoothing", 0.0))
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    total, trainable = count_params(model)
    config = {**vars(args), **cfg, "manifest": str(args.manifest), "cache": str(args.cache), "out": str(args.out),
              "device": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
              "torch": str(torch.__version__), "params_total": total, "params_trainable": trainable,
              "train_clips": len(train_ds), "val_clips": len(val_ds),
              "train_classes": dict(Counter(CLASSES[i] for i in train_ds.labels)),
              "class_weights": weight.tolist() if weight is not None else None}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps({k: config[k] for k in ("exp", "device", "params_total", "params_trainable",
                                             "train_clips", "val_clips")}))

    history, best, stale, start = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_dl, loss_fn, device, optimizer, scaler)
        va = run_epoch(model, val_dl, loss_fn, device)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
                        **{f"val_{k}": v for k, v in va.items()}, "seconds": time.time() - t0})
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
        improved = va["macro_f1"] > best
        if improved:
            best, stale = va["macro_f1"], 0
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, args.out / "best.pt")
        else:
            stale += 1
        print(f"epoch {epoch:2d}  train loss {tr['loss']:.4f} f1 {tr['macro_f1']:.4f}  "
              f"val loss {va['loss']:.4f} f1 {va['macro_f1']:.4f} acc {va['accuracy']:.4f}  "
              f"{time.time() - t0:.0f}s{'  *' if improved else ''}", flush=True)
        if stale >= args.patience:
            print(f"early stop: {args.patience} epoch tanpa perbaikan")
            break
    summary = {"best_val_macro_f1": best, "best_epoch": max(history, key=lambda h: h["val_macro_f1"])["epoch"],
               "epochs_run": len(history), "train_seconds": time.time() - start}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
