"""Train the FocusLens Custom CNN baseline from cached clips."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class ClipDataset(Dataset):
    def __init__(self, directory):
        self.examples = []
        for report in sorted(directory.glob("*.json")):
            row = json.loads(report.read_text(encoding="utf-8"))
            if row["status"] == "cached":
                self.examples.append((report.with_suffix(".npz"), int(row["engagement"])))
        if not self.examples:
            raise ValueError(f"No cached clips in {directory}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, label = self.examples[index]
        with np.load(path, allow_pickle=False) as stored:
            frames = torch.from_numpy(stored["frames"]).permute(0, 3, 1, 2)
        return frames, label


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 4))

    def forward(self, clips):
        batch, frames = clips.shape[:2]
        embeddings = self.features(clips.flatten(0, 1))
        pooled = embeddings.reshape(batch, frames, 64).mean(dim=1)
        return self.classifier(pooled)


def run_epoch(model, loader, device, max_batches, optimizer=None, class_weights=None):
    training = optimizer is not None
    model.train(training)
    loss_total, weight_total, seen, steps = 0.0, 0.0, 0, 0
    confusion = torch.zeros(4, 4, dtype=torch.int64)
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            frames, *extra = (inputs,) if torch.is_tensor(inputs) else inputs
            frames = frames.to(device, dtype=torch.float32).div_(255)
            labels = labels.to(device)
            logits = model(frames, *(value.to(device) for value in extra))
            loss = nn.functional.cross_entropy(logits, labels, weight=class_weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            values = (4 * labels + logits.argmax(dim=1)).cpu()
            confusion += torch.bincount(values, minlength=16).reshape(4, 4)
            seen += labels.numel()
            batch_weight = labels.numel() if class_weights is None else class_weights[labels].sum().item()
            loss_total += loss.item() * batch_weight
            weight_total += batch_weight
            steps += 1
            if steps == max_batches:
                break
    true_positive = confusion.diag()
    denominator = confusion.sum(dim=0) + confusion.sum(dim=1)
    return {"loss": loss_total / weight_total, "accuracy": true_positive.sum().item() / seen,
            "macro_f1": (2 * true_positive / denominator.clamp_min(1)).mean().item(),
            "recall_per_class": (true_positive / confusion.sum(dim=1).clamp_min(1)).tolist(),
            "samples": seen, "steps": steps, "confusion_matrix": confusion.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.max_batches < 0:
        parser.error("Batch size and epochs must be positive and max-batches nonnegative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = torch.device(args.device)
    train = DataLoader(ClipDataset(args.cache / "Train"), batch_size=args.batch_size, shuffle=True)
    validation = DataLoader(ClipDataset(args.cache / "Validation"), batch_size=args.batch_size)
    model = BaselineCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best = -1
    history = []
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        metrics = {"epoch": epoch, "train": run_epoch(model, train, device, args.max_batches, optimizer),
                   "validation": run_epoch(model, validation, device, args.max_batches)}
        metrics["seconds"] = round(perf_counter() - started, 3)
        history.append(metrics)
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                      "config": config, "history": history}
        torch.save(checkpoint, args.output / "latest.pt")
        if metrics["validation"]["macro_f1"] > best:
            best = metrics["validation"]["macro_f1"]
            torch.save(checkpoint, args.output / "best.pt")
        (args.output / "history.json").write_text(json.dumps({
            "config": config, "torch": str(torch.__version__), "history": history,
        }, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
