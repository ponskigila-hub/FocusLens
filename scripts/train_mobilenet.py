"""Train M0, M1, or M2 on DAiSEE clips with a shared MobileNetV3-Small."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

if __package__:
    from .train_b0 import ClipDataset, run_epoch
else:
    from train_b0 import ClipDataset, run_epoch


WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
EXPERIMENTS = {"M0": (0, False), "M1": (2, False), "M2": (2, True)}


class MobileNetClipClassifier(nn.Module):
    def __init__(self, trainable_blocks, weights=None):
        super().__init__()
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.classifier = nn.Linear(backbone.classifier[0].in_features, 4)
        self.frozen_blocks = len(self.features) - trainable_blocks
        for block in self.features[:self.frozen_blocks]:
            block.requires_grad_(False)
        transform = WEIGHTS.transforms()
        self.register_buffer("mean", torch.tensor(transform.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(transform.std).view(1, 3, 1, 1))
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen BatchNorm statistics unchanged during fine-tuning.
        for block in self.features[:self.frozen_blocks]:
            block.eval()
        return self

    def forward(self, clips):
        batch, frames = clips.shape[:2]
        frames_rgb = (clips.flatten(0, 1) - self.mean) / self.std
        embeddings = self.pool(self.features(frames_rgb)).reshape(batch, frames, -1)
        return self.classifier(embeddings.mean(dim=1))


def train(args):
    torch.manual_seed(args.seed)
    trainable_blocks, weighted = EXPERIMENTS[args.experiment]
    device = torch.device(args.device)
    train_data = ClipDataset(args.cache / "Train")
    validation_data = ClipDataset(args.cache / "Validation")
    counts = torch.bincount(torch.tensor([label for _, label in train_data.examples]), minlength=4)
    if counts.numel() != 4 or not counts.all():
        raise ValueError("Train cache must contain labels 0–3 and at least one clip per class.")
    class_weights = counts.sum() / (4 * counts) if weighted else None
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(validation_data, batch_size=args.batch_size)
    model = MobileNetClipClassifier(trainable_blocks, weights=WEIGHTS).to(device)
    optimizer = torch.optim.Adam([
        {"params": model.classifier.parameters(), "lr": 0.001},
        {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 0.0001},
    ])
    config = {
        **vars(args), "cache": str(args.cache), "output": str(args.output),
        "pretrained_weights": WEIGHTS.name, "trainable_backbone_blocks": trainable_blocks,
        "train_class_counts": counts.tolist(),
        "class_weights": class_weights.tolist() if weighted else None,
        "classifier_lr": 0.001, "backbone_lr": 0.0001,
    }
    if weighted:
        class_weights = class_weights.to(device)
    history = []
    best = -1.0
    args.output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        train_metrics = run_epoch(model, loader, device, args.max_batches, optimizer, class_weights)
        # Use the same unweighted validation loss and metrics for all experiments.
        validation_metrics = run_epoch(model, validation, device, args.max_batches)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        metrics = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics,
                   "seconds": round(perf_counter() - started, 3)}
        if device.type == "cuda":
            metrics.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
        history.append(metrics)
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "config": config, "epoch": epoch, "history": history}
        torch.save(checkpoint, args.output / "latest.pt")
        if validation_metrics["macro_f1"] > best:
            best = validation_metrics["macro_f1"]
            torch.save(checkpoint, args.output / "best.pt")
        (args.output / "history.json").write_text(json.dumps({
            "config": config, "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "history": history,
        }, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.max_batches < 0:
        parser.error("Batch size and epochs must be positive and max-batches nonnegative.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    train(args)


if __name__ == "__main__":
    main()
