"""Train a FocusLens MobileNetV3-Small experiment on DAiSEE clips."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms.v2 import functional as TF
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

if __package__:
    from .landmark_dataset import load_landmark_data
    from .train_b0 import ClipDataset, run_epoch
else:
    from landmark_dataset import load_landmark_data
    from train_b0 import ClipDataset, run_epoch


WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
EXPERIMENTS = {
    "M0": (0, False), "M1": (2, False), "M2": (2, True), "M3": (2, False),
    "M4": (2, True), "M5": (2, True), "M6": (2, True),
}
# M6 = M2 + Train-only augmentation, one random draw per clip so all 16 frames change together.
AUGMENTATION = {"crop_scale": (0.85, 1.0), "brightness": (0.7, 1.3), "contrast": (0.8, 1.2),
                "blur_probability": 0.3, "blur_sigma": 1.0, "hflip_probability": 0.5}


def augment_clip(frames):
    """frames: uint8 [T, 3, H, W]; returns uint8 with the same shape."""
    a = AUGMENTATION
    side = frames.shape[-1]
    crop = int(side * torch.empty(1).uniform_(*a["crop_scale"]).item())
    top, left = torch.randint(0, side - crop + 1, (2,)).tolist()
    clip = TF.resized_crop(frames.float() / 255, top, left, crop, crop, [side, side], antialias=True)
    clip = TF.adjust_brightness(clip, torch.empty(1).uniform_(*a["brightness"]).item())
    clip = TF.adjust_contrast(clip, torch.empty(1).uniform_(*a["contrast"]).item())
    if torch.rand(1).item() < a["blur_probability"]:
        clip = TF.gaussian_blur(clip, [7, 7], [a["blur_sigma"]] * 2)
    if torch.rand(1).item() < a["hflip_probability"]:
        clip = TF.horizontal_flip(clip)
    return (clip.clamp(0, 1) * 255).round().to(torch.uint8)


class AugmentedClips(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.examples = dataset.examples

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        frames, label = self.dataset[index]
        return augment_clip(frames), label
M4_GRU_HIDDEN_SIZE = 64


class MobileNetClipClassifier(nn.Module):
    def __init__(self, trainable_blocks, weights=None, *, gru_hidden_size=None, use_landmarks=False):
        super().__init__()
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.pool = backbone.avgpool
        embedding_size = backbone.classifier[0].in_features
        self.gru = (nn.GRU(embedding_size, gru_hidden_size, batch_first=True)
                    if gru_hidden_size is not None else None)
        self.classifier = nn.Linear(gru_hidden_size or embedding_size, 4)
        self.landmark_classifier = nn.Linear(9, 4, bias=False) if use_landmarks else None
        if use_landmarks:
            nn.init.zeros_(self.landmark_classifier.weight)
            self.register_buffer("landmark_mean", torch.zeros(8))
            self.register_buffer("landmark_std", torch.ones(8))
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

    def frame_embeddings(self, clips):
        batch, frames = clips.shape[:2]
        frames_rgb = (clips.flatten(0, 1) - self.mean) / self.std
        return self.pool(self.features(frames_rgb)).reshape(batch, frames, -1)

    def forward(self, clips, landmarks=None):
        embeddings = self.frame_embeddings(clips)
        if self.gru is not None:
            _, hidden = self.gru(embeddings)
            return self.classifier(hidden[-1])
        logits = self.classifier(embeddings.mean(dim=1))
        if self.landmark_classifier is not None:
            if landmarks is None:
                raise ValueError("M5 requires landmark features for each clip.")
            coverage = landmarks[:, -1:]
            normalized = (landmarks[:, :-1] - self.landmark_mean) / self.landmark_std
            normalized = torch.where(coverage > 0, normalized, 0.0)
            logits = logits + self.landmark_classifier(torch.cat((normalized, coverage), dim=1))
        return logits


def train(args):
    torch.manual_seed(args.seed)
    trainable_blocks, weighted = EXPERIMENTS[args.experiment]
    device = torch.device(args.device)
    train_data = ClipDataset(args.cache / "Train")
    validation_data = ClipDataset(args.cache / "Validation")
    train_labels = torch.tensor([label for _, label in train_data.examples])
    counts = torch.bincount(train_labels, minlength=4)
    if counts.numel() != 4 or not counts.all():
        raise ValueError("Train cache must contain labels 0–3 and at least one clip per class.")
    class_weights = counts.sum() / (4 * counts) if weighted else None
    use_landmarks = args.experiment == "M5"
    if use_landmarks:
        train_data, validation_data, landmark_mean, landmark_std, feature_sha = load_landmark_data(
            args.landmark_features, args.cache, train_data, validation_data)
    if args.experiment == "M6":
        train_data = AugmentedClips(train_data)
    sampler = None
    sampler_generator = torch.Generator().manual_seed(args.seed)
    if args.experiment == "M3":
        sample_weights = counts.double().rsqrt()[train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(train_data), replacement=True,
                                        generator=sampler_generator)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=sampler is None,
                        sampler=sampler, generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(validation_data, batch_size=args.batch_size)
    gru_hidden_size = M4_GRU_HIDDEN_SIZE if args.experiment == "M4" else None
    model = MobileNetClipClassifier(trainable_blocks, weights=WEIGHTS,
                                    gru_hidden_size=gru_hidden_size, use_landmarks=use_landmarks).to(device)
    head_parameters = list(model.classifier.parameters())
    if model.gru is not None:
        head_parameters.extend(model.gru.parameters())
    if use_landmarks:
        model.landmark_mean.copy_(landmark_mean)
        model.landmark_std.copy_(landmark_std)
        head_parameters.extend(model.landmark_classifier.parameters())
    optimizer = torch.optim.Adam([
        {"params": head_parameters, "lr": 0.001},
        {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 0.0001},
    ])
    config = {
        **vars(args), "cache": str(args.cache), "output": str(args.output),
        "pretrained_weights": WEIGHTS.name, "trainable_backbone_blocks": trainable_blocks,
        "train_class_counts": counts.tolist(),
        "class_weights": class_weights.tolist() if weighted else None,
        "classifier_lr": 0.001, "backbone_lr": 0.0001,
    }
    if args.experiment == "M6":
        config["augmentation"] = AUGMENTATION
    if sampler is not None:
        config["sampling"] = "inverse_sqrt_train_frequency"
    if gru_hidden_size is not None:
        config["gru_hidden_size"] = gru_hidden_size
        config["cpu_threads"] = torch.get_num_threads()
    if use_landmarks:
        config["landmark_features"] = str(args.landmark_features)
        config["landmark_features_sha256"] = feature_sha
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
    parser.add_argument("--landmark-features", type=Path)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.max_batches < 0:
        parser.error("Batch size and epochs must be positive and max-batches nonnegative.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if (args.experiment == "M5") != (args.landmark_features is not None):
        parser.error("--landmark-features is required for M5 and only used by M5.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    train(args)


if __name__ == "__main__":
    main()
