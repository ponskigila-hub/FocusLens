"""Cache split-safe ImageNet embeddings for participant-grouped binary experiments."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .train_b0 import ClipDataset
from .train_mobilenet import MobileNetClipClassifier, WEIGHTS


@torch.inference_mode()
def encode(model, dataset, batch_size, split):
    means, changes, labels = [], [], []
    for batch, (frames, targets) in enumerate(DataLoader(dataset, batch_size=batch_size), 1):
        embeddings = model.frame_embeddings(frames.float().div_(255))
        means.append(embeddings.mean(dim=1).numpy())
        changes.append(torch.cat((embeddings.std(dim=1, correction=0),
                                  embeddings.diff(dim=1).abs().mean(dim=1)), dim=1).numpy())
        labels.append(targets.ge(2).numpy().astype(np.int64))
        if batch % 50 == 0:
            print(f"{split} · encoded {min(batch * batch_size, len(dataset))}/{len(dataset)} clips", flush=True)
    return np.concatenate(means), np.concatenate(changes), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/manifest.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new output file and a positive batch size.")
    with args.manifest.open(encoding="utf-8", newline="") as source:
        manifest = {(row["split"], row["clip_id"]): row for row in csv.DictReader(source)
                    if row["status"] == "eligible" and row["split"] in ("Train", "Validation")}

    started = perf_counter()
    model = MobileNetClipClassifier(0, weights=WEIGHTS).eval().to(memory_format=torch.channels_last)
    arrays = {}
    for split in ("Train", "Validation"):
        dataset = ClipDataset(args.cache / split)
        rows = [manifest[split, file.stem] for file, _ in dataset.examples]
        if any(int(row["engagement"]) != label for row, (_, label) in zip(rows, dataset.examples, strict=True)):
            raise ValueError(f"{split} cache labels differ from the manifest.")
        mean, change, labels = encode(model, dataset, args.batch_size, split)
        prefix = split.lower()
        arrays.update({f"{prefix}_mean": mean, f"{prefix}_temporal": change, f"{prefix}_labels": labels,
                       f"{prefix}_groups": np.array([row["participant_id"] for row in rows])})
    if set(arrays["train_groups"]) & set(arrays["validation_groups"]):
        raise ValueError("Participant overlap across Train and Validation.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez(output, **arrays, weights=WEIGHTS.name, cache=args.cache.name)
    print(f"Saved {args.output} in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
