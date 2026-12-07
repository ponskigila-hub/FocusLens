"""Join cached landmark summaries to FocusLens clips by their archive names."""

import hashlib
import json

import torch


class LandmarkDataset:
    def __init__(self, dataset, rows, split):
        by_name = {row["archive"]: row for row in rows if row["split"] == split}
        expected = {path.name for path, _ in dataset.examples}
        if set(by_name) != expected:
            raise ValueError(f"{split} landmark rows differ from the frame cache.")
        vectors = []
        for path, label in dataset.examples:
            row = by_name[path.name]
            if row["label"] != label:
                raise ValueError(f"Landmark label mismatch for {path.name}")
            vectors.append(row["vector"])
        self.dataset = dataset
        self.vectors = torch.tensor(vectors, dtype=torch.float32)
        if (self.vectors.shape != (len(dataset), 9) or not torch.isfinite(self.vectors).all()
                or not ((self.vectors[:, -1] >= 0) & (self.vectors[:, -1] <= 1)).all()):
            raise ValueError(f"{split} landmark features have an invalid shape or values.")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        frames, label = self.dataset[index]
        return (frames, self.vectors[index]), label


def load_landmark_data(path, cache, train, validation):
    content = path.read_bytes()
    artifact = json.loads(content)
    rows = artifact["rows"]
    if (artifact["cache_id"] != cache.name or len(rows) != len(train) + len(validation)
            or len({(row["split"], row["archive"]) for row in rows}) != len(rows)):
        raise ValueError("Landmark features differ from the requested cache.")
    train = LandmarkDataset(train, rows, "Train")
    validation = LandmarkDataset(validation, rows, "Validation")
    valid = train.vectors[train.vectors[:, -1] > 0, :-1]
    if not len(valid):
        raise ValueError("No Train clips have usable landmarks.")
    return train, validation, valid.mean(0), valid.std(0, correction=0).clamp_min(1e-5), hashlib.sha256(content).hexdigest()
