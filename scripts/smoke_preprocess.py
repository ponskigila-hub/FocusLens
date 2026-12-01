"""Decode a balanced DAiSEE subset and verify its face-frame cache on CPU."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


FRAMES = 16
SIZE = 112
MIN_FACES = 8


def sample_rows(manifest, per_class):
    groups = defaultdict(list)
    with manifest.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] in ("Train", "Validation") and row["status"] == "eligible":
                groups[row["split"], row["engagement"]].append(row)
    rng = random.Random(42)
    for split in ("Train", "Validation"):
        for label in "0123":
            rows = sorted(groups[split, label], key=lambda row: row["clip_id"])
            if len(rows) < per_class:
                raise ValueError(f"{split} class {label} has fewer than {per_class} eligible clips")
            yield from rng.sample(rows, per_class)


def decode_faces(path, detector):
    capture = cv2.VideoCapture(str(path))
    crops = {}
    decoded = 0
    previous = None
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < FRAMES:
            return crops, decoded
        for slot, index in enumerate(np.linspace(0, count - 1, FRAMES, dtype=int)):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                continue
            ok, frame = capture.read()
            if not ok:
                continue
            decoded += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            if previous is None and len(boxes):
                previous = max(boxes, key=lambda box: int(box[2]) * int(box[3]))
                box = previous
            elif previous is not None:
                px, py, pw, ph = map(int, previous)
                nearby = [
                    candidate for candidate in boxes
                    if abs((candidate[0] + candidate[2] / 2) - (px + pw / 2)) <= pw / 2
                    and abs((candidate[1] + candidate[3] / 2) - (py + ph / 2)) <= ph / 2
                ]
                if not nearby:
                    continue
                box = min(nearby, key=lambda candidate: np.linalg.norm(candidate - previous))
                previous = box
            else:
                continue
            x, y, w, h = map(int, box)
            margin = round(0.15 * max(w, h))
            crop = frame[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops[slot] = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    finally:
        capture.release()
    return crops, decoded


def build_sequence(path, detector):
    crops, decoded = decode_faces(path, detector)
    stats = {"decoded_frames": decoded, "detected_faces": len(crops)}
    if decoded < FRAMES or len(crops) < MIN_FACES:
        status = "decode_failure" if decoded < FRAMES else "insufficient_faces"
        return {"status": status, **stats}, None, None
    observed = np.array([index in crops for index in range(FRAMES)], dtype=bool)
    sequence = np.stack([
        crops[min(crops, key=lambda found: abs(found - index))]
        for index in range(FRAMES)
    ])
    return {"status": "cached", **stats}, sequence, observed


def run(root, manifest, output, per_class):
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError(f"Could not load face detector: {cascade}")
    output.mkdir(parents=True, exist_ok=True)
    report = []
    for row in sample_rows(manifest, per_class):
        entry = {key: row[key] for key in ("split", "clip_id", "engagement")}
        report.append(entry)
        try:
            stats, sequence, observed = build_sequence(root / row["video_path"], detector)
        except cv2.error as error:
            entry.update(status="opencv_error", error=str(error))
            continue
        entry.update(stats)
        if sequence is None:
            continue
        cache = output / f"{row['split']}_{Path(row['clip_id']).stem}.npz"
        np.savez_compressed(cache, frames=sequence, observed=observed)
        with np.load(cache, allow_pickle=False) as data:
            frames = data["frames"]
            if (frames.shape != (FRAMES, SIZE, SIZE, 3) or frames.dtype != np.uint8
                    or not np.array_equal(frames, sequence) or not np.array_equal(data["observed"], observed)):
                raise RuntimeError(f"Cache round-trip failed: {cache}")
        entry.update(status="cache_verified", cache=cache.name)
    result = {
        "settings": {"cache_format": 1, "seed": 42, "samples_per_split_class": per_class,
                     "frames": FRAMES, "size": SIZE, "min_faces": MIN_FACES,
                     "opencv": cv2.__version__, "numpy": np.__version__,
                     "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        "counts": dict(Counter(entry["status"] for entry in report)),
        "clips": report,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["counts"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/smoke/v1"))
    parser.add_argument("--per-class", type=int, default=3)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    result = run(args.root, args.manifest, args.output, args.per_class)
    if not result["counts"].get("cache_verified"):
        parser.exit(1, f"No cache verified. See {args.output / 'report.json'}.\n")


if __name__ == "__main__":
    main()
