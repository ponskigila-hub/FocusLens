"""Measure eyes and head orientation on cached FocusLens Train/Validation clips."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mediapipe as mp
import numpy as np


EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
NAMES = ("left_eye_open", "right_eye_open", "head_normal_x", "head_normal_y")
SPLITS = ("Train", "Validation")


def frame_features(result):
    if not result.face_landmarks or not result.facial_transformation_matrixes:
        return None
    points = np.array([(point.x, point.y) for point in result.face_landmarks[0]], dtype=np.float32)
    openness = []
    for indices in EYES:
        p = points[list(indices)]
        width = np.linalg.norm(p[0] - p[3])
        if width < 1e-6:
            return None
        openness.append((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * width))
    normal = np.asarray(result.facial_transformation_matrixes[0])[:3, 2]
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        return None
    values = np.array([*openness, *(normal[:2] / norm)], dtype=np.float32)
    return values if np.isfinite(values).all() else None


def extract_group(jobs, asset, worker):
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(asset.resolve())),
        output_facial_transformation_matrixes=True,
    )
    rows = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for index, (archive, metadata) in enumerate(jobs, 1):
            with np.load(archive, allow_pickle=False) as cached:
                frames, observed = cached["frames"], cached["observed"]
            features = []
            for frame in frames[observed]:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                values = frame_features(detector.detect(image))
                if values is not None:
                    features.append(values)
            if features:
                values = np.stack(features)
                vector = np.concatenate([values.mean(axis=0), values.std(axis=0)]).tolist()
            else:
                vector = [0.0] * (2 * len(NAMES))
            rows.append({
                "split": metadata["split"], "label": int(metadata["engagement"]),
                "archive": archive.name, "participant_id": metadata["participant_id"],
                "vector": [*vector, len(features) / len(frames)], "frames_valid": len(features),
                "frames_examined": int(observed.sum()),
            })
            if index % 200 == 0:
                print(f"Worker {worker}: {index}/{len(jobs)} clips", flush=True)
    return rows


def build(cache, asset, workers):
    started = perf_counter()
    jobs = []
    for split in SPLITS:
        for report in sorted((cache / split).glob("*.json")):
            metadata = json.loads(report.read_text(encoding="utf-8"))
            if metadata["status"] == "cached":
                jobs.append((report.with_suffix(".npz"), metadata))
    if not jobs or {metadata["split"] for _, metadata in jobs} != set(SPLITS):
        raise ValueError("Provide a cache with both Train and Validation clips.")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(extract_group, jobs[i::workers], asset, i + 1) for i in range(workers)]
        rows = [row for future in futures for row in future.result()]
    rows.sort(key=lambda row: (row["split"], row["archive"]))
    coverage = {}
    for split in SPLITS:
        split_coverage = {}
        for label in range(4):
            same_class = [row for row in rows if row["split"] == split and row["label"] == label]
            totals = Counter()
            for row in same_class:
                totals.update(clips=1, clips_with_landmarks=int(row["frames_valid"] > 0),
                              frames_valid=row["frames_valid"], frames_examined=row["frames_examined"])
            split_coverage[str(label)] = dict(totals)
        coverage[split] = split_coverage
    return {
        "cache_id": cache.name, "mediapipe": mp.__version__,
        "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "feature_names": [*(f"{name}_mean" for name in NAMES), *(f"{name}_std" for name in NAMES), "coverage"],
        "processing_seconds": round(perf_counter() - started, 3), "coverage_by_class": coverage, "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists() or not args.asset.is_file():
        parser.error("Provide positive workers, an existing model asset, and a new output path.")
    artifact = build(args.cache, args.asset, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in artifact.items() if key != "rows"}, indent=2))
