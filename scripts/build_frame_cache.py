"""Build a resumable frame cache with per-clip outcomes and versioned directories."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from time import perf_counter

import cv2
import numpy as np

import smoke_preprocess as preprocess


def build(root, audit, output, splits, limit, workers=1):
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError(f"Could not load {cascade}")
    fingerprint = hashlib.sha256()
    for path in (audit, cascade, Path(preprocess.__file__), Path(__file__)):
        fingerprint.update(path.read_bytes())
    fingerprint.update(f"{cv2.__version__}:{np.__version__}".encode())
    cache_root = output / fingerprint.hexdigest()[:16]
    started = perf_counter()
    counts = Counter()
    with audit.open(encoding="utf-8", newline="") as source:
        rows = [row for row in csv.DictReader(source)
                if row["split"] in splits and row["status"] == "eligible"]
    if limit:
        # Keep limited runs representative of every requested split and class.
        rows = [row for split in splits for label in "0123"
                for row in [item for item in rows if item["split"] == split
                            and item["engagement"] == label][:limit]]
    worker_state = local()

    def cache_clip(row):
        source = root / row["video_path"]
        destination = cache_root / row["split"] / f"{row['clip_id']}.npz"
        report = destination.with_suffix(".json")
        info = source.stat() if source.is_file() else None
        stamp = [info.st_size, info.st_mtime_ns] if info else None
        if report.is_file():
            previous = json.loads(report.read_text(encoding="utf-8"))
            if (previous["source_stamp"] == stamp
                    and (previous["status"] != "cached" or destination.is_file())):
                return f"reused_{previous['status']}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if info:
            try:
                if not hasattr(worker_state, "detector"):
                    worker_state.detector = cv2.CascadeClassifier(str(cascade))
                stats, frames, observed = preprocess.build_sequence(source, worker_state.detector)
            except cv2.error as error:
                stats, frames = {"status": "opencv_error", "error": str(error)}, None
        else:
            stats, frames = {"status": "missing_video"}, None
        if frames is not None:
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, frames=frames, observed=observed)
            temporary.replace(destination)
        elif destination.is_file():
            destination.unlink()
        temporary_report = report.with_suffix(".tmp")
        temporary_report.write_text(json.dumps({
            **row, **stats, "source_stamp": stamp,
        }, indent=2) + "\n", encoding="utf-8")
        temporary_report.replace(report)
        return stats["status"]

    if workers > 1:
        cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, status in enumerate(executor.map(cache_clip, rows), 1):
            counts[status] += 1
            if index % 100 == 0:
                print(f"{index}/{len(rows)} clips", flush=True)
    return {"cache": str(cache_root), "splits": splits, "limit_per_class": limit,
            "clips": len(rows), "seconds": round(perf_counter() - started, 2), "counts": dict(counts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    parser.add_argument("--audit", type=Path, default=Path("data/processed/audit/decode.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/frame_cache"))
    parser.add_argument("--splits", nargs="+", choices=("Train", "Validation", "Test"),
                        default=("Train", "Validation"))
    parser.add_argument("--limit-per-class", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.limit_per_class < 0:
        parser.error("--limit-per-class must be nonnegative")
    if args.workers < 1:
        parser.error("--workers must be positive")
    print(json.dumps(build(args.root, args.audit, args.output, args.splits, args.limit_per_class,
                           args.workers), indent=2))
