"""Reconcile eligible clips in the requested splits with their frame cache."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from scripts.smoke_preprocess import FRAMES, MIN_FACES, SIZE


def audit_cache(cache, manifest, selected_splits=("Train", "Validation")):
    splits = {
        split: {str(label): Counter() for label in range(4)}
        for split in selected_splits
    }
    issues = []
    expected_reports = set()
    expected_archives = set()
    with manifest.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            split, label = row["split"], row["engagement"]
            if split not in splits or row["status"] != "eligible":
                continue
            counts = splits[split][label]
            counts["eligible"] += 1
            archive = cache / split / f"{row['clip_id']}.npz"
            report = archive.with_suffix(".json")
            expected_reports.add(report)
            try:
                result = json.loads(report.read_text(encoding="utf-8"))
                if any(result[key] != row[key] for key in ("clip_id", "split", "engagement", "video_path")):
                    raise ValueError("report metadata does not match the manifest")
                status = result["status"]
                if status == "cached":
                    expected_archives.add(archive)
                    with np.load(archive, allow_pickle=False) as data:
                        frames, observed = data["frames"], data["observed"]
                    if (frames.shape != (FRAMES, SIZE, SIZE, 3) or frames.dtype != np.uint8
                            or observed.shape != (FRAMES,) or observed.dtype != np.bool_
                            or observed.sum() != result["detected_faces"]
                            or observed.sum() < MIN_FACES):
                        raise ValueError("invalid cache frames or detection mask")
                    counts["frames_detected"] += int(observed.sum())
                elif status not in {"decode_failure", "insufficient_faces", "opencv_error", "missing_video"}:
                    raise ValueError(f"unexpected report status {status}")
                elif archive.exists():
                    raise ValueError("rejected clip still has a frame archive")
                counts[status] += 1
            except (BadZipFile, EOFError, KeyError, OSError, ValueError) as error:
                counts["invalid_or_missing_report"] += 1
                issues.append({"clip_id": row["clip_id"], "split": split, "error": str(error)})
    for split in splits:
        for extra in sorted(set((cache / split).glob("*.json")) - expected_reports):
            issues.append({"split": split, "error": f"unexpected report {extra.name}"})
        for extra in sorted(set((cache / split).glob("*.npz")) - expected_archives):
            issues.append({"split": split, "error": f"unexpected archive {extra.name}"})
    return {"cache": str(cache), "splits": splits, "verification_issues": issues}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/decode.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/audit/frame_cache.json"))
    args = parser.parse_args()
    result = audit_cache(args.cache, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["splits"], indent=2))
    if result["verification_issues"]:
        parser.exit(1, f"{len(result['verification_issues'])} verification issues. See {args.output}.\n")
