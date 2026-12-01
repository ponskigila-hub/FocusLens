"""Build a reproducible DAiSEE manifest without modifying the raw dataset."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path


SPLITS = ("Train", "Validation", "Test")
FIELDS = ("split", "participant_id", "clip_id", "video_path",
          "engagement", "label_source", "status")


def read_labels(path):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            clip = row["ClipID"].strip()
            if clip in labels:
                raise ValueError(f"Duplicate label ID {clip} in {path}")
            labels[clip] = row["Engagement"].strip()
    return labels


def build_manifest(root):
    global_labels = read_labels(root / "Labels" / "AllLabels.csv")
    manifest = []
    summary = {}
    participants = {}
    clip_ids = {}
    for split in SPLITS:
        base = root / "DataSet" / split
        label_file = f"{split}Labels.csv"
        labels = read_labels(root / "Labels" / label_file)
        listed = set(base.with_suffix(".txt").read_text(encoding="utf-8-sig").split())
        split_rows = []
        seen = set()
        subjects = set()
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".avi", ".mp4"}:
                continue
            clip = path.name
            if clip in seen:
                raise ValueError(f"Duplicate video ID {clip} in {split}")
            seen.add(clip)
            participant = path.relative_to(base).parts[0]
            subjects.add(participant)
            label = labels.get(clip)
            source = label_file if clip in labels else ""
            status = "eligible"
            if source and clip in global_labels and label != global_labels[clip]:
                status = "label_conflict"
            if not source and split != "Test" and clip in global_labels:
                label, source = global_labels[clip], "AllLabels.csv"
            if not source:
                status = "missing_label"
            elif label not in {"0", "1", "2", "3"}:
                status = "invalid_label"
            split_rows.append(dict(zip(FIELDS, (split, participant, clip,
                path.relative_to(root).as_posix(), label, source, status))))

        for clip in sorted((labels.keys() | listed) - seen):
            source = label_file if clip in labels else ""
            split_rows.append(dict(zip(FIELDS, (split, "", clip, "",
                labels.get(clip), source, "missing_video"))))
        participants[split], clip_ids[split] = subjects, seen
        manifest.extend(split_rows)
        eligible = [row for row in split_rows if row["status"] == "eligible"]
        summary[split] = {
            "videos": len(seen),
            "participants": len(subjects),
            "statuses": dict(Counter(row["status"] for row in split_rows)),
            "eligible_label_sources": dict(Counter(row["label_source"] for row in eligible)),
            "eligible_class_counts": dict(sorted(Counter(row["engagement"] for row in eligible).items())),
            "listed_but_missing": sorted(listed - seen),
            "unlisted_videos": sorted(seen - listed),
            "test_global_only_labels": sum(clip in global_labels for clip in seen - labels.keys())
            if split == "Test" else 0,
        }

    overlaps = {}
    for left, right in combinations(SPLITS, 2):
        overlaps[f"{left}/{right}"] = {
            "participant_ids": sorted(participants[left] & participants[right]),
            "clip_ids": sorted(clip_ids[left] & clip_ids[right]),
        }
    return manifest, {"splits": summary, "overlaps": overlaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/audit"))
    args = parser.parse_args()
    rows, summary = build_manifest(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.output}")
    if any(ids for pair in summary["overlaps"].values() for ids in pair.values()):
        parser.exit(1, "Split overlap detected. Inspect summary.json before using the manifest.\n")


if __name__ == "__main__":
    main()
