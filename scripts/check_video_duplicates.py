"""Check byte-identical DAiSEE videos across and within official splits."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def check_duplicates(root, manifest):
    groups = defaultdict(list)
    errors = []
    with manifest.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if not row["video_path"]:
                continue
            try:
                with (root / row["video_path"]).open("rb") as video:
                    digest = hashlib.file_digest(video, "sha256").hexdigest()
            except OSError as error:
                errors.append({"video_path": row["video_path"], "error": str(error)})
                continue
            groups[digest].append({key: row[key] for key in ("split", "clip_id", "video_path")})
    duplicates = [
        {"sha256": digest, "cross_split": len({row["split"] for row in rows}) > 1, "videos": rows}
        for digest, rows in groups.items()
        if len(rows) > 1
    ]
    return {
        "hashed_videos": sum(map(len, groups.values())),
        "duplicate_groups": len(duplicates),
        "cross_split_groups": sum(group["cross_split"] for group in duplicates),
        "groups": duplicates,
        "read_errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/audit/duplicates.json"))
    args = parser.parse_args()
    result = check_duplicates(args.root, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({key: result[key] for key in ("hashed_videos", "duplicate_groups", "cross_split_groups")})
    if result["read_errors"] or result["cross_split_groups"]:
        parser.exit(1, f"Review {args.output} before training.\n")


if __name__ == "__main__":
    main()
