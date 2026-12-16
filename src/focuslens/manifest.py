"""Bangun manifest klip DAiSEE berlabel tiga kelas.

python -m focuslens.manifest --root data/raw/DAiSEE --out data/processed/manifest.csv
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from focuslens.labels import AFFECTS, CLASSES, map_label

SPLITS = ("Train", "Validation", "Test")
FIELDS = ["clip_id", "split", "subject", "path", *AFFECTS, "label", "label_idx", "label_source"]


def read_labels(path: Path) -> dict[str, dict[str, int]]:
    with open(path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    return {r["ClipID"].rsplit(".", 1)[0]: {a: int(r[a]) for a in AFFECTS} for r in rows}


def build(root: Path) -> tuple[list[dict], dict]:
    all_labels = read_labels(root / "Labels/AllLabels.csv")
    rows, summary = [], {"splits": {}}
    for split in SPLITS:
        official = read_labels(root / f"Labels/{split}Labels.csv")
        videos = {p.stem: p for p in sorted((root / "DataSet" / split).glob("*/*/*"))
                  if p.suffix.lower() in (".avi", ".mp4")}
        excluded = {"label_without_video": sorted(official.keys() - videos.keys()), "video_without_label": []}
        for clip, path in videos.items():
            if clip in official:
                lab, source = official[clip], f"{split}Labels.csv"
            elif split != "Test" and clip in all_labels:  # Test hanya memakai label resmi
                lab, source = all_labels[clip], "AllLabels.csv"
            else:
                excluded["video_without_label"].append(clip)
                continue
            label = map_label(lab["Boredom"], lab["Engagement"])
            rows.append({"clip_id": clip, "split": split, "subject": clip[:6],
                         "path": path.relative_to(root).as_posix(), **lab,
                         "label": label, "label_idx": CLASSES.index(label), "label_source": source})
        split_rows = [r for r in rows if r["split"] == split]
        summary["splits"][split] = {
            "clips": len(split_rows),
            "subjects": len({r["subject"] for r in split_rows}),
            "classes": dict(Counter(r["label"] for r in split_rows)),
            "fallback_labels": sum(r["label_source"] == "AllLabels.csv" for r in split_rows),
            "excluded": {k: {"count": len(v), "clips": v} for k, v in excluded.items()},
        }
    subjects = {s: {r["subject"] for r in rows if r["split"] == s} for s in SPLITS}
    overlap = {f"{a}-{b}": sorted(subjects[a] & subjects[b])
               for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:] if subjects[a] & subjects[b]}
    if overlap:
        raise ValueError(f"Peserta muncul di lebih dari satu split: {overlap}")
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/manifest.csv"))
    args = ap.parse_args()
    rows, summary = build(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    for split, s in summary["splits"].items():
        print(split, s["clips"], s["classes"], {k: v["count"] for k, v in s["excluded"].items()})


if __name__ == "__main__":
    main()
