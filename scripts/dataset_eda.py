"""Generate DAiSEE EDA from the decoding audit and optional preprocessing pilot."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


AUDIT = Path("data/processed/audit/decode.csv")
PILOT = Path("data/processed/smoke/v1/report.json")
OUTPUT = Path("data/processed/eda")
SPLITS = ("Train", "Validation", "Test")
CLASSES = ("0", "1", "2", "3")


def generate(audit=AUDIT, pilot=PILOT, output=OUTPUT):
    with audit.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    pilot_clips = json.loads(pilot.read_text(encoding="utf-8"))["clips"] if pilot.is_file() else []
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for split in SPLITS:
        group = [row for row in rows if row["split"] == split]
        passed = [row for row in group if row["decode_status"] == "sample_passed"]
        classes = Counter(row["engagement"] for row in passed if row["status"] == "eligible")
        faces = [clip for clip in pilot_clips if clip["split"] == split]
        summary[split] = {
            "decode_status": dict(Counter(row["decode_status"] for row in group)),
            "eligible_and_sample_passed_by_class": {label: classes[label] for label in CLASSES},
            "participants": len({row["participant_id"] for row in group if row["participant_id"]}),
            "pilot_faces": sum(clip.get("detected_faces", 0) for clip in faces),
            "pilot_decoded_frames": sum(clip.get("decoded_frames", 0) for clip in faces),
        }
    positions = range(len(CLASSES))
    for offset, split in enumerate(SPLITS):
        counts = summary[split]["eligible_and_sample_passed_by_class"]
        axes[0, 0].bar([x + (offset - 1) * .25 for x in positions],
                       [counts[label] for label in CLASSES], width=.25, label=split)
    axes[0, 0].set_xticks(list(positions), CLASSES)
    axes[0, 0].set_title("Eligible clips by engagement class")
    axes[0, 0].legend()
    axes[0, 1].bar(SPLITS, [summary[split]["participants"] for split in SPLITS])
    axes[0, 1].set_title("Participants by split")
    metadata = [row for row in rows if row["fps"]]
    axes[0, 2].hist([float(row["duration_seconds"]) for row in metadata], bins=20)
    axes[0, 2].set_title("Reported duration (seconds)")
    for ax, counts, title in [
        (axes[1, 0], Counter(f"{float(row['fps']):g}" for row in metadata), "Reported FPS (top 6)"),
        (axes[1, 1], Counter(f"{row['width']}×{row['height']}" for row in metadata), "Resolution (top 6)"),
    ]:
        common = counts.most_common(6)
        ax.bar([key for key, _ in common], [count for _, count in common])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    rates = {split: 100 * summary[split]["pilot_faces"] / summary[split]["pilot_decoded_frames"]
             for split in SPLITS if summary[split]["pilot_decoded_frames"]}
    axes[1, 2].bar(list(rates), list(rates.values()))
    axes[1, 2].set(ylim=(0, 100), title="Tracked face crops in pilot (%)")
    fig.savefig(output / "overview.png", dpi=150)
    plt.close(fig)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(generate(args.audit, args.pilot, args.output), indent=2))
