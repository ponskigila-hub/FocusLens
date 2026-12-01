"""Check beginning, middle, and end decoding for every video in a DAiSEE manifest."""

import argparse
import csv
from pathlib import Path

import cv2


def inspect(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return {"decode_status": "open_failed"}
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(count, fps, width, height) <= 0:
            return {"decode_status": "invalid_video_metadata"}
        positions = sorted({0, count // 2, count - 1})
        failed = []
        for index in positions:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                failed.append(index)
                continue
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (height, width):
                failed.append(index)
        return {
            "decode_status": "sample_failed" if failed else "sample_passed",
            "frames_reported": count, "fps": fps, "duration_seconds": count / fps,
            "width": width, "height": height,
            "failed_frame_indices": " ".join(map(str, failed)),
        }
    except cv2.error:
        return {"decode_status": "opencv_error"}
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/audit/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/audit/decode.csv"))
    args = parser.parse_args()
    extra = ("decode_status", "frames_reported", "fps", "duration_seconds",
             "width", "height", "failed_frame_indices")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with args.manifest.open(encoding="utf-8", newline="") as source, temporary.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=[*reader.fieldnames, *extra])
        writer.writeheader()
        index = 0
        for index, row in enumerate(reader, 1):
            result = (inspect(args.root / row["video_path"]) if row["video_path"]
                      else {"decode_status": "missing_video"})
            writer.writerow({**row, **result})
            if index % 1000 == 0:
                print(f"Checked {index} manifest rows", flush=True)
    temporary.replace(args.output)
    print(f"Saved {index} rows to {args.output}")


if __name__ == "__main__":
    main()
