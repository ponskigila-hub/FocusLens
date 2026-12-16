"""Ambil T frame merata per klip, crop wajah dengan BlazeFace, simpan cache .npz.

python -m focuslens.preprocess --splits Train Validation Test --workers 6
Bisa dilanjutkan: klip yang cache-nya sudah ada dilewati.
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from focuslens.dataset import cache_path

DETECTOR = Path("models/blaze_face_short_range.tflite")
MARGIN = 0.2


class FaceCropper:
    """BlazeFace short-range; dipakai sama persis oleh preprocessing dan aplikasi."""

    def __init__(self, model: Path = DETECTOR, min_confidence: float = 0.5):
        opts = vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                          min_detection_confidence=min_confidence)
        self.detector = vision.FaceDetector.create_from_options(opts)

    def detect(self, rgb: np.ndarray) -> list[dict]:
        res = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        faces = []
        for d in res.detections:
            b, kp = d.bounding_box, d.keypoints
            eye_dx = abs(kp[0].x - kp[1].x) or 1e-6
            faces.append({"box": (b.origin_x, b.origin_y, b.width, b.height), "score": d.categories[0].score,
                          # nose relatif ke tengah mata: kira-kira 0 saat menghadap depan
                          "yaw": (kp[2].x - (kp[0].x + kp[1].x) / 2) / eye_dx})
        return faces


def crop(rgb: np.ndarray, box: tuple, size: int) -> np.ndarray:
    """Crop persegi di sekitar box dengan margin, dipotong di tepi gambar."""
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * MARGIN)
    cx, cy = x + w / 2, y + h / 2
    H, W = rgb.shape[:2]
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return cv2.resize(rgb[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def sample_frames(path: Path, n: int) -> tuple[list, int]:
    """Baca video berurutan, simpan n frame RGB yang tersebar merata."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(np.linspace(0, max(total - 1, 0), n).round().astype(int).tolist())
    frames, i = {}, 0
    while i <= max(wanted, default=-1) and cap.grab():
        if i in wanted:
            ok, bgr = cap.retrieve()
            if ok:
                frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return [frames.get(j) for j in sorted(wanted)], total


_cropper = None


def _init(model: str):
    global _cropper
    cv2.setNumThreads(1)
    _cropper = FaceCropper(Path(model))


def process_clip(job: tuple) -> dict:
    row, root, cache, n, size, min_faces = job
    out = cache_path(cache, row["split"], row["clip_id"])
    base = {"clip_id": row["clip_id"], "split": row["split"], "label": row["label"]}
    if out.exists():
        with np.load(out) as z:
            return {**base, "status": "ok", **{k: z[k].item() for k in ("video_frames", "detected", "face_ratio",
                                                                         "brightness", "yaw_abs")}}
    frames, total = sample_frames(root / row["path"], n)
    crops, ratios, yaws = [None] * n, [], []
    for j, rgb in enumerate(frames[:n]):
        if rgb is None:
            continue
        faces = _cropper.detect(rgb)
        if faces:
            f = max(faces, key=lambda f: f["box"][2] * f["box"][3])  # wajah terbesar = mahasiswa di depan kamera
            crops[j] = crop(rgb, f["box"], size)
            ratios.append(f["box"][2] / rgb.shape[1])
            yaws.append(abs(f["yaw"]))
    seen = [j for j, c in enumerate(crops) if c is not None]
    stats = {"video_frames": total, "detected": len(seen),
             "face_ratio": float(np.mean(ratios)) if ratios else 0.0,
             "brightness": float(np.mean([crops[j].mean() for j in seen])) if seen else 0.0,
             "yaw_abs": float(np.mean(yaws)) if yaws else 0.0}
    if len(seen) < min_faces:
        return {**base, "status": "too_few_faces", **stats}
    filled = np.stack([crops[min(seen, key=lambda s: abs(s - j))] for j in range(n)])  # isi slot kosong dgn crop terdekat
    observed = np.array([c is not None for c in crops])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, frames=filled, observed=observed, **stats)
    os.replace(tmp, out)
    return {**base, "status": "ok", **stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    ap.add_argument("--splits", nargs="+", default=["Train", "Validation", "Test"])
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--min-faces", type=int, default=8)
    ap.add_argument("--detector", type=Path, default=DETECTOR)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="N klip per kelas per split, untuk pilot")
    args = ap.parse_args()
    if not args.detector.exists():
        raise SystemExit(f"Model detektor tidak ada: {args.detector}. Lihat README.")

    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in args.splits]
    if args.limit:
        picked, count = [], {}
        for r in rows:
            key = (r["split"], r["label"])
            if count.get(key, 0) < args.limit:
                picked.append(r)
                count[key] = count.get(key, 0) + 1
        rows = picked
    jobs = [(r, args.root, args.cache, args.frames, args.size, args.min_faces) for r in rows]
    results, start = [], time.time()
    with Pool(args.workers, initializer=_init, initargs=(str(args.detector),)) as pool:
        for i, res in enumerate(pool.imap_unordered(process_clip, jobs, chunksize=4), 1):
            results.append(res)
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} klip, {time.time() - start:.0f}s", flush=True)
    results.sort(key=lambda r: (r["split"], r["clip_id"]))
    report = args.cache / "report.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for split in args.splits:
        rs = [r for r in results if r["split"] == split]
        print(split, len(rs), "ok", sum(r["status"] == "ok" for r in rs),
              "too_few_faces", sum(r["status"] == "too_few_faces" for r in rs))


if __name__ == "__main__":
    main()
