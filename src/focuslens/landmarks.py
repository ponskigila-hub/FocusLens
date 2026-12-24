"""Fitur perilaku wajah per frame dari MediaPipe Face Landmarker: 52 blendshape, 3 sudut kepala, 3 posisi wajah.

python -m focuslens.landmarks                    # semua split -> data/processed/features/landmarks.npz
python -m focuslens.landmarks --perturb Test      # versi gelap, blur, dst. untuk uji robustness
"""
import argparse
import csv
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from focuslens.preprocess import DETECTOR, FaceCropper, crop

LANDMARKER = Path("models/face_landmarker.task")
STEPS, DIM = 50, 58  # 5 frame per detik selama 10 detik
FEATURES = Path("data/processed/features")

# frames uint8 [T, 112, 112, 3]; dipakai untuk kedua masukan model
PERTURB = {
    "gelap (x0,5)": lambda f: (f * 0.5).astype(np.uint8),
    "terang (x1,5)": lambda f: np.clip(f * 1.5, 0, 255).astype(np.uint8),
    "blur (7x7)": lambda f: np.stack([cv2.GaussianBlur(x, (7, 7), 0) for x in f]),
    "resolusi rendah (32px)": lambda f: np.stack([cv2.resize(cv2.resize(x, (32, 32)), (112, 112)) for x in f]),
    "miring 15 derajat": lambda f: np.stack([cv2.warpAffine(x, cv2.getRotationMatrix2D((56, 56), 15, 1), (112, 112),
                                                     borderMode=cv2.BORDER_REFLECT) for x in f]),
}


def perturbed_path(split: str, name: str) -> Path:
    return FEATURES / f"landmarks_{split}_{list(PERTURB).index(name)}.npz"


class FaceDescriber:
    """Dipakai sama persis oleh ekstraksi dan aplikasi: input crop wajah BlazeFace, bukan frame penuh."""

    def __init__(self, model: Path = LANDMARKER):
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    def __call__(self, rgb: np.ndarray, box: tuple, transform=None) -> np.ndarray:
        """[DIM] fitur, atau NaN kalau landmark tidak ditemukan."""
        face = crop(rgb, box, 224)
        if transform:  # gangguan yang sama, pada resolusi yang sama, dengan yang diterima CNN
            face = cv2.resize(transform(cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA)[None])[0], (224, 224))
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=face))
        if not res.face_blendshapes:
            return np.full(DIM, np.nan, np.float32)
        r = res.facial_transformation_matrixes[0][:3, :3]
        angles = [np.arctan2(r[2, 1], r[2, 2]), np.arcsin(np.clip(-r[2, 0], -1, 1)), np.arctan2(r[1, 0], r[0, 0])]
        (x, y, w, h), (H, W) = box, rgb.shape[:2]
        return np.array([*(b.score for b in res.face_blendshapes[0]), *angles,
                         (x + w / 2) / W, (y + h / 2) / H, w / W], np.float32)


def summarize(x: np.ndarray) -> np.ndarray:
    """[N, T, DIM] -> [N, 5 * DIM + 1]: rata-rata, sebaran, persentil 10/90, perubahan per langkah, porsi hilang."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # klip tanpa satu pun landmark -> NaN -> 0
        f = [np.nanmean(x, 1), np.nanstd(x, 1), np.nanpercentile(x, 10, axis=1), np.nanpercentile(x, 90, axis=1),
             np.nanmean(np.abs(np.diff(x, axis=1)), 1), np.isnan(x[..., :1]).mean(1)]
    return np.nan_to_num(np.concatenate(f, 1)).astype(np.float32)


_cropper = _describe = None


def _init():
    global _cropper, _describe
    cv2.setNumThreads(1)
    _cropper, _describe = FaceCropper(DETECTOR), FaceDescriber()


def process_clip(job: tuple) -> np.ndarray:
    """[V, STEPS, DIM]; V = 1 tanpa gangguan, atau satu per gangguan di PERTURB."""
    path, perturb = job
    variants = list(PERTURB.values()) if perturb else [None]
    cap, out = cv2.VideoCapture(str(path)), np.full((len(variants), STEPS, DIM), np.nan, np.float32)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = {int(j): t for t, j in enumerate(np.linspace(0, max(total - 1, 0), STEPS).round())}
    i = 0
    while i <= max(wanted) and cap.grab():
        if i in wanted:
            ok, bgr = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                faces = _cropper.detect(rgb)
                if faces:
                    box = max(faces, key=lambda f: f["box"][2] * f["box"][3])["box"]
                    for v, fn in enumerate(variants):
                        out[v, wanted[i]] = _describe(rgb, box, fn)
        i += 1
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/DAiSEE"))
    ap.add_argument("--out", type=Path, default=FEATURES / "landmarks.npz")
    ap.add_argument("--perturb", choices=("Validation", "Test"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if not args.perturb or r["split"] == args.perturb][:args.limit or None]
    t0, x = time.time(), []
    with Pool(args.workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap(process_clip, [(args.root / r["path"], args.perturb) for r in rows], chunksize=8), 1):
            x.append(r)
            if i % 500 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} klip, {time.time() - t0:.0f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"y": np.array([int(r["label_idx"]) for r in rows]), "split": np.array([r["split"] for r in rows]),
            "subject": np.array([r["subject"] for r in rows]), "clip": np.array([r["clip_id"] for r in rows])}
    paths = [perturbed_path(args.perturb, n) for n in PERTURB] if args.perturb else [args.out]
    for path, v in zip(paths, np.stack(x, 1)):
        np.savez_compressed(path, x=v, **meta)
        print(f"{path.name}: landmark ada di {np.isfinite(v[..., 0]).mean():.2%} frame")


if __name__ == "__main__":
    main()
