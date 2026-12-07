"""Run the selected FocusLens M2 checkpoint on a short video clip."""

from pathlib import Path
from time import perf_counter

import cv2
import torch

from .smoke_preprocess import FRAMES, MIN_FACES, build_sequence
from .train_mobilenet import MobileNetClipClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "data/processed/runs/mobilenet-full-20261206/M2-full/best.pt"
CLASSES = ("Very Low", "Low", "High", "Very High")


def load_model(checkpoint_path=DEFAULT_CHECKPOINT):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["experiment"] != "M2" or config["max_batches"]:
        raise ValueError("Provide an M2 checkpoint from full training.")
    model = MobileNetClipClassifier(config["trainable_backbone_blocks"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["epoch"]


def predict_video(path, model):
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    started = perf_counter()
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError("OpenCV face cascade is unavailable.")
    stats, frames, _ = build_sequence(path, detector)
    stats["preprocessing_ms"] = 1000 * (perf_counter() - started)
    if frames is None:
        return stats

    started = perf_counter()
    inputs = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0).float().div_(255)
    with torch.inference_mode():
        logits = model(inputs).squeeze(0)
        if logits.shape != (len(CLASSES),) or not torch.isfinite(logits).all():
            raise RuntimeError("Checkpoint did not produce four finite class scores.")
        scores = logits.softmax(dim=0)
    stats.update(scores=scores.tolist(), predicted_class=int(scores.argmax()),
                 inference_ms=1000 * (perf_counter() - started))
    return stats
