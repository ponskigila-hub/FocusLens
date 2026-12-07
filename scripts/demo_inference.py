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
DISPLAY_CLASSES = ("Sangat rendah", "Rendah", "Tinggi", "Sangat tinggi")


def load_model(checkpoint_path=DEFAULT_CHECKPOINT):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["experiment"] != "M2" or config["max_batches"]:
        raise ValueError("Provide an M2 checkpoint from full training.")
    model = MobileNetClipClassifier(config["trainable_backbone_blocks"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["epoch"]


def face_detector():
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError("OpenCV face cascade is unavailable.")
    return detector


def predict_sequences(sequences, model):
    inputs = torch.from_numpy(sequences).permute(0, 1, 4, 2, 3).float().div_(255)
    with torch.inference_mode():
        logits = model(inputs)
        if logits.shape != (len(sequences), len(CLASSES)) or not torch.isfinite(logits).all():
            raise RuntimeError("Checkpoint did not produce four finite class scores per clip.")
        return logits.softmax(dim=1).tolist()


def predict_video(path, model):
    started = perf_counter()
    stats, frames, _ = build_sequence(path, face_detector())
    stats["preprocessing_ms"] = 1000 * (perf_counter() - started)
    if frames is None:
        return stats

    started = perf_counter()
    scores = predict_sequences(frames[None], model)[0]
    stats.update(scores=scores, predicted_class=max(range(len(scores)), key=scores.__getitem__),
                 inference_ms=1000 * (perf_counter() - started))
    return stats
