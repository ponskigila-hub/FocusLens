"""Estimate head orientation for the live classroom display, independent of M2."""

from dataclasses import dataclass, field
from math import atan2, degrees

import numpy as np

from .demo_inference import PROJECT_ROOT


FACE_LANDMARKER_ASSET = PROJECT_ROOT / "data/processed/models/face_landmarker.task"


def head_angles(normal):
    if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-6:
        return None
    x, y, z = normal
    return degrees(atan2(x, abs(z))), degrees(atan2(y, abs(z)))


@dataclass
class HeadMotion:
    neutral: tuple[float, float] | None = None
    initial: list[tuple[float, float]] = field(default_factory=list)
    turned: bool = False
    turn_samples: int = 0

    def update(self, angles):
        if angles is None:
            self.turn_samples = 0
            return "orientation_unknown"
        yaw, pitch = angles
        if self.neutral is None:
            self.initial.append(angles)
            self.initial = self.initial[-5:]
            if len(self.initial) < 5 or max(np.ptp(self.initial, axis=0)) > 6:
                return "orientation_calibrating"
            self.neutral = tuple(np.median(self.initial, axis=0))
        yaw_delta = abs(yaw - self.neutral[0])
        pitch_delta = abs(pitch - self.neutral[1])
        if self.turned:
            self.turned = yaw_delta > 8 or pitch_delta > 10
        else:
            changed = yaw_delta >= 12 or pitch_delta >= 16
            self.turn_samples = self.turn_samples + 1 if changed else 0
            self.turned = self.turn_samples >= 2
        if not self.turned and yaw_delta <= 8 and pitch_delta <= 10:
            self.turn_samples = 0
        return "head_turned" if self.turned else "front"


class HeadPoseGuard:
    def __init__(self, asset=FACE_LANDMARKER_ASSET):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)),
            output_facial_transformation_matrixes=True,
        )
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def __call__(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(image)
        if not result.facial_transformation_matrixes:
            return None
        matrix = np.asarray(result.facial_transformation_matrixes[0])
        return head_angles(matrix[:3, 2])

    def close(self):
        self.detector.close()
