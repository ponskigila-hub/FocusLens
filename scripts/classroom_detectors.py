"""Face detectors with the same pixel-box interface for the classroom tracker."""

from pathlib import Path

import cv2

from .demo_inference import PROJECT_ROOT, face_detector


BLAZEFACE_ASSET = PROJECT_ROOT / "data/processed/models/blaze_face_full_range.tflite"


class HaarDetector:
    def __init__(self):
        self.cascade = face_detector()

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    def close(self):
        pass


class BlazeFaceDetector:
    def __init__(self, asset=BLAZEFACE_ASSET):
        import mediapipe as mp

        if not Path(asset).is_file():
            raise FileNotFoundError("Model BlazeFace belum tersedia di data/processed/models.")
        self.mp = mp
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)),
            min_detection_confidence=0.5,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def __call__(self, frame):
        height, width = frame.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes = []
        for detection in self.detector.detect(image).detections:
            box = detection.bounding_box
            left, top = max(0, box.origin_x), max(0, box.origin_y)
            right = min(width, box.origin_x + box.width)
            bottom = min(height, box.origin_y + box.height)
            if right > left and bottom > top:
                boxes.append((left, top, right - left, bottom - top))
        return boxes

    def close(self):
        self.detector.close()


def create_detector(name):
    if name == "Haar":
        return HaarDetector()
    if name == "BlazeFace":
        return BlazeFaceDetector()
    raise ValueError(f"Unknown classroom detector: {name}")
