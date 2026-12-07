"""Track anonymous face boxes and score each usable clip in a classroom camera view."""

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from .demo_inference import DISPLAY_CLASSES, face_detector, predict_sequences
from .smoke_preprocess import FRAMES, MIN_FACES, SIZE


WINDOW_SECONDS = 10


@dataclass
class Track:
    number: int
    box: tuple
    last_slot: int
    crops: dict = field(default_factory=dict)
    ambiguous: bool = False


def overlap(first, second):
    x, y, w, h = first
    a, b, u, v = second
    width = max(0, min(x + w, a + u) - max(x, a))
    height = max(0, min(y + h, b + v) - max(y, b))
    intersection = width * height
    return intersection / (w * h + u * v - intersection)


def face_crop(frame, box):
    # Match the crop geometry and colors used to train M2.
    x, y, w, h = box
    margin = round(0.15 * max(w, h))
    crop = frame[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class ClassroomTracker:
    def __init__(self, detector=None):
        self.detector = face_detector() if detector is None else detector
        self.tracks = {}
        self.next_number = 1
        self.global_slot = 0
        self.window_slot = 0
        self.visible = ()

    def add_frame(self, frame):
        if self.window_slot >= FRAMES:
            raise RuntimeError("Call finish_window before adding another frame.")
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pixel_boxes = sorted(tuple(map(int, box)) for box in self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)))
        # WebRTC may change pixel resolution while keeping the same camera framing.
        boxes = [(x / width, y / height, w / width, h / height) for x, y, w, h in pixel_boxes]
        matches = {index: [] for index in range(len(boxes))}
        candidates = {}
        for track in self.tracks.values():
            if track.ambiguous or self.global_slot - track.last_slot > 2:
                continue
            hits = [index for index, box in enumerate(boxes) if overlap(track.box, box) >= 0.2]
            candidates[track.number] = hits
            for index in hits:
                matches[index].append(track)
        visible = []
        for index, box in enumerate(boxes):
            compatible = matches[index]
            if len(compatible) == 1 and len(candidates[compatible[0].number]) == 1:
                track = compatible[0]
            else:
                # Ambiguous observations start a fresh track. Earlier crops cannot be mixed into it.
                for candidate in compatible:
                    candidate.ambiguous = True
                if compatible:
                    continue
                track = Track(self.next_number, box, self.global_slot)
                self.tracks[track.number] = track
                self.next_number += 1
            track.box = box
            track.last_slot = self.global_slot
            track.crops[self.window_slot] = face_crop(frame, pixel_boxes[index])
            visible.append((track.number, box))
        self.visible = tuple(visible)
        self.global_slot += 1
        self.window_slot += 1

    def finish_window(self, model, *, report_missing=False):
        if self.window_slot != FRAMES:
            raise RuntimeError("The classroom window requires 16 sampled positions.")
        rows, usable = [], []
        for track in self.tracks.values():
            if not track.crops and not report_missing:
                continue
            count = len(track.crops)
            status = "ambiguous_track" if track.ambiguous else "insufficient_faces"
            if count == 0:
                status = "face_not_visible"
            row = {"id": track.number, "detected_frames": count, "predicted_class": None,
                   "status": status}
            rows.append(row)
            if count >= MIN_FACES and not track.ambiguous:
                usable.append((track, row))

        for start in range(0, len(usable), 4):
            batch = usable[start:start + 4]
            sequences = np.stack([
                np.stack([track.crops[min(track.crops, key=lambda slot: abs(slot - index))]
                          for index in range(FRAMES)])
                for track, _ in batch
            ])
            for (_, row), scores in zip(batch, predict_sequences(sequences, model), strict=True):
                row.update(status="predicted", scores=scores,
                           predicted_class=max(range(len(scores)), key=scores.__getitem__))
        self.tracks = {number: track for number, track in self.tracks.items()
                       if not track.ambiguous and self.global_slot - track.last_slot <= 2}
        for track in self.tracks.values():
            track.crops.clear()
        self.window_slot = 0
        return rows


def annotate(frame, visible, results):
    labels = {row["id"]: DISPLAY_CLASSES[row["predicted_class"]] for row in results
              if row["predicted_class"] is not None}
    output = frame.copy()
    height, width = output.shape[:2]
    for number, (left, top, box_width, box_height) in visible:
        x, y, w, h = (round(left * width), round(top * height),
                      round(box_width * width), round(box_height * height))
        color = (111, 153, 33) if number in labels else (110, 110, 110)
        caption = f"#{number} {labels[number]}" if number in labels else f"#{number}"
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(output, caption, (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    return output


def predict_classroom_video(path, model):
    started = perf_counter()
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < FRAMES:
            return None
        tracker = ClassroomTracker()
        preview, visible = None, ()
        for index in np.linspace(0, count - 1, FRAMES, dtype=int):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                return None
            ok, frame = capture.read()
            if not ok:
                return None
            tracker.add_frame(frame)
            if len(tracker.visible) >= len(visible):
                preview, visible = frame, tracker.visible
        rows = tracker.finish_window(model)
        return {"rows": rows, "preview": annotate(preview, visible, rows),
                "analysis_ms": 1000 * (perf_counter() - started)}
    finally:
        capture.release()


class LiveClassroom:
    def __init__(self, model, tracker=None):
        self.model = model
        self.tracker = ClassroomTracker() if tracker is None else tracker
        self.next_sample = None
        self.last_results = ()
        self.snapshot = (0, (), 0)

    def process(self, frame, timestamp):
        window_count, results, _ = self.snapshot
        if self.next_sample is None or timestamp >= self.next_sample:
            self.tracker.add_frame(frame)
            self.next_sample = timestamp + WINDOW_SECONDS / (FRAMES - 1)
            if self.tracker.window_slot == FRAMES:
                self.last_results = tuple(self.tracker.finish_window(self.model, report_missing=True))
                window_count += 1
            visible_ids = {number for number, _ in self.tracker.visible}
            results = tuple(
                row if row["id"] in visible_ids or row["status"] == "ambiguous_track"
                else {**row, "status": "face_not_visible", "predicted_class": None}
                for row in self.last_results
            )
            self.snapshot = (window_count, results, self.tracker.window_slot)
        return annotate(frame, self.tracker.visible, results)
