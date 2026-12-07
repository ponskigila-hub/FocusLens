"""Track anonymous face boxes and score each usable clip in a classroom camera view."""

from dataclasses import dataclass, field
from math import ceil
from threading import Event
from time import perf_counter

import cv2
import numpy as np

from .classroom_detectors import create_detector
from .classroom_head_pose import HeadMotion
from .demo_inference import DISPLAY_CLASSES, predict_sequences
from .smoke_preprocess import FRAMES, MIN_FACES, SIZE


WINDOW_SECONDS = 10
MIN_FACE_SIDE = 40
UPLOAD_TRACKING_HZ = 5
UPLOAD_TRACKING_BUDGET = 120
LIVE_TRACK_INTERVAL = 0.18
LIVE_SAMPLE_INTERVAL = WINDOW_SECONDS / (FRAMES - 1)
LIVE_REENTRY_SECONDS = 3.5


@dataclass
class Track:
    number: int
    box: tuple
    last_seen: float
    crops: dict = field(default_factory=dict)
    ambiguous: bool = False
    detected_slots: set = field(default_factory=set)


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
    def __init__(self, detector=None, *, max_gap=2, reentry_overlap=0.2, reentry_after=2):
        self.detector = create_detector("Haar") if detector is None else detector
        self.tracks = {}
        self.next_number = 1
        self.global_slot = 0
        self.last_observation = 0
        self.window_slot = 0
        self.visible = ()
        self.max_gap = max_gap
        self.reentry_overlap = reentry_overlap
        self.reentry_after = reentry_after

    def add_frame(self, frame, *, sample=True, timestamp=None):
        if self.window_slot >= FRAMES:
            raise RuntimeError("Call finish_window before adding another frame.")
        height, width = frame.shape[:2]
        pixel_boxes = sorted(tuple(map(int, box)) for box in self.detector(frame))
        # WebRTC may change pixel resolution while keeping the same camera framing.
        boxes = [(x / width, y / height, w / width, h / height) for x, y, w, h in pixel_boxes]
        matches = {index: [] for index in range(len(boxes))}
        candidates = {}
        observed_at = self.global_slot if timestamp is None else timestamp
        for track in self.tracks.values():
            gap = observed_at - track.last_seen
            if track.ambiguous or gap > self.max_gap + 1e-6:
                continue
            minimum_overlap = self.reentry_overlap if gap > self.reentry_after else 0.2
            hits = [index for index, box in enumerate(boxes) if overlap(track.box, box) >= minimum_overlap]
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
                track = Track(self.next_number, box, observed_at)
                self.tracks[track.number] = track
                self.next_number += 1
            track.box = box
            track.last_seen = observed_at
            if sample:
                track.detected_slots.add(self.window_slot)
                if min(pixel_boxes[index][2:]) >= MIN_FACE_SIDE:
                    track.crops[self.window_slot] = face_crop(frame, pixel_boxes[index])
            visible.append((track.number, box))
        self.visible = tuple(visible)
        self.last_observation = observed_at
        self.global_slot += 1
        self.window_slot += int(sample)
        return len(pixel_boxes)

    def finish_window(self, model, *, rolling=False):
        if self.window_slot != FRAMES:
            raise RuntimeError("The classroom window requires 16 sampled positions.")
        rows, usable = [], []
        for track in self.tracks.values():
            count = len(track.detected_slots)
            if not count and not rolling:
                continue
            usable_frames = len(track.crops)
            status = "ambiguous_track" if track.ambiguous else "insufficient_faces"
            if count == 0:
                status = "face_not_visible"
            elif count >= MIN_FACES > usable_frames and not track.ambiguous:
                status = "face_too_small"
            row = {"id": track.number, "detected_frames": count, "predicted_class": None,
                   "usable_frames": usable_frames, "status": status}
            rows.append(row)
            if usable_frames >= MIN_FACES and not track.ambiguous:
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
                       if not track.ambiguous and self.last_observation - track.last_seen < self.max_gap}
        for track in self.tracks.values():
            if rolling:
                track.crops = {slot - 1: crop for slot, crop in track.crops.items() if slot > 0}
                track.detected_slots = {slot - 1 for slot in track.detected_slots if slot > 0}
            else:
                track.crops.clear()
                track.detected_slots.clear()
        self.window_slot = FRAMES - 1 if rolling else 0
        return rows


def pixel_box(frame, box):
    height, width = frame.shape[:2]
    left, top, box_width, box_height = box
    return (round(left * width), round(top * height),
            round(box_width * width), round(box_height * height))


def annotate(frame, visible, results, orientations=None):
    labels = {row["id"]: DISPLAY_CLASSES[row["predicted_class"]] for row in results
              if row["predicted_class"] is not None}
    output = frame.copy()
    for number, box in visible:
        x, y, w, h = pixel_box(output, box)
        color = (111, 153, 33) if number in labels else (110, 110, 110)
        caption = f"#{number} {labels[number]}" if number in labels else f"#{number}"
        if orientations and number in orientations:
            state, color = {
                "head_turned": ("Menoleh", (30, 161, 236)),
                "front": ("Menghadap depan", (111, 153, 33)),
                "orientation_calibrating": ("Kalibrasi kepala", (110, 110, 110)),
                "orientation_unknown": ("Orientasi belum terbaca", (110, 110, 110)),
            }[orientations[number]]
            caption = f"#{number} {state}"
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(output, caption, (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
        if orientations and number in orientations and number in labels:
            engagement = f"Engagement: {labels[number]}"
            text_width = cv2.getTextSize(engagement, cv2.FONT_HERSHEY_SIMPLEX, .50, 1)[0][0]
            left = max(0, min(x, output.shape[1] - text_width - 7))
            top = min(y + h + 2, output.shape[0] - 22)
            cv2.rectangle(output, (left, top), (left + text_width + 6, top + 20), (30, 30, 30), -1)
            cv2.putText(output, engagement, (left + 3, top + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        .50, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def predict_classroom_video(path, model, detector_name="Haar"):
    capture = cv2.VideoCapture(str(path))
    detector = None
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < FRAMES:
            return None
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            return None
        anchors = np.linspace(0, count - 1, FRAMES, dtype=int).tolist()
        anchor_set = set(anchors)
        preview_index = anchors[FRAMES // 2]
        step = max(1, round(fps / UPLOAD_TRACKING_HZ), ceil(count / UPLOAD_TRACKING_BUDGET))
        tracking_frames = sorted(anchor_set | set(range(0, count, step)))
        detector = create_detector(detector_name)
        # Allow a short loss between updates, while keeping inference on the 16 original anchors.
        tracker = ClassroomTracker(detector, max_gap=max(2, round(fps / step)))
        started = perf_counter()
        detection_counts, detection_ms = [], []
        preview, visible = None, ()
        position = -1
        for index in tracking_frames:
            if index - position > max(1, round(fps / 4)):
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    return None
                position = index - 1
            for _ in range(position + 1, index + 1):
                if not capture.grab():
                    return None
            position = index
            ok, frame = capture.retrieve()
            if not ok:
                return None
            detection_started = perf_counter()
            sampled = index in anchor_set
            detected = tracker.add_frame(frame, sample=sampled)
            detection_ms.append(1000 * (perf_counter() - detection_started))
            if sampled:
                detection_counts.append(detected)
            if index == preview_index:
                preview, visible = frame, tracker.visible
        inference_started = perf_counter()
        rows = tracker.finish_window(model)
        ended = perf_counter()
        return {"rows": rows, "preview": annotate(preview, visible, rows),
                "detection_counts": detection_counts,
                "tracking_frames": len(tracking_frames),
                "preview_seconds": preview_index / fps,
                "mean_detection_tracking_ms": sum(detection_ms) / len(detection_ms),
                "preprocessing_ms": 1000 * (inference_started - started),
                "inference_ms": 1000 * (ended - inference_started),
                "analysis_ms": 1000 * (ended - started)}
    finally:
        capture.release()
        if detector is not None:
            detector.close()


class LiveClassroom:
    def __init__(self, model, tracker=None, *, detector=None, pose_guard=None):
        self.model = model
        self.tracker = (ClassroomTracker(detector, max_gap=LIVE_REENTRY_SECONDS,
                                         reentry_overlap=0.35, reentry_after=1.3)
                        if tracker is None else tracker)
        self.pose_guard = pose_guard
        self.head_motion = {}
        self.next_sample = None
        self.next_tracking = None
        self.last_results = ()
        self.awaiting_result = set()
        self.calibration_requested = Event()
        self.orientations = {}
        self.snapshot = (0, (), 0)
        self.render_state = ((), (), {})

    def recalibrate(self):
        self.calibration_requested.set()

    def update(self, frame, timestamp):
        update_count, _, _ = self.snapshot
        sample = self.next_sample is None or timestamp >= self.next_sample
        if sample or timestamp >= self.next_tracking:
            if self.calibration_requested.is_set():
                self.calibration_requested.clear()
                self.head_motion.clear()
            self.tracker.add_frame(frame, sample=sample, timestamp=timestamp)
            self.next_tracking = timestamp + LIVE_TRACK_INTERVAL
            if sample:
                if self.next_sample is None or timestamp - self.next_sample >= LIVE_SAMPLE_INTERVAL:
                    self.next_sample = timestamp
                self.next_sample += LIVE_SAMPLE_INTERVAL
            visible_ids = {number for number, _ in self.tracker.visible}
            for row in self.last_results:
                number = row["id"]
                if (row["predicted_class"] is not None and number not in visible_ids
                        and number not in self.awaiting_result):
                    track = self.tracker.tracks.get(number)
                    if track is not None:
                        track.crops.clear()
                    self.awaiting_result.add(number)
            self.orientations = {}
            if self.pose_guard is not None:
                for number, box in self.tracker.visible:
                    pixels = pixel_box(frame, box)
                    motion = self.head_motion.setdefault(number, HeadMotion())
                    angles = self.pose_guard(face_crop(frame, pixels)) if min(pixels[2:]) >= MIN_FACE_SIDE else None
                    self.orientations[number] = motion.update(angles)
            collected = self.tracker.window_slot
            if collected == FRAMES:
                self.last_results = tuple(self.tracker.finish_window(self.model, rolling=True))
                self.awaiting_result.difference_update(row["id"] for row in self.last_results
                                                       if row["predicted_class"] is not None)
                self.awaiting_result.intersection_update(self.tracker.tracks)
                self.head_motion = {number: state for number, state in self.head_motion.items()
                                    if number in self.tracker.tracks}
                update_count += 1
            results = []
            for row in self.last_results:
                number = row["id"]
                if row["status"] == "ambiguous_track":
                    results.append(row)
                elif number not in visible_ids:
                    results.append({**row, "status": "face_not_visible", "predicted_class": None})
                elif number in self.awaiting_result:
                    results.append({**row, "status": "awaiting_new_result", "predicted_class": None,
                                    "head_status": self.orientations.get(number)})
                else:
                    results.append({**row, "head_status": self.orientations.get(number)})
            results = tuple(results)
            self.snapshot = (update_count, results, FRAMES if update_count else collected)
            self.render_state = (self.tracker.visible, results, self.orientations)

    def render(self, frame):
        return annotate(frame, *self.render_state)

    def process(self, frame, timestamp):
        self.update(frame, timestamp)
        return self.render(frame)
