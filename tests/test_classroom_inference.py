import numpy as np
import torch

from scripts.classroom_inference import ClassroomTracker, LiveClassroom, WINDOW_SECONDS
from scripts.smoke_preprocess import FRAMES


class BoxDetector:
    def __init__(self, boxes):
        self.boxes = iter(boxes)

    def detectMultiScale(self, *_args, **_kwargs):
        return next(self.boxes)


class ColorClassifier(torch.nn.Module):
    def forward(self, sequences):
        red = sequences[:, :, 0].mean((1, 2, 3))
        blue = sequences[:, :, 2].mean((1, 2, 3))
        return torch.stack((red, blue, torch.zeros_like(red), torch.zeros_like(red)), dim=1)


def test_live_camera_separates_faces_and_keeps_ids_across_windows():
    boxes = [(10, 10, 40, 40), (70, 10, 40, 40)]
    detector = BoxDetector([boxes, list(reversed(boxes))] * FRAMES)
    live = LiveClassroom(ColorClassifier(), ClassroomTracker(detector))
    frame = np.zeros((64, 120, 3), dtype=np.uint8)
    frame[:, :60, 2] = 255
    frame[:, 60:, 0] = 255
    for index in range(2 * FRAMES):
        rendered = live.process(frame, index * (WINDOW_SECONDS / (FRAMES - 1) + 0.02))
        assert rendered.shape == frame.shape
        if (index + 1) % FRAMES == 0:
            windows, rows, _ = live.snapshot
            assert windows == (index + 1) // FRAMES
            assert [(row["id"], row["predicted_class"], row["detected_frames"]) for row in rows] == [
                (1, 0, 16), (2, 1, 16),
            ]


def test_ambiguous_overlap_disqualifies_the_original_tracks():
    boxes = [(10, 10, 40, 40), (70, 10, 40, 40)]
    detector = BoxDetector([boxes] * 8 + [[(30, 10, 60, 40)]] + [boxes] * 7)
    tracker = ClassroomTracker(detector)
    for _ in range(FRAMES):
        tracker.add_frame(np.zeros((64, 120, 3), dtype=np.uint8))
    rows = tracker.finish_window(ColorClassifier())
    assert [row["status"] for row in rows] == [
        "ambiguous_track", "ambiguous_track", "insufficient_faces", "insufficient_faces",
    ]
    assert all(row["predicted_class"] is None for row in rows)


def test_tracker_keeps_normalized_overlays_when_camera_changes_resolution():
    detector = BoxDetector([[(10, 10, 40, 40)], [(20, 20, 80, 80)]])
    live = LiveClassroom(ColorClassifier(), ClassroomTracker(detector))
    live.process(np.zeros((64, 120, 3), dtype=np.uint8), 0)
    large = np.zeros((128, 240, 3), dtype=np.uint8)
    before_resample = live.process(large, .2)
    assert before_resample[20, 20].any()
    assert not before_resample[10, 10].any()
    live.process(large, .7)
    assert [number for number, _ in live.tracker.visible] == [1]


def test_live_hides_previous_estimate_when_face_goes_missing():
    box = [(10, 10, 40, 40)]
    detector = BoxDetector([box] * FRAMES + [[]] * FRAMES)
    live = LiveClassroom(ColorClassifier(), ClassroomTracker(detector))
    frame = np.zeros((64, 120, 3), dtype=np.uint8)
    for index in range(FRAMES):
        live.process(frame, index * .7)
    previous = live.snapshot[1][0]
    assert previous["status"] == "predicted"
    assert previous["detected_frames"] == FRAMES

    live.process(frame, FRAMES * .7)
    lost = live.snapshot[1][0]
    assert lost["status"] == "face_not_visible"
    assert lost["predicted_class"] is None
    assert lost["id"] == previous["id"]
    for index in range(FRAMES + 1, 2 * FRAMES):
        live.process(frame, index * .7)
    assert live.snapshot[1][0]["detected_frames"] == 0
