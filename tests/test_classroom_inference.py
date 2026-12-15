import numpy as np
import torch

from scripts.classroom_inference import ClassroomTracker, LiveClassroom, WINDOW_SECONDS, annotate
from scripts.classroom_head_pose import HeadMotion
from scripts.smoke_preprocess import FRAMES


class BoxDetector:
    def __init__(self, boxes):
        self.boxes = iter(boxes)

    def __call__(self, _frame):
        return next(self.boxes)


class ColorClassifier(torch.nn.Module):
    def forward(self, sequences):
        red = sequences[:, :, 0].mean((1, 2, 3))
        blue = sequences[:, :, 2].mean((1, 2, 3))
        return torch.stack((red, blue), dim=1)


def test_upload_and_live_overlays_show_only_binary_engagement_labels(monkeypatch):
    captions = []
    monkeypatch.setattr("scripts.classroom_inference.cv2.putText",
                        lambda _frame, caption, *_args: captions.append(caption))
    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    visible = [(index, (.1, .2, .25, .5)) for index in range(3)]
    rows = [{"id": index, "predicted_class": label} for index, label in enumerate((0, 1, None))]
    annotate(frame, visible, rows)
    assert captions == ["#0 Low", "#1 High", "#2"]
    captions.clear()
    annotate(frame, visible, rows, dict.fromkeys(range(3), "front"))
    assert [caption for caption in captions if caption.startswith("Engagement")] == [
        "Engagement: Low", "Engagement: High",
    ]


def test_live_camera_separates_faces_and_keeps_ids_as_the_window_slides():
    boxes = [(10, 10, 40, 40), (70, 10, 40, 40)]
    detector = BoxDetector([boxes, list(reversed(boxes))] * FRAMES)
    live = LiveClassroom(ColorClassifier(), ClassroomTracker(detector))
    frame = np.zeros((64, 120, 3), dtype=np.uint8)
    frame[:, :60, 2] = 255
    frame[:, 60:, 0] = 255
    for index in range(2 * FRAMES):
        rendered = live.process(frame, index * (WINDOW_SECONDS / (FRAMES - 1) + 0.02))
        assert rendered.shape == frame.shape
        if index >= FRAMES - 1:
            updates, rows, collected = live.snapshot
            assert updates == index - FRAMES + 2 and collected == FRAMES
            assert [(row["id"], row["predicted_class"], row["detected_frames"]) for row in rows] == [
                (1, 0, 16), (2, 1, 16),
            ]


def test_live_engagement_changes_before_another_full_window():
    box = [(10, 10, 40, 40)]
    live = LiveClassroom(ColorClassifier(), detector=BoxDetector([box] * (FRAMES + 1)))
    red = np.zeros((64, 120, 3), dtype=np.uint8)
    red[:, :, 2] = 255
    blue = red[:, :, ::-1].copy()
    frames = [red] * (FRAMES // 2) + [np.zeros_like(red)] + [blue] * (FRAMES // 2 - 1)
    for index, frame in enumerate(frames):
        live.update(frame, index * .7)
    assert live.snapshot[1][0]["predicted_class"] == 0
    live.update(blue, FRAMES * .7)
    assert live.snapshot[0] == 2
    assert live.snapshot[1][0]["predicted_class"] == 1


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
    before_resample = live.process(large, .1)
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
    assert live.snapshot[1] == ()


def test_small_face_is_tracked_without_predicting_engagement():
    box = [(10, 10, 25, 25)]
    tracker = ClassroomTracker(BoxDetector([box] * FRAMES))
    for _ in range(FRAMES):
        assert tracker.add_frame(np.zeros((64, 120, 3), dtype=np.uint8)) == 1
    row, = tracker.finish_window(ColorClassifier())
    assert row["detected_frames"] == FRAMES
    assert row["usable_frames"] == 0
    assert row["status"] == "face_too_small"
    assert row["predicted_class"] is None


def test_intermediate_observations_follow_motion_without_counting_as_model_samples():
    boxes = [[(10 + 12 * i, 10, 40, 40)] for i in range(1 + 3 * (FRAMES - 1))]
    tracker = ClassroomTracker(BoxDetector(boxes))
    frame = np.zeros((64, 620, 3), dtype=np.uint8)
    for index in range(len(boxes)):
        tracker.add_frame(frame, sample=index % 3 == 0)
    row, = tracker.finish_window(ColorClassifier())
    assert row["id"] == 1
    assert row["detected_frames"] == row["usable_frames"] == FRAMES


def test_live_reuses_id_after_a_short_gap_without_reusing_the_label():
    box = [(10, 10, 40, 40)]
    detector = BoxDetector([box] * FRAMES + [[]] * 4 + [box] * (FRAMES - 4))
    live = LiveClassroom(ColorClassifier(), detector=detector)
    frame = np.zeros((64, 120, 3), dtype=np.uint8)
    for index in range(2 * FRAMES):
        live.process(frame, index * .7)
        if index == FRAMES + 4:
            assert [number for number, _ in live.tracker.visible] == [1]
            row, = live.snapshot[1]
            assert row["status"] == "awaiting_new_result"
            assert row["predicted_class"] is None
    row, = live.snapshot[1]
    assert row["id"] == 1 and row["status"] == "predicted"
    assert row["detected_frames"] == FRAMES - 4


def test_live_does_not_reassign_an_old_id_to_a_different_position():
    old_box = [(10, 10, 40, 40)]
    new_box = [(54, 10, 40, 40)]
    live = LiveClassroom(ColorClassifier(), detector=BoxDetector([old_box, [], [], new_box]))
    frame = np.zeros((64, 120, 3), dtype=np.uint8)
    for index in range(4):
        live.process(frame, index * .7)
    assert [number for number, _ in live.tracker.visible] == [2]


def test_live_head_turn_does_not_hide_the_last_completed_engagement():
    box = [(10, 10, 40, 40)]
    poses = iter([(32, 31)] * FRAMES + [(45, 31), (45, 31), (32, 31)])
    live = LiveClassroom(ColorClassifier(), detector=BoxDetector([box] * (FRAMES + 3)),
                         pose_guard=lambda _: next(poses))
    frame = np.zeros((64, 120, 3), dtype=np.uint8)
    interval = .67
    for index in range(FRAMES):
        live.process(frame, index * interval)
    assert live.snapshot[1][0]["status"] == "predicted"
    last = (FRAMES - 1) * interval
    live.process(frame, last + .19)
    assert live.snapshot[1][0]["head_status"] == "front"
    live.process(frame, last + .38)
    windows, rows, collected = live.snapshot
    assert windows == 1 and collected == FRAMES
    assert rows[0]["id"] == 1
    assert rows[0]["head_status"] == "head_turned" and rows[0]["predicted_class"] is not None
    live.recalibrate()
    live.process(frame, last + .57)
    assert live.snapshot[1][0]["head_status"] == "orientation_calibrating"
    assert live.snapshot[1][0]["predicted_class"] is not None


def test_small_turns_use_each_tracks_neutral_position_and_hysteresis():
    motion = HeadMotion()
    for yaw in (8, 9, 10, 9):
        assert motion.update((yaw, 0)) == "orientation_calibrating"
    assert motion.update((9, 0)) == "front"
    assert motion.update((21, 0)) == "front"
    assert motion.update((21, 0)) == "head_turned"
    assert motion.update((18, 0)) == "head_turned"
    assert motion.update(None) == "orientation_unknown"
    assert motion.update((16, 0)) == "front"
