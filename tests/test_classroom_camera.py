from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

av = pytest.importorskip("av")
pytest.importorskip("streamlit_webrtc")

from scripts.classroom_camera import ClassroomVideoProcessor


def test_camera_preview_does_not_wait_and_only_queues_latest_frame():
    started, release, completed = Event(), Event(), Event()
    processed = []

    def analyze(_image, timestamp):
        processed.append(timestamp)
        if len(processed) == 1:
            started.set()
            release.wait(5)
        else:
            completed.set()

    detector = Mock()
    live = SimpleNamespace(update=analyze, render_state=((), (), {}))
    with patch("scripts.classroom_camera.create_detector", return_value=detector), patch(
        "scripts.classroom_camera.FACE_LANDMARKER_ASSET", SimpleNamespace(is_file=lambda: False)
    ), patch("scripts.classroom_camera.LiveClassroom", return_value=live), patch(
        "scripts.classroom_camera.perf_counter", side_effect=[1.0, 1.2, 1.4]
    ):
        camera = ClassroomVideoProcessor(None)
        try:
            frame = av.VideoFrame(16, 16, "rgb24")
            assert camera.recv(frame) is frame
            assert started.wait(2)
            assert camera.recv(frame) is frame
            assert camera.recv(frame) is frame
            assert processed == [1.0]
            release.set()
            assert completed.wait(2)
            assert processed == [1.0, 1.4]
        finally:
            release.set()
            camera.on_ended()
            camera._worker.join(timeout=2)
    detector.close.assert_called_once()
