"""Run classroom analysis off the video path with a single latest-frame slot."""

import logging
from threading import Condition, Thread
from time import perf_counter

import av
from streamlit_webrtc import VideoProcessorBase

from .classroom_detectors import create_detector
from .classroom_head_pose import FACE_LANDMARKER_ASSET, HeadPoseGuard
from .classroom_inference import LIVE_TRACK_INTERVAL, LiveClassroom


LOGGER = logging.getLogger(__name__)


class ClassroomVideoProcessor(VideoProcessorBase):
    def __init__(self, model, detector_name="BlazeFace"):
        self.detector = create_detector(detector_name)
        try:
            self.pose_guard = HeadPoseGuard() if FACE_LANDMARKER_ASSET.is_file() else None
        except Exception:
            self.detector.close()
            raise
        self.live = LiveClassroom(model, detector=self.detector, pose_guard=self.pose_guard)
        self.error = False
        self.input_size = None
        self._changed = Condition()
        self._pending = None
        self._stopped = False
        self._next_submission = 0.0
        self._worker = Thread(target=self._analyze, name="focuslens-camera-analysis", daemon=True)
        self._worker.start()

    def _analyze(self):
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._stopped or self._pending is not None)
                    if self._stopped:
                        return
                    image, timestamp = self._pending
                    self._pending = None
                self.live.update(image, timestamp)
        except Exception:
            self.error = True
            LOGGER.exception("FocusLens camera analysis failed")
        finally:
            try:
                self.detector.close()
            finally:
                if self.pose_guard is not None:
                    self.pose_guard.close()

    def recv(self, frame):
        timestamp = perf_counter()
        self.input_size = (frame.width, frame.height)
        image = None
        if timestamp >= self._next_submission and not self.error:
            image = frame.to_ndarray(format="bgr24")
            self._next_submission = timestamp + LIVE_TRACK_INTERVAL
            with self._changed:
                if not self._stopped:
                    self._pending = (image, timestamp)
                    self._changed.notify()
        if not self.live.render_state[0] or self.error:
            return frame
        if image is None:
            image = frame.to_ndarray(format="bgr24")
        output = av.VideoFrame.from_ndarray(self.live.render(image), format="bgr24")
        output.pts = frame.pts
        if frame.time_base is not None:
            output.time_base = frame.time_base
        return output

    def on_ended(self):
        with self._changed:
            self._stopped = True
            self._pending = None
            self._changed.notify()
