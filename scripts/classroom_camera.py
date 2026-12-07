"""Connect the classroom tracker to a browser camera stream."""

from time import perf_counter

import av
from streamlit_webrtc import VideoProcessorBase

from .classroom_inference import LiveClassroom


class ClassroomVideoProcessor(VideoProcessorBase):
    def __init__(self, model):
        self.live = LiveClassroom(model)

    def recv(self, frame):
        image = self.live.process(frame.to_ndarray(format="bgr24"), perf_counter())
        output = av.VideoFrame.from_ndarray(image, format="bgr24")
        output.pts = frame.pts
        if frame.time_base is not None:
            output.time_base = frame.time_base
        return output
