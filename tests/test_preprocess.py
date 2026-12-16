import cv2
import numpy as np

from focuslens.preprocess import crop, sample_frames


def test_crop_is_square_and_clamped_at_edges():
    img = np.zeros((480, 640, 3), np.uint8)
    assert crop(img, (600, 440, 80, 80), 112).shape == (112, 112, 3)  # box keluar tepi kanan-bawah
    assert crop(img, (0, 0, 50, 100), 112).shape == (112, 112, 3)


def test_sample_frames_spreads_evenly(tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(60):
        w.write(np.full((48, 64, 3), i * 4, np.uint8))  # kecerahan menandai indeks frame
    w.release()
    frames, total = sample_frames(path, 4)
    assert total == 60 and len(frames) == 4 and all(f is not None for f in frames)
    levels = [int(f.mean()) for f in frames]
    assert levels == sorted(levels) and levels[0] < 10 and levels[-1] > 220  # frame pertama s/d terakhir
