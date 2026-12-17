"""Inferensi bersama untuk evaluate, benchmark, dan aplikasi."""
from collections import deque
from pathlib import Path

import numpy as np
import torch

from focuslens.dataset import NORMALIZE, to_tensor
from focuslens.models import FocusNet

FRAMES = 16
CROP_INTERVAL = 10.0 / FRAMES  # DAiSEE: 16 frame tersebar di klip 10 detik -> satu crop tiap 0,625 s


def load_model(path: Path, device: str = "cpu") -> tuple[FocusNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = FocusNet(cfg["backbone"], cfg["temporal"], pretrained=False)  # bobot datang dari checkpoint
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


@torch.inference_mode()
def predict(model: FocusNet, clips: np.ndarray) -> np.ndarray:
    """clips uint8 [B, T, H, W, 3] -> probabilitas [B, 3]."""
    x = torch.stack([NORMALIZE(to_tensor(c)) for c in clips])
    device = next(model.parameters()).device
    return torch.softmax(model(x.to(device)), 1).cpu().numpy()


class FaceTracker:
    """ID sementara per wajah: cocokkan ke track terdekat, buffer crop tiap CROP_INTERVAL detik."""

    def __init__(self, max_missing: float = 2.0):
        self.tracks: dict[int, dict] = {}
        self.next_id, self.max_missing = 0, max_missing

    def update(self, faces: list[dict], crops: list[np.ndarray], t: float) -> list[dict]:
        """faces dari FaceCropper.detect; crops sejajar dengan faces. Mengembalikan track yang terlihat."""
        free, seen = dict(self.tracks), []
        for face, crop in sorted(zip(faces, crops), key=lambda fc: -fc[0]["box"][2] * fc[0]["box"][3]):
            x, y, w, h = face["box"]
            c = np.array([x + w / 2, y + h / 2])
            near = [(np.linalg.norm(c - tr["center"]), tid) for tid, tr in free.items()]
            dist, tid = min(near, default=(np.inf, None))
            if dist > max(w, h):  # terlalu jauh: wajah baru
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"id": tid, "crops": deque(maxlen=FRAMES), "last_crop": -np.inf, "probs": None}
            else:
                free.pop(tid)
            tr = self.tracks[tid]
            tr.update(center=c, box=face["box"], last_seen=t)
            if t - tr["last_crop"] >= CROP_INTERVAL:
                tr["crops"].append(crop)
                tr["last_crop"] = t
            seen.append(tr)
        for tid in [tid for tid, tr in self.tracks.items() if t - tr["last_seen"] > self.max_missing]:
            del self.tracks[tid]
        return seen
