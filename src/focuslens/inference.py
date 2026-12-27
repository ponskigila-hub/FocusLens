"""Inferensi bersama untuk evaluate, benchmark, dan aplikasi."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from focuslens.dataset import NORMALIZE, to_tensor
from focuslens.models import FocusNet, FusionNet

FRAMES = 16
STEPS = 50
STEP_INTERVAL = 10.0 / STEPS  # fitur perilaku E6: 5 kali per detik
CROP_INTERVAL = 10.0 / FRAMES  # DAiSEE: 16 frame tersebar di klip 10 detik -> satu crop tiap 0,625 s
# jendela webcam E6, ±3 detik: macro-F1 Validation 0,471, dibanding 0,495 pada 10 detik
LIVE_CROPS, LIVE_STEPS = 5, 15
BLINK = slice(9, 11)  # blendshape eyeBlinkLeft dan eyeBlinkRight


def load_model(path: Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    # weights_only: checkpoint datang dari mesin lain, jadi pickle sembarang tidak boleh dijalankan
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    # bobot datang dari checkpoint
    model = (FusionNet(cfg["pool"], cfg["hidden"], pretrained=False) if cfg.get("behavior")
             else FocusNet(cfg["backbone"], cfg["temporal"], pretrained=False))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


@torch.inference_mode()
def predict(model: nn.Module, clips: np.ndarray, behavior: np.ndarray | None = None) -> np.ndarray:
    """clips uint8 [B, T, H, W, 3] -> probabilitas [B, 3]. FusionNet juga butuh landmarks.summarize(...)."""
    x = torch.stack([NORMALIZE(to_tensor(c)) for c in clips])
    device = next(model.parameters()).device
    extra = () if behavior is None else (torch.from_numpy(behavior).to(device),)
    return torch.softmax(model(x.to(device), *extra), 1).cpu().numpy()


class FaceTracker:
    """ID sementara per wajah: cocokkan ke track terdekat, buffer crop tiap CROP_INTERVAL detik."""

    def __init__(self, max_missing: float = 2.0):
        self.tracks: dict[int, dict] = {}
        self.next_id, self.max_missing = 0, max_missing

    def update(self, faces: list[dict], crops: list[np.ndarray], t: float, describe=None) -> list[dict]:
        """describe(box) -> fitur perilaku, hanya untuk model fusi. faces dari FaceCropper.detect; crops sejajar dengan faces. Mengembalikan track yang terlihat."""
        free, seen = dict(self.tracks), []
        for face, crop in sorted(zip(faces, crops), key=lambda fc: -fc[0]["box"][2] * fc[0]["box"][3]):
            x, y, w, h = face["box"]
            c = np.array([x + w / 2, y + h / 2])
            near = [(np.linalg.norm(c - tr["center"]), tid) for tid, tr in free.items()]
            dist, tid = min(near, default=(np.inf, None))
            if dist > max(w, h):  # terlalu jauh: wajah baru
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"id": tid, "crops": deque(maxlen=FRAMES), "last_crop": -np.inf, "probs": None,
                                    "behavior": deque(maxlen=STEPS), "last_step": -np.inf}
            else:
                free.pop(tid)
            tr = self.tracks[tid]
            tr.update(center=c, box=face["box"], yaw=face["yaw"], last_seen=t)
            if t - tr["last_crop"] >= CROP_INTERVAL:
                tr["crops"].append(crop)
                tr["last_crop"] = t
            if describe and t - tr["last_step"] >= STEP_INTERVAL:
                tr["behavior"].append(describe(face["box"]))
                tr["last_step"] = t
            seen.append(tr)
        for tid in [tid for tid, tr in self.tracks.items() if t - tr["last_seen"] > self.max_missing]:
            del self.tracks[tid]
        return seen


def live_signal(track: dict) -> str | None:
    """Tanda yang terbaca langsung dari wajah, tanpa menunggu jendela model.

    Peserta DAiSEE hampir selalu menghadap depan, jadi model tidak pernah belajar mengenali kepala yang menoleh."""
    if abs(track["yaw"]) > 0.35:  # kira-kira 25 derajat; 0,4% frame Validation
        return "Menoleh"
    eyes = list(track["behavior"])[-3:]  # 0,6 detik, supaya kedipan biasa tidak terhitung
    if len(eyes) == 3 and all(e[BLINK].min() > 0.5 for e in eyes):
        return "Mata tertutup"
    return None
