import numpy as np
import torch

from focuslens.inference import BLINK, CROP_INTERVAL, FRAMES, FaceTracker, live_signal, load_model, predict
from focuslens.models import FocusNet


def test_checkpoint_roundtrip_and_predict(tmp_path):
    model = FocusNet("mobilenet_v3_small", "gru", pretrained=False).eval()
    cfg = {"exp": "E2", "backbone": "mobilenet_v3_small", "temporal": "gru"}
    torch.save({"model": model.state_dict(), "config": cfg}, tmp_path / "best.pt")
    loaded, loaded_cfg = load_model(tmp_path / "best.pt")
    clips = np.random.randint(0, 256, (2, FRAMES, 112, 112, 3), dtype=np.uint8)
    p = predict(loaded, clips)
    assert loaded_cfg == cfg and p.shape == (2, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
    with torch.inference_mode():
        x = torch.zeros(1, FRAMES, 3, 112, 112)
        assert torch.allclose(model(x), loaded(x))


def face(x, y, w=100):
    return {"box": (x, y, w, w), "score": 0.9, "yaw": 0.0}


def test_tracker_keeps_ids_and_buffers_at_interval():
    tr, crop = FaceTracker(max_missing=1.0), np.zeros((112, 112, 3), np.uint8)
    a, b = tr.update([face(0, 0), face(400, 0)], [crop, crop], t=0.0)
    assert (a["id"], b["id"]) == (0, 1)
    # wajah bergeser sedikit: ID tetap; terlalu cepat untuk crop baru
    a2, b2 = tr.update([face(410, 5), face(10, 5)], [crop, crop], t=CROP_INTERVAL / 2)
    assert {a2["id"], b2["id"]} == {0, 1} and len(tr.tracks[0]["crops"]) == 1
    tr.update([face(10, 5)], [crop], t=CROP_INTERVAL)
    assert len(tr.tracks[0]["crops"]) == 2
    tr.update([face(10, 5)], [crop], t=CROP_INTERVAL + 1.5)  # wajah 1 hilang > max_missing
    assert set(tr.tracks) == {0}
    (new,) = tr.update([face(900, 300)], [crop], t=CROP_INTERVAL + 1.6)
    assert new["id"] == 2


def test_tracker_collects_behavior_at_its_own_rate():
    tr, crop = FaceTracker(), np.zeros((112, 112, 3), np.uint8)
    for i in range(31):  # 1 detik pada 30 FPS
        (a,) = tr.update([face(0, 0)], [crop], t=i / 30, describe=lambda box: np.zeros(3))
    assert len(a["crops"]) == 2 and 5 <= len(a["behavior"]) <= 6


def test_live_signal():
    def steps(*blinks):
        out = [np.zeros(58) for _ in blinks]
        for s, b in zip(out, blinks):
            s[BLINK] = b
        return out

    assert live_signal({"yaw": -0.5, "behavior": []}) == "Menoleh"
    assert live_signal({"yaw": 0.1, "behavior": steps(0.9, 0.9, 0.9)}) == "Mata tertutup"
    assert live_signal({"yaw": 0.1, "behavior": steps(0.1, 0.9, 0.9)}) is None  # kedipan singkat
    assert live_signal({"yaw": 0.1, "behavior": steps(np.nan, np.nan, np.nan)}) is None
