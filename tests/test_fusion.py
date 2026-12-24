import numpy as np
import torch

from focuslens.inference import load_model, predict
from focuslens.landmarks import DIM, STEPS, summarize
from focuslens.models import FusionNet


def test_summary_handles_missing_faces():
    x = np.random.default_rng(0).normal(size=(2, STEPS, DIM)).astype(np.float32)
    x[1] = np.nan
    s = summarize(x)
    assert s.shape == (2, FusionNet.BEHAVIOR) and np.isfinite(s).all() and s[1, -1] == 1


def test_fusion_checkpoint_roundtrip(tmp_path):
    net = FusionNet(pretrained=False).eval()
    torch.save({"model": net.state_dict(), "config": {"behavior": True, "pool": "mean", "hidden": 32}}, tmp_path / "m.pt")
    clips = np.random.default_rng(0).integers(0, 255, (2, 16, 112, 112, 3), dtype=np.uint8)
    b = np.zeros((2, FusionNet.BEHAVIOR), np.float32)
    p = predict(load_model(tmp_path / "m.pt")[0], clips, b)
    assert np.allclose(p.sum(1), 1, atol=1e-5) and np.allclose(p, predict(net, clips, b), atol=1e-6)
