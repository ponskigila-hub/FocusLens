import numpy as np
import pytest
import torch

from focuslens.dataset import AUGMENT, to_tensor
from focuslens.models import FocusNet
from focuslens.train import class_weights


@pytest.mark.parametrize("backbone", ["scratch", "mobilenet_v3_small"])
@pytest.mark.parametrize("temporal", ["mean", "gru"])
def test_focusnet_output_shape(backbone, temporal):
    model = FocusNet(backbone, temporal, pretrained=False)
    assert model(torch.randn(2, 4, 3, 112, 112)).shape == (2, 3)


def test_frozen_backbone_stays_eval_and_untrainable():
    model = FocusNet("mobilenet_v3_small", "gru", pretrained=False).train()
    assert not model.encoder.frozen.training
    assert not any(p.requires_grad for p in model.encoder.frozen.parameters())
    assert all(p.requires_grad for p in model.encoder.features[-1].parameters())


def test_augment_keeps_shape_and_flips_all_frames_together():
    x = to_tensor(np.random.randint(0, 256, (16, 112, 112, 3), dtype=np.uint8))
    assert AUGMENT(x).shape == (16, 3, 112, 112)
    torch.manual_seed(0)
    same = torch.stack([x[0]] * 16)
    out = AUGMENT(same)
    assert torch.allclose(out[0], out[-1])  # parameter acak sama di semua frame


def test_class_weights_favor_rare_class():
    w = class_weights([0] * 8 + [1] * 4 + [2] * 2)
    assert w[2] > w[1] > w[0]
