import torch

from scripts.check_robustness import CONDITIONS, perturb


def test_perturbations_keep_shape_and_range_and_clean_is_identity():
    clips = torch.rand(2, 16, 3, 112, 112)
    assert torch.equal(perturb(clips, "none", None), clips)
    for kind, value in CONDITIONS.values():
        out = perturb(clips, kind, value)
        assert out.shape == clips.shape
        assert out.min() >= 0 and out.max() <= 1


def test_brightness_scales_and_low_resolution_removes_detail():
    clips = torch.full((1, 16, 3, 112, 112), 0.5)
    assert torch.allclose(perturb(clips, "brightness", 0.6), torch.full_like(clips, 0.3))
    noisy = torch.rand(1, 16, 3, 112, 112)
    assert perturb(noisy, "resolution", 28).std() < noisy.std()
