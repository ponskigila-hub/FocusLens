import torch

from scripts.train_mobilenet import augment_clip


def test_augmentation_keeps_shape_dtype_and_applies_one_draw_to_all_frames():
    torch.manual_seed(0)
    frame = torch.randint(0, 256, (1, 3, 112, 112), dtype=torch.uint8)
    out = augment_clip(frame.repeat(16, 1, 1, 1))
    assert out.shape == (16, 3, 112, 112) and out.dtype == torch.uint8
    assert all(torch.equal(out[0], out[i]) for i in range(16))
