import pytest
import torch

from scripts.landmark_dataset import LandmarkDataset
from scripts.train_mobilenet import MobileNetClipClassifier


def test_missing_landmarks_preserve_the_rgb_path():
    torch.manual_seed(42)
    model = MobileNetClipClassifier(2, use_landmarks=True).eval()
    model.landmark_classifier.weight.data.fill_(1)
    frames = torch.randn(1, 2, 3, 32, 32)
    missing = torch.tensor([[100.0] * 8 + [0.0]])
    valid = torch.tensor([[1.0] * 9])
    with torch.inference_mode():
        rgb_logits = model(frames, torch.zeros(1, 9))
        torch.testing.assert_close(model(frames, missing), rgb_logits)
        torch.testing.assert_close(model(frames, valid), rgb_logits + 9)


def test_missing_landmark_row_is_a_dataset_error(tmp_path):
    class OneClip:
        examples = [(tmp_path / "clip.npz", 2)]

    with pytest.raises(ValueError, match="rows differ"):
        LandmarkDataset(OneClip(), [], "Train")
