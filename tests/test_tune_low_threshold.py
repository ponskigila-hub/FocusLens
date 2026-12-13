import torch

from scripts.tune_low_threshold import predict, tune


def test_threshold_moves_clips_into_low_group_and_tuning_finds_separating_value():
    probs = torch.tensor([[0.1, 0.25, 0.4, 0.25], [0.05, 0.05, 0.5, 0.4]])
    assert predict(probs, 0.9).tolist() == [2, 2]
    assert predict(probs, 0.3).tolist() == [1, 2]
    labels = torch.tensor([1, 2])
    assert 0.11 <= tune(probs, labels) <= 0.35
