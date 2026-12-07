from copy import deepcopy

from scripts.check_validation_candidate import compare


def run(matrix):
    return {
        "config": {
            "cache": "cache", "batch_size": 4, "epochs": 1, "seed": 42,
            "max_batches": 0, "train_class_counts": [1, 1, 1, 1], "experiment": "trial",
        },
        "history": [{
            "epoch": 1,
            "train": {"confusion_matrix": [[1], [1], [1], [1]]},
            "validation": {"confusion_matrix": matrix, "macro_f1": 0},
        }],
    }


def test_macro_f1_improvement_cannot_hide_zero_very_low_recall():
    reference = run([[0, 0, 19, 0], [0, 20, 137, 0], [0, 0, 500, 391], [0, 0, 200, 385]])
    candidate = deepcopy(reference)
    matrix = candidate["history"][0]["validation"]["confusion_matrix"]
    matrix[1] = [0, 30, 127, 0]

    result = compare(reference, candidate)
    assert result["checks"]["macro_f1_improved"]
    assert not result["checks"]["very_low_detected"]
    assert not result["passed"]

    matrix[0] = [1, 0, 18, 0]
    assert compare(reference, candidate)["passed"]
