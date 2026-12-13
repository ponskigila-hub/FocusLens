from scripts.rescore_merged_labels import SCHEMES, merge, scores


def test_merge_preserves_total_and_moves_low_confusions_to_diagonal():
    matrix = [[0, 2, 16, 1], [0, 22, 109, 26], [0, 55, 557, 279], [0, 19, 318, 248]]
    binary = merge(matrix, SCHEMES["binary"])
    assert binary == [[24, 152], [74, 1402]]
    assert sum(map(sum, binary)) == sum(map(sum, matrix))
    assert scores(binary)["low_recall"] == [24, 176]
