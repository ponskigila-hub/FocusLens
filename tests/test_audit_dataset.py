from scripts.audit_dataset import build_manifest


def test_label_policy_and_split_overlap(tmp_path):
    labels = tmp_path / "Labels"
    labels.mkdir()
    header = "ClipID,Engagement\n"
    (labels / "AllLabels.csv").write_text(
        header + "shared.avi,2\nfallback.avi,0\ntest_only.avi,1\n"
    )
    clips = {
        "Train": ("shared.avi", "fallback.avi", "missing.avi"),
        "Validation": ("shared.avi",),
        "Test": ("test_only.avi",),
    }
    split_labels = {
        "Train": "shared.avi,2\nmissing.avi,1\n",
        "Validation": "shared.avi,3\n",
        "Test": "",
    }
    for split, names in clips.items():
        base = tmp_path / "DataSet" / split
        for name in names:
            if name != "missing.avi":
                participant = "test_person" if split == "Test" else "shared_person"
                clip_path = base / participant / name.removesuffix(".avi") / name
                clip_path.parent.mkdir(parents=True)
                clip_path.touch()
        base.with_suffix(".txt").write_text("\n".join(names))
        (labels / f"{split}Labels.csv").write_text(header + split_labels[split])

    manifest, summary = build_manifest(tmp_path)
    rows = {(row["split"], row["clip_id"]): row for row in manifest}
    assert rows["Train", "shared.avi"]["label_source"] == "TrainLabels.csv"
    assert rows["Train", "fallback.avi"]["label_source"] == "AllLabels.csv"
    assert rows["Train", "fallback.avi"]["engagement"] == "0"
    assert rows["Train", "missing.avi"]["status"] == "missing_video"
    assert rows["Validation", "shared.avi"]["status"] == "label_conflict"
    assert rows["Test", "test_only.avi"]["status"] == "missing_label"
    assert summary["splits"]["Test"]["test_global_only_labels"] == 1
    assert summary["overlaps"]["Train/Validation"] == {
        "participant_ids": ["shared_person"],
        "clip_ids": ["shared.avi"],
    }
