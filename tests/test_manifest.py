import pytest

from focuslens.labels import map_label
from focuslens.manifest import build


@pytest.mark.parametrize("boredom,engagement,expected", [
    (0, 3, "Fokus"), (1, 2, "Fokus"), (2, 2, "Bosan"), (3, 3, "Bosan"),
    (0, 1, "Terdistraksi"), (3, 0, "Terdistraksi"),  # distraksi menang atas bosan
])
def test_map_label(boredom, engagement, expected):
    assert map_label(boredom, engagement) == expected


def make_dataset(root, clips, labels, all_labels=None):
    header = "ClipID,Boredom,Engagement,Confusion,Frustration \n"  # spasi asli DAiSEE
    (root / "Labels").mkdir(parents=True)
    for split in ("Train", "Validation", "Test"):
        rows = "".join(f"{c}.avi,{b},{e},0,0\n" for c, (b, e) in labels.get(split, {}).items())
        (root / f"Labels/{split}Labels.csv").write_text(header + rows)
    rows = "".join(f"{c}.avi,{b},{e},0,0\n" for c, (b, e) in (all_labels or {}).items())
    (root / "Labels/AllLabels.csv").write_text(header + rows)
    for split, ids in clips.items():
        for c in ids:
            d = root / "DataSet" / split / c[:6] / c
            d.mkdir(parents=True)
            (d / f"{c}.avi").write_bytes(b"")


def test_build_fallback_and_exclusions(tmp_path):
    make_dataset(
        tmp_path,
        clips={"Train": ["1100011001", "1100011002"], "Validation": [], "Test": ["5000011001", "5000011002"]},
        labels={"Train": {"1100011001": (0, 3), "1100019999": (0, 3)}, "Test": {"5000011001": (2, 2)}},
        all_labels={"1100011002": (0, 1), "5000011002": (0, 3)},
    )
    rows, summary = build(tmp_path)
    by_id = {r["clip_id"]: r for r in rows}
    assert by_id["1100011002"]["label"] == "Terdistraksi"
    assert by_id["1100011002"]["label_source"] == "AllLabels.csv"
    assert "5000011002" not in by_id  # Test tidak boleh memakai fallback
    assert summary["splits"]["Test"]["excluded"]["video_without_label"]["count"] == 1
    assert summary["splits"]["Train"]["excluded"]["label_without_video"]["clips"] == ["1100019999"]


def test_build_rejects_subject_overlap(tmp_path):
    make_dataset(tmp_path, clips={"Train": ["1100011001"], "Test": ["1100011002"]},
                 labels={"Train": {"1100011001": (0, 3)}, "Test": {"1100011002": (0, 3)}})
    with pytest.raises(ValueError, match="lebih dari satu split"):
        build(tmp_path)
