import json

import numpy as np

from scripts import audit_frame_cache


def test_audit_reconciles_cached_rejected_and_missing_clips(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "split,engagement,status,clip_id,video_path\n"
        "Train,0,eligible,first.avi,first.avi\n"
        "Train,0,eligible,second.avi,second.avi\n"
        "Validation,1,eligible,third.avi,third.avi\n"
    )
    cache = tmp_path / "cache"
    train = cache / "Train"
    train.mkdir(parents=True)
    for clip, status in (("first", "cached"), ("second", "insufficient_faces")):
        (train / f"{clip}.avi.json").write_text(json.dumps({
            "clip_id": f"{clip}.avi", "video_path": f"{clip}.avi", "split": "Train",
            "engagement": "0", "status": status, "detected_faces": 16,
        }))
    np.savez(train / "first.avi.npz", frames=np.zeros((16, 112, 112, 3), dtype=np.uint8),
             observed=np.ones(16, dtype=bool))

    result = audit_frame_cache.audit_cache(cache, manifest)

    assert result["splits"]["Train"]["0"] == {
        "eligible": 2, "cached": 1, "insufficient_faces": 1, "frames_detected": 16,
    }
    assert result["splits"]["Validation"]["1"]["invalid_or_missing_report"] == 1
    assert [issue["clip_id"] for issue in result["verification_issues"]] == ["third.avi"]
