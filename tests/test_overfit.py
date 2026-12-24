import numpy as np

from focuslens.overfit import calibrate, fit, motion


def test_static_appearance_is_removed():
    x = np.random.default_rng(0).normal(size=(4, 16, 3)).astype(np.float32)
    assert np.allclose(motion(x), motion(x + 100), atol=1e-3)
    c = calibrate(x, np.array(["a", "a", "b", "b"]))
    assert np.allclose(c[:2].mean((0, 1)), 0, atol=1e-5)


def test_fit_learns_separable_classes():
    y = np.arange(1500) % 3
    x = np.repeat(np.eye(3, dtype=np.float32)[y][:, None] * 5, 4, 1)
    r = fit(x, y, x, y, pool="mean")
    assert r["val"]["macro_f1"] > 0.95
