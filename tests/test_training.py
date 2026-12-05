import json

import numpy as np

from darcy_regularity.training import Protocol, error_bands, load_trained, train, window_check


def test_window_check_rules():
    flat = np.full(500, 1.0)
    assert window_check(flat, 500)["stop"]  # no improvement
    improving = np.linspace(1, 0.1, 500)
    assert not window_check(improving, 500)["stop"]
    early = np.r_[np.linspace(1, 0.1, 100), np.full(400, 0.5)]
    d = window_check(early, 500)
    assert d["stop"] and d["best_epoch"] == 100


def test_bands_sum_to_squared_error():
    rng = np.random.default_rng(0)
    t, p = rng.normal(size=(3, 16, 16)), rng.normal(size=(3, 16, 16))
    rel = np.linalg.norm((p - t).reshape(3, -1), axis=1) / np.linalg.norm(t.reshape(3, -1), axis=1)
    assert np.allclose(error_bands(p, t).sum(axis=1), rel**2)


def test_training_smoke(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 64, 64)).astype(np.float32)
    y = (x * 0.5).astype(np.float32)
    proto = Protocol(batch_size=4, schedule="step", max_epochs=3, initial_epochs=2, check_every=1)
    for name in ("fno12", "unet"):
        out = tmp_path / name
        s = train(name, 0, (x[:8], y[:8]), (x[8:], y[8:]), out, "cpu", log_every=0, protocol=proto)
        assert 2 <= s["stop_epoch"] <= 3 and (out / "best.pt").exists()
        assert len(json.loads((out / "history.json").read_text())["history"]) == s["stop_epoch"]
        load_trained(name, out / "best.pt")
