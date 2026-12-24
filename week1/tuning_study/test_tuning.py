"""Lesson 6 quick checks for the two TODOs (no flights, under 2 s):  python3 -m pytest -q test_tuning.py"""
import numpy as np
import pytest

import tuning_study as ts

OK = {"diverged": False, "rms_err": 0.10, "max_err": 0.2, "rms_rate": 1.0, "max_tilt": 30.0}


def test_cost_accuracy_plus_effort():
    assert ts.tracking_cost(OK) == pytest.approx(0.10 + 0.05 * 1.0)


def test_cost_tilt_penalty_only_above_40():
    assert ts.tracking_cost(OK | {"max_tilt": 40.0}) == pytest.approx(0.15)
    assert ts.tracking_cost(OK | {"max_tilt": 44.0}) == pytest.approx(0.15 + 0.05 * 4)


def test_cost_divergence_is_worst():
    bad = {"diverged": True, "rms_err": np.inf, "max_err": np.inf, "rms_rate": np.inf, "max_tilt": np.inf}
    assert ts.tracking_cost(bad) == 10.0
    assert ts.tracking_cost(OK | {"rms_err": 3.0, "rms_rate": 20.0}) < 10.0


def test_objective_clips_logs_and_records(monkeypatch):
    seen = []
    monkeypatch.setattr(ts, "evaluate", lambda g, scenario=None: seen.append(g) or OK)
    hist = []
    theta = np.log([100.0, 1.8, 0.4, 0.5])          # kp_pos far above its bound, kp_att below
    c = ts.objective(theta, hist)
    assert c == pytest.approx(0.15)
    g = seen[0]
    assert g.kp_pos[0] == pytest.approx(ts.BOUNDS["kp_pos"][1])
    assert g.kp_att[0] == pytest.approx(ts.BOUNDS["kp_att"][0])
    assert g.kp_vel[0] == pytest.approx(1.8) and g.ki_vel[1] == pytest.approx(0.4)
    assert g.kp_pos[2] == pytest.approx(1.0)        # z gains untouched
    assert len(hist) == 1 and hist[0]["cost"] == pytest.approx(0.15)
    assert set(hist[0]["gains"]) == set(ts.TUNED_KEYS)
