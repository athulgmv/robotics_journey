"""Lesson 5 tests. Run:  python3 -m pytest -q test_cascade_pid.py   (about 15 s)"""
import numpy as np
import pytest

from cascade_pid import PID, Gains, CascadedPID, attitude_loop, position_loop, thrust_and_attitude
from sim import attitude_metrics, make_params, run, run_attitude_step, step_metrics, step_setpoint

G = 9.81


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# ---------- PID ----------
def test_pid_proportional_only():
    pid = PID([2, 2, 2], [0, 0, 0], [0, 0, 0], i_lim=1.0)
    out = pid.update([1, 0, -1], [0, 0, 0], 0.01)
    assert np.allclose(out, [2, 0, -2])


def test_pid_integral_accumulates_and_clamps():
    pid = PID([0, 0, 0], [1, 1, 1], [0, 0, 0], i_lim=0.5)
    for _ in range(10):
        out = pid.update([1, 0, 0], [0, 0, 0], 0.01)
    assert out[0] == pytest.approx(0.1, abs=1e-9)          # 10 steps * 0.01 s * error 1
    for _ in range(1000):
        out = pid.update([1, 0, 0], [0, 0, 0], 0.01)
    assert out[0] == pytest.approx(0.5, abs=1e-9)          # clamped at i_lim


def test_pid_derivative_on_measurement_has_no_setpoint_kick():
    pid = PID([0, 0, 0], [0, 0, 0], [1, 1, 1], i_lim=1.0)
    pid.update([0, 0, 0], [0, 0, 0], 0.01)
    out = pid.update([5, 0, 0], [0, 0, 0], 0.01)           # setpoint jumps, measurement does not
    assert np.allclose(out, 0)
    out = pid.update([5, 0, 0], [0.1, 0, 0], 0.01)         # measurement moves +0.1 in 0.01 s
    assert out[0] == pytest.approx(-10.0)


# ---------- position loop ----------
def test_position_loop_p_and_feedforward():
    g = Gains()
    v = position_loop(g, [1, 0, 2], np.zeros(3), np.array([0.5, 0, 0]))
    assert np.allclose(v, [0.95 + 0.5, 0, 2.0])


def test_position_loop_clips_speed_keeping_direction():
    g = Gains()
    g.v_max_xy = 2.0
    v = position_loop(g, [30, 40, 100], np.zeros(3), np.zeros(3))
    assert np.linalg.norm(v[:2]) == pytest.approx(2.0)
    assert v[0] / v[1] == pytest.approx(30 / 40)
    assert v[2] == pytest.approx(g.v_max_z)


# ---------- thrust and attitude ----------
def test_hover_needs_mg_and_level_attitude():
    f, R = thrust_and_attitude(Gains(), np.zeros(3), 0.0, 0.5)
    assert f == pytest.approx(0.5 * G)
    assert np.allclose(R, np.eye(3), atol=1e-9)


def test_yaw_90_points_body_x_north():
    _, R = thrust_and_attitude(Gains(), np.zeros(3), np.pi / 2, 0.5)
    assert np.allclose(R[:, 0], [0, 1, 0], atol=1e-9)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_forward_accel_tilts_toward_x_and_respects_tilt_limit():
    g = Gains()
    f, R = thrust_and_attitude(g, np.array([G, 0, 0]), 0.0, 1.0)  # asks for 45 deg exactly
    assert R[0, 2] > 0                                            # body z leans toward +x
    assert np.degrees(np.arccos(R[2, 2])) == pytest.approx(45, abs=1e-6)
    _, R = thrust_and_attitude(g, np.array([5 * G, 0, 0]), 0.0, 1.0)
    assert np.degrees(np.arccos(R[2, 2])) == pytest.approx(45, abs=1e-6)


# ---------- attitude loop ----------
def test_attitude_loop_zero_error():
    assert np.allclose(attitude_loop(Gains(), np.eye(3), np.eye(3)), 0)


def test_attitude_loop_sign_and_size():
    g = Gains()
    w = attitude_loop(g, np.eye(3), rot_x(0.1))      # body rolled +0.1 rad past the target
    assert w[0] == pytest.approx(-6.5 * np.sin(0.1), rel=1e-6)
    assert abs(w[1]) < 1e-12 and abs(w[2]) < 1e-12


# ---------- closed loop in RotorPy ----------
def test_closed_loop_hover_holds():
    p = make_params()
    log = run(CascadedPID(p), step_setpoint([0, 0, 0]), t_final=2.0, rate_hz=250)
    assert not log['diverged']
    assert np.abs(log['x']).max() < 0.01


def test_closed_loop_step_in_x():
    p = make_params()
    log = run(CascadedPID(p), step_setpoint([1, 0, 0]), t_final=4.0, rate_hz=250)
    m = step_metrics(log)
    assert not log['diverged']
    assert m['overshoot_pct'] < 15
    assert abs(log['x'][-1, 0] - 1) < 0.1


def test_inner_cascade_pitch_step():
    m = attitude_metrics(run_attitude_step(Gains(), t_final=1.0))
    assert not m['diverged'] and m['rise_s'] < 0.4 and m['overshoot_pct'] < 10
