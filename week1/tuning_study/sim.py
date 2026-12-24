"""Lesson 5: a small closed-loop runner around RotorPy's Multirotor.

We step the vehicle ourselves instead of using rotorpy.environments.Environment, so every
loop is visible and runs fast enough for tests. Nothing to fill in here.
"""
import copy

import numpy as np
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.hummingbird_params import quad_params as HUMMINGBIRD

G = 9.81


def make_params(tau_m=None, **overrides):
    """A copy of RotorPy's 0.5 kg 'hummingbird' quadrotor, optionally with a slower motor."""
    p = copy.deepcopy(HUMMINGBIRD)
    if tau_m is not None:
        p['tau_m'] = tau_m
    p.update(overrides)
    return p


def hover_state(p, x0=(0.0, 0.0, 0.0)):
    w_hover = np.sqrt(p['mass'] * G / 4 / p['k_eta'])
    return {'x': np.array(x0, float), 'v': np.zeros(3), 'q': np.array([0, 0, 0, 1.0]),
            'w': np.zeros(3), 'wind': np.zeros(3), 'rotor_speeds': np.full(4, w_hover)}


def step_setpoint(target, t_step=0.5, start=(0.0, 0.0, 0.0), yaw=0.0):
    """Hold `start`, then jump to `target` at t_step (like Lesson 4's corners)."""
    target, start = np.array(target, float), np.array(start, float)

    def flat(t):
        return {'x': target if t >= t_step else start, 'x_dot': np.zeros(3),
                'x_ddot': np.zeros(3), 'yaw': yaw}
    return flat


def square_setpoint(side=4.0, alt=2.5, leg_time=5.0, smooth=False, v_max=1.5, a_max=1.0):
    """Lesson 4's square (ENU), one corner every leg_time seconds.

    smooth=False jumps the setpoint to each corner (a step, like Lesson 4).
    smooth=True moves the setpoint along each edge with a trapezoidal speed profile
    (accelerate at a_max, cruise at v_max, brake at a_max) and sends its velocity and
    acceleration as feedforward, the fix suggested after Lesson 4."""
    pts = np.array([[0, 0, alt], [side, 0, alt], [side, side, alt], [0, side, alt], [0, 0, alt]], float)

    def profile(tau, d):
        t_acc = v_max / a_max
        if a_max * t_acc ** 2 > d:                 # triangle: never reaches v_max
            t_acc = np.sqrt(d / a_max)
        v_peak = a_max * t_acc
        t_cruise = (d - a_max * t_acc ** 2) / v_peak
        T = 2 * t_acc + t_cruise
        if tau <= 0:
            return 0.0, 0.0, 0.0
        if tau < t_acc:
            return 0.5 * a_max * tau ** 2, a_max * tau, a_max
        if tau < t_acc + t_cruise:
            return 0.5 * a_max * t_acc ** 2 + v_peak * (tau - t_acc), v_peak, 0.0
        if tau < T:
            r = T - tau
            return d - 0.5 * a_max * r ** 2, a_max * r, -a_max
        return d, 0.0, 0.0

    def flat(t):
        k = min(int(t // leg_time), len(pts) - 1)
        if not smooth or k == 0:
            return {'x': pts[k], 'x_dot': np.zeros(3), 'x_ddot': np.zeros(3), 'yaw': 0.0}
        a, b = pts[k - 1], pts[k]
        d = np.linalg.norm(b - a)
        u = (b - a) / d
        s, v, acc = profile(t - k * leg_time, d)
        return {'x': a + u * s, 'x_dot': u * v, 'x_ddot': u * acc, 'yaw': 0.0}
    return flat


def run(controller, flat_fn, t_final=6.0, rate_hz=500, params=None, x0=(0.0, 0.0, 0.0),
        wind=(0.0, 0.0, 0.0)):
    """Closed loop: controller and simulator both run at rate_hz. Returns a dict of arrays."""
    p = params or make_params()
    veh = Multirotor(p, initial_state=hover_state(p, x0), control_abstraction='cmd_ctbm')
    s = hover_state(p, x0)
    dt = 1.0 / rate_hz
    n = int(round(t_final * rate_hz))
    log = {k: np.zeros((n, 3)) for k in ('x', 'v', 'w', 'x_sp', 'v_sp', 'w_sp')}
    log['t'] = np.arange(n) * dt
    log['thrust'] = np.zeros(n)
    log['tilt'] = np.zeros(n)
    for i in range(n):
        t = i * dt
        s['wind'] = np.array(wind, float)
        flat = flat_fn(t)
        u = controller.update(t, s, flat)
        log['x'][i], log['v'][i], log['w'][i] = s['x'], s['v'], s['w']
        log['x_sp'][i] = flat['x']
        log['v_sp'][i] = controller.last.get('v_sp', np.zeros(3))
        log['w_sp'][i] = controller.last.get('w_sp', np.zeros(3))
        log['thrust'][i] = u['cmd_thrust']
        qx, qy = s['q'][0], s['q'][1]
        log['tilt'][i] = np.degrees(np.arccos(np.clip(1 - 2 * (qx * qx + qy * qy), -1, 1)))
        s = veh.step(s, u, dt)
        if not np.all(np.isfinite(s['x'])) or np.linalg.norm(s['x']) > 1e3:
            for k in log:
                log[k] = log[k][:i + 1]
            log['diverged'] = True
            return log
    log['diverged'] = False
    return log


def step_metrics(log, axis=0, t_step=0.5, tol=0.05):
    """Rise time (10% to 90%), overshoot (% of step), settling time (within tol*step for good)."""
    t, y = log['t'], log['x'][:, axis]
    m = t >= t_step
    t, y = t[m] - t_step, y[m]
    y0, y1 = y[0], log['x_sp'][-1, axis]
    span = y1 - y0
    frac = (y - y0) / span
    t10 = t[np.argmax(frac >= 0.1)] if np.any(frac >= 0.1) else np.nan
    t90 = t[np.argmax(frac >= 0.9)] if np.any(frac >= 0.9) else np.nan
    overshoot = max(0.0, (frac.max() - 1.0) * 100)
    outside = np.abs(frac - 1.0) > tol
    settle = t[np.where(outside)[0][-1]] if outside.any() else 0.0
    if outside[-1]:
        settle = np.nan
    return {'rise_s': t90 - t10, 'overshoot_pct': overshoot, 'settle_s': settle,
            'final_err_m': abs(y[-1] - y1)}


def run_attitude_step(gains, params=None, pitch_deg=10.0, t_final=1.5, rate_hz=500):
    """Inner cascade only: hover, then command a fixed pitch of pitch_deg at t = 0.

    Uses your attitude_loop() and the rate PID with gains.kp_rate etc. Thrust is held at
    m g / cos(pitch) so the drone does not drop. Returns t and pitch (deg)."""
    from cascade_pid import PID, attitude_loop, quat_to_R
    p = params or make_params()
    veh = Multirotor(p, initial_state=hover_state(p), control_abstraction='cmd_ctbm')
    s = hover_state(p)
    J = np.diag([p['Ixx'], p['Iyy'], p['Izz']])
    rate_pid = PID(gains.kp_rate, gains.ki_rate, gains.kd_rate, gains.i_lim_rate)
    th = np.radians(pitch_deg)
    R_des = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    dt = 1.0 / rate_hz
    n = int(round(t_final * rate_hz))
    t_log, pitch = np.arange(n) * dt, np.zeros(n)
    for i in range(n):
        R = quat_to_R(s['q'])
        pitch[i] = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
        w_sp = attitude_loop(gains, R_des, R)
        alpha = rate_pid.update(w_sp, s['w'], dt)
        u = {'cmd_thrust': p['mass'] * G / np.cos(th), 'cmd_moment': J @ alpha + np.cross(s['w'], J @ s['w'])}
        s = veh.step(s, u, dt)
        if not np.all(np.isfinite(s['q'])) or abs(pitch[i]) > 90:
            return {'t': t_log[:i + 1], 'pitch': pitch[:i + 1], 'diverged': True}
    return {'t': t_log, 'pitch': pitch, 'diverged': False}


def attitude_metrics(log, target_deg=10.0):
    y, t = log['pitch'] / target_deg, log['t']
    if log['diverged']:
        return {'rise_s': np.nan, 'overshoot_pct': np.inf, 'diverged': True}
    t10 = t[np.argmax(y >= 0.1)] if np.any(y >= 0.1) else np.nan
    t90 = t[np.argmax(y >= 0.9)] if np.any(y >= 0.9) else np.nan
    return {'rise_s': t90 - t10, 'overshoot_pct': max(0.0, (y.max() - 1) * 100), 'diverged': False}


def figure8_setpoint(A=2.0, period=8.0, alt=1.0, yaw=0.0):
    """Figure-8 (Lissajous) with full feedforward: x = A sin(wt), y = (A/2) sin(2wt).

    Starts at the origin at altitude `alt`; the drone starts at rest there, so the first
    seconds include a catch-up transient (skip them when scoring)."""
    w = 2 * np.pi / period

    def flat(t):
        s1, c1, s2, c2 = np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t)
        x = np.array([A * s1, 0.5 * A * s2, alt])
        v = np.array([A * w * c1, A * w * c2, 0.0])
        a = np.array([-A * w * w * s1, -2 * A * w * w * s2, 0.0])
        return {'x': x, 'x_dot': v, 'x_ddot': a, 'yaw': yaw}
    return flat
