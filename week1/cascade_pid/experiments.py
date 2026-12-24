"""Lesson 5 experiments. Run one at a time:  python3 experiments.py d1   (d1 .. d5, or all)
Each prints a small table and saves a PNG next to this file."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cascade_pid import CascadedPID, Gains
from sim import (attitude_metrics, make_params, run, run_attitude_step, square_setpoint,
                 step_metrics, step_setpoint)

HERE = pathlib.Path(__file__).resolve().parent


def fmt(m):
    return (f"rise {m['rise_s']:.2f} s | overshoot {m['overshoot_pct']:5.1f} % | "
            f"settle {m['settle_s']:.2f} s | final error {m['final_err_m']:.3f} m")


def d1_position_gain():
    """Outer-loop gain: how kp_pos trades speed for overshoot on a 2 m step in x."""
    p = make_params()
    fig, ax = plt.subplots(figsize=(7, 4))
    for kp in (0.5, 0.95, 2.0, 4.0):
        g = Gains()
        g.kp_pos = np.array([kp, kp, 1.0])
        log = run(CascadedPID(p, g), step_setpoint([2, 0, 0]), t_final=6)
        print(f"kp_pos {kp:4.2f}: {fmt(step_metrics(log))}  peak speed {np.abs(log['v'][:, 0]).max():.2f} m/s")
        ax.plot(log['t'], log['x'][:, 0], label=f"kp_pos={kp}")
    ax.axhline(2, color="k", ls="--", lw=0.8)
    ax.set(xlabel="time (s)", ylabel="x (m)", title="D1: 2 m step, position gain")
    ax.legend(); fig.tight_layout(); fig.savefig(HERE / "d1_position_gain.png", dpi=120)


def d2_integrator():
    """Why the velocity loop has an I term: a wrong mass, and a steady wind."""
    p = make_params()
    for ki_z in (0.0, 2.0):
        g = Gains()
        g.ki_vel = np.array([0.4, 0.4, ki_z])
        ctrl = CascadedPID(p, g, mass_estimate=0.9 * p['mass'])   # controller thinks 10% lighter
        log = run(ctrl, step_setpoint([0, 0, 1.0], t_step=0.0), t_final=8, rate_hz=250)
        print(f"mass 10% low, ki_vel_z {ki_z:.1f}: altitude after 8 s = {log['x'][-1, 2]:.3f} m (target 1.000)")
    for ki in (0.0, 0.4):
        g = Gains()
        g.ki_vel = np.array([ki, ki, 2.0])
        log = run(CascadedPID(p, g), step_setpoint([0, 0, 0]), t_final=10, rate_hz=250, wind=(3.0, 0, 0))
        x5 = log['x'][np.argmin(np.abs(log['t'] - 5)), 0]
        print(f"3 m/s wind along +x, ki_vel_xy {ki:.1f}: x at 5 s = {x5:+.3f} m, at 10 s = {log['x'][-1, 0]:+.3f} m (target 0)")


def _inner_gains(kp_rate, kp_att):
    g = Gains()
    g.kp_rate = np.array([kp_rate, kp_rate, 10.0])
    g.ki_rate = np.zeros(3)
    g.kd_rate = np.zeros(3)
    g.kp_att = np.array([kp_att, kp_att, 2.8])
    g.rate_max = np.radians([1000.0, 1000.0, 1000.0])   # no clipping, so the linear theory applies
    return g


def _tag(m):
    if m['diverged']:
        return "DIVERGED"
    if m['overshoot_pct'] > 100:
        return f"OSCILLATING (overshoot {m['overshoot_pct']:.0f} %)"
    return f"rise {m['rise_s']:.3f} s | overshoot {m['overshoot_pct']:5.1f} %"


def d3_loop_separation():
    """Inner cascade only: a 10 deg pitch step. Slow the rate loop down relative to the attitude loop."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for kp_rate in (25.0, 10.0, 5.0, 3.0):
        log = run_attitude_step(_inner_gains(kp_rate, 6.5))
        zeta = np.sqrt(kp_rate / 6.5) / 2
        print(f"kp_rate {kp_rate:4.1f}, kp_att 6.5 (zeta {zeta:.2f}): {_tag(attitude_metrics(log))}")
        ax.plot(log['t'], log['pitch'], label=f"kp_rate={kp_rate}")
    ax.axhline(10, color="k", ls="--", lw=0.8)
    ax.set(xlabel="time (s)", ylabel="pitch (deg)", title="D3: 10 deg pitch step, rate vs attitude gain")
    ax.legend(); fig.tight_layout(); fig.savefig(HERE / "d3_loop_separation.png", dpi=120)


def d4_motor_lag():
    """Slower motors (Lesson 3, D4) with a normal and an aggressive attitude gain."""
    for tau in (0.005, 0.03, 0.06, 0.1):
        p = make_params(tau_m=tau)
        cols = []
        for kp_att in (6.5, 15.0):
            m = attitude_metrics(run_attitude_step(_inner_gains(25.0, kp_att), params=p, t_final=3))
            cols.append(f"kp_att {kp_att:4.1f} (kp_att*tau {kp_att * tau:4.2f}): {_tag(m)}")
        print(f"tau_m {tau * 1000:5.1f} ms | " + " | ".join(cols))


def d5_square(smooth=False):
    """Lesson 4's square with steps at the corners, now with your own controller."""
    p = make_params()
    log = run(CascadedPID(p), square_setpoint(smooth=smooth), t_final=25, rate_hz=250)
    corners = [(4, 0), (4, 4), (0, 4), (0, 0)]
    for k, (cx, cy) in enumerate(corners):
        seg = (log['t'] >= 5 * (k + 1)) & (log['t'] < 5 * (k + 2))
        prev = np.array([0, 0]) if k == 0 else np.array(corners[k - 1])
        u = (np.array([cx, cy]) - prev) / 4.0
        past = ((log['x'][seg, :2] - [cx, cy]) @ u).max()
        print(f"corner {k + 1} ({cx}, {cy}): overshoot {max(past, 0):.2f} m")
    print(f"position-tracking RMS error: {np.sqrt(np.mean(np.sum((log['x'] - log['x_sp'])**2, 1))):.2f} m")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(log['x_sp'][:, 0], log['x_sp'][:, 1], "k--", lw=1, label="setpoints")
    ax.plot(log['x'][:, 0], log['x'][:, 1], label="your cascade")
    ax.set(xlabel="x East (m)", ylabel="y North (m)", aspect="equal", title="D5: Lesson 4 square")
    ax.legend(); fig.tight_layout()
    fig.savefig(HERE / ("d5_square_smooth.png" if smooth else "d5_square.png"), dpi=120)


EXPS = {"d1": d1_position_gain, "d2": d2_integrator, "d3": d3_loop_separation,
        "d4": d4_motor_lag, "d5": d5_square,
        "stretch": lambda: d5_square(smooth=True)}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in EXPS.items():
        if which == name or (which == "all" and name != "stretch"):
            doc = fn.__doc__ or "square with a smooth (trapezoidal) setpoint and feedforward"
            print(f"--- {name}: {doc.strip().splitlines()[0]}")
            fn()
