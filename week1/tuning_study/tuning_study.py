"""Lesson 6 (R&D day): a tuning study of your Lesson 5 cascade on an aggressive figure-8.

Usage (run from the lesson06 folder, venv active):
    python3 tuning_study.py d1        # baseline: default gains on the figure-8
    python3 tuning_study.py d2        # grid sweep of kp_pos x kp_vel  (about 2 to 4 min)
    python3 tuning_study.py d3        # automatic tuning with Nelder-Mead (about 3 to 6 min)
    python3 tuning_study.py d4        # robustness: default vs tuned under 7 off-nominal cases
    python3 tuning_study.py stretch   # optional: min-max tuning over 3 scenarios (about 4 to 8 min)
    python3 tuning_study.py report    # assemble report/README.md and figures from saved results

Each step saves its numbers to results/*.json, so later steps and the report reuse them.
Needs your cascade_pid.py from Lesson 5 in this folder (see the lesson text, C1).
"""
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cascade_pid import CascadedPID, Gains
from sim import figure8_setpoint, make_params, run

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
REP = HERE / "report"
RES.mkdir(exist_ok=True)

# The study trajectory: 2 m figure-8, 6 s period, peak speed about 2.1 m/s, tilts up to about 30 deg.
TRAJ = dict(A=2.0, period=6.0, alt=1.0)
T_FINAL, WARMUP, RATE_HZ = 12.0, 2.0, 200
WORKERS = max(1, (os.cpu_count() or 2) - 1)

# Off-nominal cases for D4. The controller always uses the NOMINAL model; only the vehicle changes.
SCENARIOS = {
    "nominal": {},
    "mass +20% (payload)": {"mass_scale": 1.2},
    "mass -15%": {"mass_scale": 0.85},
    "motors tau 30 ms": {"tau_m": 0.03},
    "motors tau 60 ms": {"tau_m": 0.06},
    "wind 3 m/s from W": {"wind": (3.0, 0.0, 0.0)},
    "payload + slow motors + wind": {"mass_scale": 1.2, "tau_m": 0.03, "wind": (3.0, 0.0, 0.0)},
}

TUNED_KEYS = ("kp_pos", "kp_vel", "ki_vel", "kp_att")   # what D3 tunes (horizontal axes)


# ----------------------------------------------------------------------------- evaluation
def evaluate(gains: Gains, scenario=None):
    """Fly the figure-8 once and return metrics (no plotting)."""
    sc = scenario or {}
    nominal = make_params()
    veh = make_params(tau_m=sc.get("tau_m"), mass=nominal["mass"] * sc.get("mass_scale", 1.0))
    ctrl = CascadedPID(nominal, gains)
    log = run(ctrl, figure8_setpoint(**TRAJ), t_final=T_FINAL, rate_hz=RATE_HZ,
              params=veh, x0=(0.0, 0.0, TRAJ["alt"]), wind=sc.get("wind", (0.0, 0.0, 0.0)))
    return metrics(log)


def metrics(log):
    m = log["t"] >= WARMUP
    if log["diverged"] or m.sum() < 10:
        return {"diverged": True, "rms_err": np.inf, "max_err": np.inf, "rms_rate": np.inf, "max_tilt": np.inf}
    err = np.linalg.norm(log["x"][m] - log["x_sp"][m], axis=1)
    return {"diverged": False,
            "rms_err": float(np.sqrt(np.mean(err ** 2))),            # m
            "max_err": float(err.max()),                             # m
            "rms_rate": float(np.sqrt(np.mean(np.sum(log["w"][m] ** 2, axis=1)))),   # rad/s, effort
            "max_tilt": float(log["tilt"][m].max())}                 # deg


def tracking_cost(m):
    """TODO 1: turn the metrics dict into ONE number to minimise.

    It must reward accuracy, punish aggressiveness, and make divergence the worst possible:
      - start from m['rms_err']                (metres, the main goal)
      - add  w_rate * m['rms_rate']            (rad/s; suggested w_rate = 0.05: 1 rad/s of rate
                                                costs as much as 5 cm of error)
      - add a penalty if m['max_tilt'] > 40    (suggested: 0.05 per degree above 40, because
                                                the tilt limit is 45 and we want margin)
      - return 10.0 if m['diverged']           (worse than any flight that survives)
    """
    if(m['diverged']):
        return(10.0)
    cost=0
    if(m['max_tilt']>40):
        cost += 0.05*(m['max_tilt']-40)
    cost+=(0.05*m['rms_rate'])
    cost+=m['rms_err']
    return(cost)
    raise NotImplementedError("TODO 1: tracking_cost")


def gains_from(**kw):
    """Gains() with the horizontal (x, y) entries of kp_pos, kp_vel, ki_vel, kp_att replaced."""
    g = Gains()
    for k, v in kw.items():
        arr = getattr(g, k).copy()
        arr[:2] = v
        setattr(g, k, arr)
    return g


def gains_summary(g):
    return {k: float(getattr(g, k)[0]) for k in TUNED_KEYS}


def _eval_job(args):
    gains, scenario = args
    return evaluate(gains, scenario)


def evaluate_many(jobs):
    """Run (gains, scenario) jobs in parallel; returns a list of metrics in the same order."""
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(_eval_job, jobs))


def save(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------- D1 baseline
def d1_baseline():
    """Default (PX4-like) gains on the figure-8: how good is 'out of the box'?"""
    g = Gains()
    nominal = make_params()
    log = run(CascadedPID(nominal, g), figure8_setpoint(**TRAJ), t_final=T_FINAL, rate_hz=RATE_HZ,
              x0=(0, 0, TRAJ["alt"]))
    m = metrics(log)
    m["cost"] = tracking_cost(m)
    print(_fmt("default", m))
    save("d1_baseline", {"gains": gains_summary(g), "metrics": m})
    plot_track(log, "Default gains on the figure-8", REP / "d1_baseline.png")


def plot_track(log, title, path):
    path.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(log["x_sp"][:, 0], log["x_sp"][:, 1], "k--", lw=1, label="reference")
    ax[0].plot(log["x"][:, 0], log["x"][:, 1], lw=1.4, label="drone")
    ax[0].set(xlabel="x East (m)", ylabel="y North (m)", aspect="equal", title=title)
    ax[0].legend(loc="upper right", fontsize=8)
    err = np.linalg.norm(log["x"] - log["x_sp"], axis=1)
    ax[1].plot(log["t"], err, lw=1.2)
    ax[1].axvspan(0, WARMUP, color="0.9", label="warm-up (not scored)")
    ax[1].set(xlabel="time (s)", ylabel="position error (m)", title="Tracking error")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- D2 grid
KP_POS_GRID = [0.5, 1.0, 2.0, 3.0, 4.0]
KP_VEL_GRID = [1.0, 1.8, 3.0, 4.5, 6.0, 8.0]


def d2_grid():
    """Sweep the two outer gains and map the cost: where is the good region, where does it break?"""
    jobs = [(gains_from(kp_pos=a, kp_vel=b), None) for a in KP_POS_GRID for b in KP_VEL_GRID]
    t0 = time.time()
    ms = evaluate_many(jobs)
    cost = np.array([tracking_cost(m) for m in ms]).reshape(len(KP_POS_GRID), len(KP_VEL_GRID))
    rms = np.array([m["rms_err"] for m in ms]).reshape(cost.shape)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    best = {"kp_pos": KP_POS_GRID[i], "kp_vel": KP_VEL_GRID[j], "cost": float(cost[i, j]),
            "metrics": ms[i * len(KP_VEL_GRID) + j]}
    print(f"{len(jobs)} flights in {time.time() - t0:.0f} s on {WORKERS} workers")
    print("cost (rows kp_pos, columns kp_vel):")
    print("kp_pos\\kp_vel " + " ".join(f"{b:7.1f}" for b in KP_VEL_GRID))
    for a, row in zip(KP_POS_GRID, cost):
        print(f"{a:12.1f} " + " ".join(f"{c:7.3f}" if c < 10 else "   DIV " for c in row))
    print(f"best: kp_pos {best['kp_pos']}, kp_vel {best['kp_vel']}  ->  {_fmt('', best['metrics'])}")
    save("d2_grid", {"kp_pos": KP_POS_GRID, "kp_vel": KP_VEL_GRID, "cost": cost.tolist(),
                     "rms": rms.tolist(), "best": best})
    fig, ax = plt.subplots(figsize=(6, 4.8))
    im = ax.imshow(np.minimum(cost, 1.0), origin="lower", cmap="viridis_r")
    ax.set_xticks(range(len(KP_VEL_GRID)), KP_VEL_GRID); ax.set_yticks(range(len(KP_POS_GRID)), KP_POS_GRID)
    ax.set(xlabel="kp_vel (1/s)", ylabel="kp_pos (1/s)", title="D2: cost on the figure-8 (lower is better)")
    for (a, b), c in np.ndenumerate(cost):
        ax.text(b, a, "DIV" if c >= 10 else f"{c:.2f}", ha="center", va="center",
                color="w" if c > 0.5 else "k", fontsize=8)
    ax.plot(j, i, "rs", ms=22, mfc="none", mew=2)
    fig.colorbar(im, label="cost (clipped at 1)"); fig.tight_layout()
    REP.mkdir(exist_ok=True); fig.savefig(REP / "d2_grid.png", dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- D3 auto-tune
BOUNDS = {"kp_pos": (0.3, 8.0), "kp_vel": (0.5, 10.0), "ki_vel": (0.0, 3.0), "kp_att": (2.0, 14.0)}


def objective(theta, history):
    """TODO 2: the function Nelder-Mead minimises.

    theta holds log(gain) for the 4 TUNED_KEYS, in that order (searching in log space makes
    'double the gain' the same step size whatever the gain is).
      1. gains = np.exp(theta), then clip each to its BOUNDS entry.
      2. g = gains_from(**dict(zip(TUNED_KEYS, gains)))
      3. m = evaluate(g)            (nominal scenario)
      4. c = tracking_cost(m)
      5. history.append({"gains": dict(...), "cost": c, "metrics": m})   (for the plot and report)
      6. return c
    """
    gains = [float(np.clip(v, *BOUNDS[k])) for k, v in zip(TUNED_KEYS, np.exp(theta))]
    g = gains_from(**dict(zip(TUNED_KEYS, gains)))
    kw = dict(zip(TUNED_KEYS, gains))
    m = evaluate(g) 
    c = tracking_cost(m)
    history.append({"gains": kw, "cost": c, "metrics": m})
    return(c)
    raise NotImplementedError("TODO 2: objective")


def d3_autotune(max_evals=45):
    """Let an optimiser tune 4 gains, starting from the grid's best point."""
    from scipy.optimize import minimize
    grid = load("d2_grid")
    start = Gains()
    x0 = {"kp_pos": float(start.kp_pos[0]), "kp_vel": float(start.kp_vel[0]),
          "ki_vel": float(start.ki_vel[0]), "kp_att": float(start.kp_att[0])}
    if grid:
        x0.update(kp_pos=grid["best"]["kp_pos"], kp_vel=grid["best"]["kp_vel"])
    x0["ki_vel"] = max(x0["ki_vel"], 0.05)               # log(0) is not allowed
    theta0 = np.log([x0[k] for k in TUNED_KEYS])
    history = []
    t0 = time.time()
    res = minimize(objective, theta0, args=(history,), method="Nelder-Mead",
                   options={"maxfev": max_evals, "xatol": 0.02, "fatol": 0.002,
                            "initial_simplex": theta0 + np.vstack([np.zeros(4), 0.4 * np.eye(4)])})
    best = min(history, key=lambda h: h["cost"])
    print(f"{len(history)} flights in {time.time() - t0:.0f} s")
    print("start:", {k: round(v, 2) for k, v in x0.items()}, f"cost {history[0]['cost']:.3f}")
    print("best: ", {k: round(v, 2) for k, v in best["gains"].items()}, f"cost {best['cost']:.3f}")
    print(_fmt("tuned", best["metrics"]))
    save("d3_autotune", {"start": x0, "best": best, "history": history})
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    c = [min(h["cost"], 1.0) for h in history]
    ax.plot(c, ".", color="0.6", label="each flight")
    ax.plot(np.minimum.accumulate(c), "C0", lw=2, label="best so far")
    ax.set(xlabel="flight number", ylabel="cost (clipped at 1)", title="D3: Nelder-Mead tuning")
    ax.legend(); fig.tight_layout(); REP.mkdir(exist_ok=True)
    fig.savefig(REP / "d3_autotune.png", dpi=120); plt.close(fig)
    g = gains_from(**best["gains"])
    log = run(CascadedPID(make_params(), g), figure8_setpoint(**TRAJ), t_final=T_FINAL,
              rate_hz=RATE_HZ, x0=(0, 0, TRAJ["alt"]))
    plot_track(log, "Tuned gains on the figure-8", REP / "d3_tuned.png")


# ----------------------------------------------------------------------------- D4 robustness
def d4_robustness():
    """Default vs tuned under off-nominal conditions. Did we tune the drone, or the simulator?"""
    tuned = load("d3_autotune")
    if tuned is None:
        sys.exit("run d3 first")
    cands = {"default": Gains(), "tuned": gains_from(**tuned["best"]["gains"])}
    jobs = [(g, sc) for g in cands.values() for sc in SCENARIOS.values()]
    ms = evaluate_many(jobs)
    table = {}
    k = 0
    for name in cands:
        table[name] = {}
        for sc in SCENARIOS:
            m = ms[k]; m["cost"] = tracking_cost(m); table[name][sc] = m; k += 1
    print(f"{'scenario':30s} {'default rms / cost':>22s} {'tuned rms / cost':>22s}")
    for sc in SCENARIOS:
        a, b = table["default"][sc], table["tuned"][sc]
        print(f"{sc:30s} {_short(a):>22s} {_short(b):>22s}")
    for name in cands:
        worst = max(table[name].values(), key=lambda m: m["cost"])
        print(f"worst-case cost, {name}: {worst['cost']:.3f}")
    save("d4_robustness", table)


# ----------------------------------------------------------------------------- stretch
ROBUST_SET = ["nominal", "motors tau 60 ms", "payload + slow motors + wind"]


def stretch_robust(max_evals=40):
    """Tune for the WORST of three scenarios instead of the nominal one (min-max tuning)."""
    from scipy.optimize import minimize
    tuned = load("d3_autotune")
    x0 = tuned["best"]["gains"] if tuned else {k: float(getattr(Gains(), k)[0]) for k in TUNED_KEYS}
    x0 = {k: max(v, 0.05) for k, v in x0.items()}
    history = []

    def worst_case(theta):
        gains = [float(np.clip(v, *BOUNDS[k])) for k, v in zip(TUNED_KEYS, np.exp(theta))]
        kw = dict(zip(TUNED_KEYS, gains))
        ms = evaluate_many([(gains_from(**kw), SCENARIOS[s]) for s in ROBUST_SET])
        costs = [tracking_cost(m) for m in ms]
        history.append({"gains": kw, "cost": max(costs), "per_scenario": dict(zip(ROBUST_SET, costs))})
        return max(costs)

    theta0 = np.log([x0[k] for k in TUNED_KEYS])
    t0 = time.time()
    minimize(worst_case, theta0, method="Nelder-Mead",
             options={"maxfev": max_evals, "xatol": 0.02, "fatol": 0.002,
                      "initial_simplex": theta0 + np.vstack([np.zeros(4), -0.4 * np.eye(4)])})
    best = min(history, key=lambda h: h["cost"])
    print(f"{len(history)} evaluations ({3 * len(history)} flights) in {time.time() - t0:.0f} s")
    print("robust gains:", {k: round(v, 2) for k, v in best["gains"].items()})
    for s, c in best["per_scenario"].items():
        print(f"  {s:30s} cost {c:.3f}")
    print(f"worst-case cost {best['cost']:.3f}  (nominal-tuned gains: see d4)")
    save("stretch_robust", {"best": best, "history": history})


# ----------------------------------------------------------------------------- report
def report():
    """Assemble report/README.md from the saved results: a GitHub-ready write-up."""
    d1, d2, d3, d4 = (load(n) for n in ("d1_baseline", "d2_grid", "d3_autotune", "d4_robustness"))
    if not all((d1, d2, d3, d4)):
        sys.exit("run d1, d2, d3 and d4 first")
    gd, gt = d1["gains"], d3["best"]["gains"]
    md = [
        "# Tuning a cascaded PID quadrotor controller on an aggressive figure-8",
        "",
        "PX4-style cascade (position P, velocity PID, attitude P, rate PID) on RotorPy's 0.5 kg quadrotor. "
        f"Reference: {TRAJ['A']} m figure-8, {TRAJ['period']} s period, scored after a {WARMUP} s warm-up. "
        "Cost = RMS position error + 0.05 x RMS body rate + tilt penalty above 40 deg; divergence = 10.",
        "",
        "## Gains",
        "",
        "| Gain (x, y) | Default (PX4-like) | Tuned |", "| --- | --- | --- |",
        *[f"| {k} | {gd[k]:.2f} | {gt[k]:.2f} |" for k in TUNED_KEYS],
        "",
        "## Nominal result",
        "",
        "| | RMS error (m) | Max error (m) | RMS rate (rad/s) | Max tilt (deg) | Cost |", "| --- | --- | --- | --- | --- | --- |",
        _row("Default", d1["metrics"]), _row("Tuned", d3["best"]["metrics"] | {"cost": d3["best"]["cost"]}),
        "",
        "![baseline](d1_baseline.png)", "![tuned](d3_tuned.png)",
        "",
        f"## Grid sweep (kp_pos x kp_vel)\n\nBest grid point: kp_pos {d2['best']['kp_pos']}, kp_vel {d2['best']['kp_vel']}, cost {d2['best']['cost']:.3f}.",
        "", "![grid](d2_grid.png)", "",
        f"## Automatic tuning\n\nNelder-Mead in log-gain space, {len(d3['history'])} flights, started from the grid's best point.",
        "", "![autotune](d3_autotune.png)", "",
        "## Robustness (controller always uses the nominal model)", "",
        "| Scenario | Default RMS (m) | Default cost | Tuned RMS (m) | Tuned cost |", "| --- | --- | --- | --- | --- |",
        *[f"| {sc} | {_v(d4['default'][sc]['rms_err'])} | {_v(d4['default'][sc]['cost'])} | "
          f"{_v(d4['tuned'][sc]['rms_err'])} | {_v(d4['tuned'][sc]['cost'])} |" for sc in SCENARIOS],
        "",
        "## Findings", "", "_(fill in from the lesson's discussion questions)_", "",
        "## Reproduce", "", "```", "pip install rotorpy \"numpy<2\" \"pandas<3\"",
        "python3 tuning_study.py d1 && python3 tuning_study.py d2 && python3 tuning_study.py d3",
        "python3 tuning_study.py d4 && python3 tuning_study.py report", "```",
    ]
    REP.mkdir(exist_ok=True)
    (REP / "README.md").write_text("\n".join(md) + "\n")
    print(f"wrote {REP / 'README.md'}")


# ----------------------------------------------------------------------------- helpers
def _v(x):
    return "DIV" if not np.isfinite(x) or x >= 10 else f"{x:.3f}"


def _row(name, m):
    return (f"| {name} | {_v(m['rms_err'])} | {_v(m['max_err'])} | {_v(m['rms_rate'])} | "
            f"{m['max_tilt']:.1f} | {_v(m.get('cost', np.nan))} |")


def _short(m):
    return "DIVERGED" if m["diverged"] else f"{m['rms_err']:.3f} / {m['cost']:.3f}"


def _fmt(name, m):
    if m["diverged"]:
        return f"{name}: DIVERGED"
    return (f"{name}: RMS error {m['rms_err']:.3f} m | max error {m['max_err']:.3f} m | "
            f"RMS rate {m['rms_rate']:.2f} rad/s | max tilt {m['max_tilt']:.1f} deg"
            + (f" | cost {m['cost']:.3f}" if "cost" in m else ""))


STEPS = {"d1": d1_baseline, "d2": d2_grid, "d3": d3_autotune, "d4": d4_robustness,
         "stretch": stretch_robust, "report": report}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which not in STEPS:
        sys.exit(__doc__)
    print(f"--- {which}: {(STEPS[which].__doc__ or '').strip().splitlines()[0]}")
    STEPS[which]()
