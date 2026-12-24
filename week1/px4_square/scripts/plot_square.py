#!/usr/bin/env python3
"""Lesson 4: plot the square flight from the CSV written by offboard_square_node.
Usage: plot_square.py [/tmp/px4_square.csv]   -> saves px4_square.png next to the CSV."""
import csv
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/px4_square.csv")
rows = list(csv.DictReader(path.open()))
f = {k: [float(r[k]) for r in rows] for k in rows[0]}
t = f["t"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
# Top view, drawn East-right / North-up like a map (so swap NED x,y for plotting).
ax[0].plot(f["sp_e"], f["sp_n"], "k--", lw=1, label="setpoints")
ax[0].plot(f["e"], f["n"], lw=1.5, label="PX4 estimate")
ax[0].set(xlabel="East (m)", ylabel="North (m)", title="Top view", aspect="equal")
ax[0].legend()
ax[1].plot(t, [-v for v in f["sp_d"]], "k--", lw=1, label="altitude setpoint")
ax[1].plot(t, [-v for v in f["d"]], lw=1.5, label="altitude")
ax[1].set(xlabel="time (s)", ylabel="altitude (m)", title="Altitude")
ax[1].legend()
fig.tight_layout()
out = path.with_suffix(".png")
fig.savefig(out, dpi=120)

# Per-leg metrics: time to get within 0.3 m of the corner, and overshoot past it.
legs, start = [], 0
for k in range(1, len(t) + 1):
    if k == len(t) or (f["sp_n"][k], f["sp_e"][k], f["sp_d"][k]) != (f["sp_n"][start], f["sp_e"][start], f["sp_d"][start]):
        legs.append((start, k))
        start = k
print(f"flight log: {t[-1]:.1f} s, {len(legs)} setpoint segments")
prev = None
for i, (a, b) in enumerate(legs):
    sp = (f["sp_n"][a], f["sp_e"][a], f["sp_d"][a])
    dists = [math.dist(sp, (f["n"][k], f["e"][k], f["d"][k])) for k in range(a, b)]
    reach = next((t[k] - t[a] for k in range(a, b) if dists[k - a] < 0.3), float("nan"))
    over = 0.0
    if prev is not None:
        u = [s1 - s0 for s0, s1 in zip(prev, sp)]
        n = math.sqrt(sum(c * c for c in u)) or 1.0
        u = [c / n for c in u]
        over = max(0.0, max(sum((p - q) * w for p, q, w in zip((f["n"][k], f["e"][k], f["d"][k]), sp, u))
                            for k in range(a, b)))
    print(f"  segment {i}: setpoint NED ({sp[0]:.1f}, {sp[1]:.1f}, {sp[2]:.1f})  "
          f"reached in {reach:.1f} s  overshoot {over:.2f} m")
    prev = sp
print(f"saved {out}")
