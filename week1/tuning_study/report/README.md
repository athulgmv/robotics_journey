# Tuning a cascaded PID quadrotor controller on an aggressive figure-8

PX4-style cascade (position P, velocity PID, attitude P, rate PID) on RotorPy's 0.5 kg quadrotor. Reference: 2.0 m figure-8, 6.0 s period, scored after a 2.0 s warm-up. Cost = RMS position error + 0.05 x RMS body rate + tilt penalty above 40 deg; divergence = 10.

## Gains

| Gain (x, y) | Default (PX4-like) | Tuned |
| --- | --- | --- |
| kp_pos | 0.95 | 3.33 |
| kp_vel | 1.80 | 10.00 |
| ki_vel | 0.40 | 0.11 |
| kp_att | 6.50 | 14.00 |

## Nominal result

| | RMS error (m) | Max error (m) | RMS rate (rad/s) | Max tilt (deg) | Cost |
| --- | --- | --- | --- | --- | --- |
| Default | 0.397 | 0.621 | 0.618 | 26.1 | 0.428 |
| Tuned | 0.036 | 0.053 | 0.674 | 27.7 | 0.069 |

![baseline](d1_baseline.png)
![tuned](d3_tuned.png)

## Grid sweep (kp_pos x kp_vel)

Best grid point: kp_pos 3.0, kp_vel 8.0, cost 0.094.

![grid](d2_grid.png)

## Automatic tuning

Nelder-Mead in log-gain space, 45 flights, started from the grid's best point.

![autotune](d3_autotune.png)

## Robustness (controller always uses the nominal model)

| Scenario | Default RMS (m) | Default cost | Tuned RMS (m) | Tuned cost |
| --- | --- | --- | --- | --- |
| nominal | 0.397 | 0.428 | 0.036 | 0.069 |
| mass +20% (payload) | 0.564 | 0.592 | 0.105 | 0.140 |
| mass -15% | 0.309 | 0.342 | 0.079 | 0.113 |
| motors tau 30 ms | 0.397 | 0.428 | 0.038 | 0.072 |
| motors tau 60 ms | 0.396 | 0.427 | 0.069 | 0.602 |
| wind 3 m/s from W | 0.670 | 0.701 | 0.073 | 0.107 |
| payload + slow motors + wind | 0.828 | 0.856 | 0.126 | 0.161 |

## Findings

1. **Baseline.** The default PX4-like gains fly the 6 s figure-8 with an RMS error of 0.40 m and a maximum of 0.62 m. The drone cuts inside the reference, mostly on the left lobe. The error is not largest where the reference acceleration peaks (about 4.4 m/s^2 in y, at the top and bottom of each lobe). It peaks about 0.3 to 0.5 s after each pass through the centre, and on the lower half of each lobe it falls to between 0.16 and 0.26 m. Part of the 0.62 m peak is probably still the start from rest, because the same point one lap later shows about 0.53 m.

2. **Grid sweep.** kp_vel dominates. Along the kp_pos = 3 row, raising kp_vel from 1 to 8 cuts the cost from 0.654 to 0.094 (7 times). Down the kp_vel = 8 column, raising kp_pos from 0.5 to 3 only cuts it from 0.141 to 0.094 (1.5 times). With feedforward, what is left (rotor drag, the velocity D term cancelling about 20 % of the acceleration feedforward, attitude lag) acts like a disturbance on the velocity loop, and kp_vel rejects it. A simple model gives error proportional to 1 / (kp_vel * sqrt(kp_pos^2 + w^2)), where w = 2.1 rad/s is the y frequency of the figure-8. This fits most of the grid and explains why kp_pos matters little until it is well above 2 1/s. The kp_pos = 4 row breaks the pattern: from kp_vel = 4.5 upwards the cost jumps to between 0.33 and 0.41, although RMS error stays near 0.10 to 0.12 m. The extra cost is the tilt penalty. The reference itself needs only about 25 deg of tilt, so the likely cause is the catch-up from rest hitting the 45 deg tilt limit and spilling past the 2 s warm-up. If so, the cost is partly ranking controllers by how it is measured. The best cell (kp_pos 3, kp_vel 8) has the highest kp_vel tested, so the grid was too small.

3. **Automatic tuning.** Nelder-Mead in log-gain space used its full budget of 45 flights and took the cost from 0.094 (best grid point) to 0.069. RMS error is 0.036 m, 91 % lower than the default 0.397 m. Two gains ended on their upper bounds, kp_vel at 10 and kp_att at 14, so the optimiser would probably have gone further. kp_pos (3.33, bound 8) and ki_vel (0.11, bounds 0 to 3) did not. ki_vel fell from 0.40 to 0.11 because, with full feedforward, the error on a figure-8 mostly oscillates around zero. There is no constant disturbance to remove, so the integrator mainly adds lag. The effect is small: near the optimum, ki_vel between 0.10 and 0.16 changes the cost by less than 0.001.

4. **Effort.** The tuned RMS body rate is 0.67 rad/s against 0.62 rad/s for the default, a small increase for 11 times less error. The figure-8 itself needs about 0.64 rad/s, because tilting is how the drone accelerates. The simulator also has no sensor noise for high gains to amplify. So the effort term hardly limited the gains here. On hardware, IMU noise multiplied by these gains would.

5. **Robustness.** The tuned gains have the lower RMS error in all 7 scenarios and the lower cost in 6 of 7. The exception is 60 ms motors, where the cost jumps from 0.069 to 0.602 (default 0.427). RMS error there is still only 0.069 m, but the body rate rises to 4.2 rad/s and the tilt reaches 46.5 deg. The attitude loop is close to the Lesson 5 limit ka * tau_m < 1: here 14 * 0.06 = 0.84, against 0.39 for the default. The nominal tuning exploited the simulator's fast 5 ms motors. The error term barely notices; of the 0.53 rise in cost, 0.32 comes from the tilt penalty and 0.18 from the effort term.

6. **Robust tuning.** Min-max tuning over nominal, 60 ms motors, and payload + slow motors + wind lowered kp_att from 14.0 to 11.9, so ka * tau_m at 60 ms went from 0.84 to 0.72. The worst-case cost fell from 0.602 to 0.163, and the nominal cost rose by only 0.001 (0.069 to 0.071). The cost with 60 ms motors is now 0.153, and the combined case is the worst one. Limits: the result is robust only to the scenarios included, and it sits near a cliff, since a nearby trial with kp_att 12.7 already had a worst-case cost of 0.258. A trial with kp_att 11.1 gave almost the same worst case (0.164) with 0.097 at 60 ms, so it is the safer choice. kp_vel is still on its bound, and a longer hover in steady wind would be needed for the optimiser to value ki_vel.

### Future work

- Add IMU noise to the simulation, so that high gains have a realistic price.
- Widen the grid and the gain bounds.
- Repeat the kp_pos = 4 row with a 4 s warm-up, to test the start-up explanation in point 2.
- Score a step trajectory as well, and compare the rankings.
- Encode a stability margin as a constraint, for example ka * tau_max < 0.5, and add slower motors to the scenario set.
- Validate the gains on PX4 SITL.

## Reproduce

```
pip install rotorpy "numpy<2" "pandas<3"
python3 tuning_study.py d1 && python3 tuning_study.py d2 && python3 tuning_study.py d3
python3 tuning_study.py d4 && python3 tuning_study.py report
```
