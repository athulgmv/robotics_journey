"""Lesson 5: a PX4-style cascaded PID controller for a quadrotor, written for RotorPy.

World frame ENU (z up), body frame FLU, R = R_world_body, as in Lessons 1 and 3.
The cascade, outermost to innermost (each loop's output is the next loop's setpoint):

    position (P)  ->  velocity (PID)  ->  acceleration  ->  thrust + attitude
    attitude (P)  ->  body rates (PID)  ->  moments  ->  [RotorPy mixes to motors]

The vehicle is created with control_abstraction='cmd_ctbm' (collective thrust + body moments),
so RotorPy's own mixer (Lesson 3) turns our output into motor speeds.
"""
from dataclasses import dataclass, field

import numpy as np

G = 9.81
E3 = np.array([0.0, 0.0, 1.0])


def vee(S):
    """Inverse of hat(): skew-symmetric matrix -> vector."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def quat_to_R(q_xyzw):
    """RotorPy quaternion [x, y, z, w] -> rotation matrix R_world_body."""
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class Gains:
    # Position loop: P only. Output is a velocity setpoint (m/s per m of error).
    kp_pos: np.ndarray = field(default_factory=lambda: np.array([0.95, 0.95, 1.0]))
    v_max_xy: float = 12.0          # like PX4 MPC_XY_VEL_MAX
    v_max_z: float = 3.0
    # Velocity loop: PID. Output is an acceleration setpoint (m/s^2 per m/s of error).
    kp_vel: np.ndarray = field(default_factory=lambda: np.array([1.8, 1.8, 4.0]))
    ki_vel: np.ndarray = field(default_factory=lambda: np.array([0.4, 0.4, 2.0]))
    kd_vel: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.2, 0.0]))
    i_lim_vel: float = 2.0          # anti-windup clamp on the integral term, m/s^2
    tilt_max: float = np.radians(45)  # like PX4 MPC_TILTMAX_AIR
    # Attitude loop: P only. Output is a body-rate setpoint (rad/s per rad of error).
    kp_att: np.ndarray = field(default_factory=lambda: np.array([6.5, 6.5, 2.8]))
    rate_max: np.ndarray = field(default_factory=lambda: np.radians([220.0, 220.0, 200.0]))
    # Rate loop: PID. Output is an angular acceleration, turned into a moment with J.
    kp_rate: np.ndarray = field(default_factory=lambda: np.array([25.0, 25.0, 10.0]))
    ki_rate: np.ndarray = field(default_factory=lambda: np.array([5.0, 5.0, 2.0]))
    kd_rate: np.ndarray = field(default_factory=lambda: np.array([0.3, 0.3, 0.0]))
    i_lim_rate: float = 10.0        # rad/s^2


class PID:
    """Vector PID with derivative on measurement and a clamped integrator (anti-windup)."""

    def __init__(self, kp, ki, kd, i_lim):
        self.kp, self.ki, self.kd = np.asarray(kp, float), np.asarray(ki, float), np.asarray(kd, float)
        self.i_lim = i_lim
        self.integral = np.zeros(3)
        self.prev_meas = None

    def reset(self):
        self.integral[:] = 0.0
        self.prev_meas = None

    def update(self, setpoint, measurement, dt):
        """Return kp*e + ki*integral(e) - kd*d(measurement)/dt, with e = setpoint - measurement.

        Derivative on the measurement (not the error) avoids a 'derivative kick' when the
        setpoint jumps. The integral term ki*integral is clamped to +-i_lim.
        """
        e = np.array(setpoint)-np.array(measurement)
        p_term = self.kp*e
        self.integral+=(dt*e)
        i_term = np.clip(self.ki * self.integral, -self.i_lim, self.i_lim)
        if(self.prev_meas is not None):
            d_term = -self.kd*(measurement-self.prev_meas)/dt
        else:
            d_term =np.zeros(3)
        self.prev_meas=np.array(measurement)
        return(p_term+i_term+d_term)        
        # TODO 1: error, integral (clamp ki*integral to +-i_lim), derivative of the MEASUREMENT.
        # Store the measurement for next time. On the first call use a zero derivative.
        raise NotImplementedError("TODO 1: PID.update")


def position_loop(g: Gains, x_sp, x, v_ff):
    """P controller: v_sp = kp_pos * (x_sp - x) + v_ff, then limit the speed.

    Clip the horizontal speed |v_xy| to v_max_xy by scaling (keep its direction),
    and clip v_z to +-v_max_z.
    """
    v_sp = g.kp_pos*(x_sp-x)+v_ff
    xy_speed = np.linalg.norm(v_sp[:2])
    v_xy = v_sp[:2]
    if(xy_speed>g.v_max_xy):

        v_xy = v_sp[:2]*g.v_max_xy/np.linalg.norm(v_sp[:2])
    v_z = np.clip(v_sp[2],-g.v_max_z,g.v_max_z)
    return np.array([v_xy[0], v_xy[1], v_z])
    # TODO 2: P term plus feedforward, then clip |v_xy| (keep direction) and v_z.
    raise NotImplementedError("TODO 2: position_loop")


def thrust_and_attitude(g: Gains, a_sp, yaw_sp, mass):
    """Turn an acceleration setpoint (world) into collective thrust and a desired attitude.

    1. The thrust vector must cancel gravity and produce a_sp:  F = m (a_sp + g e3).
    2. Limit the tilt: the angle between F and e3 may not exceed tilt_max. Keep F_z and
       shrink the horizontal part if needed.
    3. Desired body z axis b3 = F / |F|. Collective thrust = |F| (we will project later).
    4. Build R_des = [b1 b2 b3] with the desired yaw:  c1 = [cos yaw, sin yaw, 0],
       b2 = normalize(b3 x c1), b1 = b2 x b3.
    Returns (thrust_magnitude, R_des).
    """
    # TODO 3: F = m (a_sp + g e3); keep F_z >= 0.1 m g; limit the tilt; build R_des from b3 and yaw.
    F = mass*(a_sp+G*E3)
    F[2]=max(F[2],0.1*mass*G)
    F_xy = np.linalg.norm(F[:2])
    max_xy = F[2] * np.tan(g.tilt_max)          # horizontal force allowed for this F_z
    if F_xy > max_xy:
        F[:2] *= max_xy / F_xy 
    b3 = F/np.linalg.norm(F)
    c1 = np.array([np.cos(yaw_sp),np.sin(yaw_sp),0])
    b2 = np.cross(b3,c1)
    b2 = b2/np.linalg.norm(b2)
    b1 = np.cross(b2,b3)
    R_des = np.column_stack((b1,b2,b3))
    return(np.linalg.norm(F),R_des)
    raise NotImplementedError("TODO 3: thrust_and_attitude")


def attitude_loop(g: Gains, R_des, R):
    """P controller on SO(3): body-rate setpoint from the attitude error.

    Attitude error (Lesson 1 Log map, small-angle form):  e_R = 0.5 * vee(R_des^T R - R^T R_des).
    e_R is how far the body is rotated *past* the target, in body axes, so the rate
    setpoint is  w_sp = -kp_att * e_R, clipped to +-rate_max.
    """
    # TODO 4: e_R = 0.5 vee(R_des^T R - R^T R_des);  w_sp = clip(-kp_att * e_R, -rate_max, rate_max)
    e_R = 0.5 * vee(R_des.T @ R - R.T @R_des)
    w_sp = np.clip(-g.kp_att * e_R, -g.rate_max, g.rate_max)
    return(w_sp)
    raise NotImplementedError("TODO 4: attitude_loop")


class CascadedPID:
    """RotorPy-compatible controller: update(t, state, flat_output) -> control dict."""

    def __init__(self, quad_params, gains: Gains = None, mass_estimate=None):
        self.g = gains or Gains()
        self.mass = mass_estimate if mass_estimate is not None else quad_params['mass']
        self.J = np.diag([quad_params['Ixx'], quad_params['Iyy'], quad_params['Izz']])
        self.vel_pid = PID(self.g.kp_vel, self.g.ki_vel, self.g.kd_vel, self.g.i_lim_vel)
        self.rate_pid = PID(self.g.kp_rate, self.g.ki_rate, self.g.kd_rate, self.g.i_lim_rate)
        self.t_prev = None
        self.last = {}

    def update(self, t, state, flat_output):
        dt = 0.002 if self.t_prev is None or t <= self.t_prev else t - self.t_prev
        self.t_prev = t
        x, v, w = state['x'], state['v'], state['w']
        R = quat_to_R(state['q'])

        v_sp = position_loop(self.g, flat_output['x'], x, flat_output.get('x_dot', np.zeros(3)))
        a_sp = self.vel_pid.update(v_sp, v, dt) + flat_output.get('x_ddot', np.zeros(3))
        f_mag, R_des = thrust_and_attitude(self.g, a_sp, flat_output.get('yaw', 0.0), self.mass)
        thrust = f_mag * float(R[:, 2] @ R_des[:, 2])     # project onto the current body z
        w_sp = attitude_loop(self.g, R_des, R)
        alpha = self.rate_pid.update(w_sp, w, dt)
        moment = self.J @ alpha + np.cross(w, self.J @ w)  # Euler's equation, Lesson 3

        self.last = dict(v_sp=v_sp, a_sp=a_sp, w_sp=w_sp, R_des=R_des)
        q_des = _R_to_quat_xyzw(R_des)
        return {'cmd_thrust': max(thrust, 0.0), 'cmd_moment': moment, 'cmd_q': q_des,
                'cmd_w': w_sp, 'cmd_v': v_sp, 'cmd_acc': a_sp,
                'cmd_motor_speeds': np.zeros(4), 'cmd_motor_thrusts': np.zeros(4)}


def _R_to_quat_xyzw(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])
