# Robotics journey

Perception and control for aerial robots, built week by week in simulation
(ROS 2 Jazzy, PX4 SITL + Gazebo Harmonic, RotorPy).

## Week 1: quadrotor control from first principles
- **px4_square**: ROS 2 C++ node that flies a 4 m square in PX4 SITL over uXRCE-DDS
  (offboard protocol, ENU to NED conversion, yaw control).
- **cascade_pid**: PX4-style cascaded controller (position P, velocity PID,
  SO(3) attitude P, rate PID) in RotorPy, with experiments on loop separation,
  integrators and motor lag (ka·tau_m < 1).
- **tuning_study**: cost design, grid sweep, Nelder-Mead auto-tuning and
  min-max robust tuning on an aggressive figure-8.
  Report: [week1/tuning_study/report/README.md](week1/tuning_study/report/README.md)

## Run
    python3 -m venv ~/venvs/robo --system-site-packages && source ~/venvs/robo/bin/activate
    pip install -r requirements.txt
    cd week1/cascade_pid && python3 -m pytest -q
