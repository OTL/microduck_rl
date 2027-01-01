"""QDD biped with arms, walking again with what the assembled robot turned out to be
(2026-12-27): Mjlab-Velocity-Flat-QddBipedArmsReal and -Rough-.

Why (robo repo, first steps on the floor on 2026-12-27, and scripts/eval_qdd_tracking.py):
  - every rough policy (arms7 .. rough_p) follows forward commands only; sideways, backward
    and turning commands leave it standing. arms14_flat follows 0.4-0.66 of a sideways one.
    Trained from scratch on terrain, standing already pays half of the Gaussian tracking
    terms at the slow commands, so "forward only" is a resting place.
  - the robot is softer, later and less damped than the training model: about 12 ms of
    delay, leg flex and gear play, kd capped at 0.6 / 0.2 / 0.1 (hips + knees / ankles /
    arms) because the motors hum above that, half the rotor inertia, joint zeros off by 1-2
    deg, velocities averaged and targets ramped over 5 control ticks.

What changes against qdd_biped_arms.py:
  - the robot: _real_robot, _real_signals (constants below, robot.toml of 2026-12-27);
  - commands: single-axis shares (forward / backward / sideways / turning in place);
  - rewards: qdd_command_follow, the share of the command that is followed (0 when it stands
    still), and room for a sideways step (stance width, hip roll);
  - flat first, rough resumed from it: both tasks have the same experiment name, actor and
    critic (the flat critic sees the height scan too), so
        train ...Flat-QddBipedArmsReal  (FLAT_ITERATIONS from scratch)
        train ...Rough-QddBipedArmsReal --agent.resume True  (same logs directory)
    keeps the walking directions and only adds the ground. The staged costs below are on one
    iteration axis for both.
...RealImu: the same two tasks (own experiment name), but the actor's gravity comes from the
controller's filter and the legs are softer. In the robo repo's sim bridge arms14_flat falls
forward 2-4 s into a 0.2-0.3 m/s walk; with rigid legs, or a filter that trusts the
accelerometer less (mahony_kp 0.05), it does not: the estimate drifts 2-6 deg backward.

The actor's 53 inputs and 14 outputs are unchanged: the controller runs it like arms14_flat.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import replace
from functools import partial

import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.robot import qdd_v2
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import qdd_biped_arms as A
from mjlab_microduck.tasks.qdd_biped_velocity_env_cfg import NUM_STEPS_PER_ENV
from mjlab_microduck.tasks.qdd_box_terrains import qdd_box_terrains_cfg

FLAT_REAL_TASK_ID = "Mjlab-Velocity-Flat-QddBipedArmsReal"
ROUGH_REAL_TASK_ID = "Mjlab-Velocity-Rough-QddBipedArmsReal"
EXPERIMENT_NAME = "qdd_biped_walk_real"  # both tasks: rough resumes flat
ROUGH_RUN_NAME = "rough_box"  # ("rough": the runs of 2026-12-27 with broken contacts, do not resume)
FLAT_REAL_IMU_TASK_ID = "Mjlab-Velocity-Flat-QddBipedArmsRealImu"
ROUGH_REAL_IMU_TASK_ID = "Mjlab-Velocity-Rough-QddBipedArmsRealImu"
IMU_EXPERIMENT_NAME = "qdd_biped_walk_real_imu"
FLAT_ITERATIONS = 2_500
ROUGH_ITERATIONS = 3_000  # on top of the flat run

# --- The robot (robo controller/config/robot.toml, docs/lessons.md L164 / L170 / L171) ---
LEG_KD = 0.6  # Nm s/rad, hips and knees (kp unchanged: 30 / 40)
ANKLE_KD = 0.2  # (kp 20)
ARM_KP, ARM_KD = (rc.ARM_KP, rc.ARM_KD) if qdd_v2.V2 else (10.0, 0.1)
ARMATURE_6010 = 0.0022  # kg m^2 at the output, measured (the model has 0.00384)
ARMATURE_3510 = 0.00036  # (0.00064)
HIP_ROLL_OUT = 0.2793  # rad (16 deg): the hip cover meets the yaw stop pad from ~18 deg
SHOULDER_FORWARD = qdd_v2.SHOULDER_RANGE[0] if qdd_v2.V2 else -1.4  # rad: the shoulder spiral cable presses on the cover beyond -1.5
# Nothing stops the arms at their lower limits on the robot (shoulder: a cable, elbow 0:
# straight): under load they go on, and the controller faults 0.2 rad beyond. Tasks that lean
# on the hands simulate them free to here.
ARM_FREE_RANGE = {"shoulder_pitch": -3.0, "elbow": -1.5}  # rad
BUS_LIMIT_A = 42.0  # [safety] bus_limit_a, the controller's torque limiter

# Command delay in 5 ms physics steps: Pi -> CAN 6 ms + driver loop 2.3 ms, per env. The
# state side (one step on the encoders, the 20 ms velocity average) and the target ramp are
# in mdp.QddRealJointPositionAction.
# 2026-12-31: 0-3 steps (1-3 before): with the motor-side speed reading (c9b903f) the ankles here were 5 ms behind
# the controller (robo sim_bridge/tools/response_check.py). WALK_KD_RANGE: the driver's own 2.3 ms takes kp x delay from kd.
COMMAND_DELAY_STEPS = (0, 3)
# Leg flex seen from the motors, Nm/rad (what reproduced the hum and the stops of the
# 2026-12-27 floor tests in the robo repo's sim bridge: 80-150, ankles 45-60).
FLEX_STIFFNESS_RANGE = (80.0, 400.0)
FLEX_ANKLE_FACTOR = (0.4, 0.6)
BACKLASH_HALF_RAD = (0.0015, 0.003)  # half of 0.17-0.34 deg play
# RealImu: the controller's gravity filter (robot.toml mahony_kp = 1.0) and softer legs
GRAVITY_FILTER_KP = (0.5, 1.5)  # 1/s
IMU_FLEX_STIFFNESS_RANGE = (60.0, 250.0)
KD_RANGE = (0.7, 1.2)
WALK_KD_RANGE = (0.55, 1.1)
ENCODER_BIAS = (-0.03, 0.03)  # rad: the ankle zeros were off by 1.0 / 1.35 deg
TORSO_MASS_RANGE = (0.9, 1.2)  # wiring, covers: the built torso is ~0.1 kg over the model
# The legs remade on 2026-12-28 (robo PR #389, robot/generated/biped_arms.xml): left leg
# (mass, CoM, fullinertia xx yy zz xy xz yz); the right one mirrors y. +0.13 kg per leg. The walking
# policies up to walk1227 were trained on the legs before (0.59 / 0.432 / 0.139 kg).
LEG_INERTIALS = {
    "thigh": (0.67, (0.0, 0.0133194, -0.102642), (0.00141246, 0.00141867, 0.000346487, 0.0, 0.0, 0.000244145)),
    "shank": (0.47, (0.0, 0.0224043, -0.100957), (0.00108811, 0.000871089, 0.000317295, 0.0, 0.0, 0.000305818)),
    "foot": (0.154, (0.0, 0.0, -0.04), (6.80167e-05, 0.000293883, 0.000351633, 0.0, 0.0, 0.0)),
}
KNEE_MOTOR_Y = (0.038, 0.023)  # m: centre of the knee motor's shapes on the thigh, in the MJCF -> now
HIP_PITCH_BACK = math.radians(35.0)  # rad (was 40 deg): the new thigh cover and cables (docs/leg-remake.md)
if qdd_v2.V2:  # nothing is measured yet: v1.1's flex and delays scaled up, wide ranges
    BUS_LIMIT_A = qdd_v2.BUS_LIMIT_A
    FLEX_STIFFNESS_RANGE = (200.0, 1000.0)
    # from one step less than v1.1: the light joints (hip yaw, elbow) of the controller were 3 - 6 ms ahead of the training
    COMMAND_DELAY_STEPS = (0, 3)
    # the driver's own delay (2.25 ms) takes kp x delay from the damping: a quarter at the hips, half at the arms
    KD_RANGE = WALK_KD_RANGE = (0.4, 1.1)
    IMU_FLEX_STIFFNESS_RANGE = FLEX_STIFFNESS_RANGE  # the Imu tasks are the ones that match the controller
# v2.0: joints whose rotor is a body of its own (not the feet: links too light for it at 5 ms). Hip roll AND hip yaw: on
# the controller run 9 shook at 8 rad/s with both rotors heavy, at 1.2 with a light one at the yaw (2027-01-01).
ROTORS = r".*_(hip_roll|hip_yaw|hip_pitch|knee)"
ROTOR_LIGHT_LINKS = {"hip_yaw": (0.004, 300.0)}  # kg m2 of the rotor stay on the link, flex up to this [Nm/rad]
# Within these ranges no joint hums by itself (tests/test_qdd_rotor.py): a light rotor on a stiffer leg (from 500 Nm/rad)
# with a longer delay does, here as in robo sim_bridge/tools/gain_margin.py, and the run would be lost to it.
ROTOR_KD_RANGE = (0.85, 1.05)
ROTOR_FLEX = (185.0, 400.0)  # Nm/rad; robo walk_directions.py: 210 and 400
ROTOR_FLEX_DAMPING = (0.05, 0.1)  # Nm s/rad
ROTOR_DELAY_S = (0.0018, 0.0024)  # inside the driver: v1.1 2.3 ms measured, RobStride 1.3 - 2 by others
# CAN delay, 5 ms steps, at most. The driver's delay is in the rotor model, which adds another 3 ms at 200 Hz steps, most
# at the hip roll (softest): scripts/joint_response.py had it 6 - 11 ms behind the controller with the other joints' 0 - 3.
ROTOR_COMMAND_DELAY_STEPS = {"hip_roll": 0, "hip_yaw": 1, "hip_pitch": 1, "knee": 1}
TORSO_COM_RANGE = {0: (-0.025, 0.025), 1: (-0.015, 0.015), 2: (-0.02, 0.03)}  # m

# --- Commands ---
AXIS_SHARES = dict(rel_axis_forward=0.2, rel_axis_backward=0.1, rel_axis_lateral=0.15, rel_axis_turn=0.15)

# --- Rewards ---
FOLLOW_LIN_WEIGHT = 1.5
FOLLOW_ANG_WEIGHT = 1.0
# A 0.2 m/s sideways step moves the feet 6 cm in and out of the 13 cm hip width.
FEET_SPACING = (0.075, 0.24)  # m (the soles are 7 cm wide)
HIP_ROLL_STD_WALKING = 0.25  # rad (0.15)
HIP_YAW_ROLL_WEIGHT = -0.5  # (-1.0)
# Foot lift: the softer ankles and the torque costs both lower the swing apex (rough_a 1.9 cm).
SWING_CLEARANCE_WEIGHT = {"flat": -20.0, "rough": -30.0}
SWING_HEIGHT_WEIGHT = {"flat": 3.0, "rough": 4.0}
# Costs on one iteration axis (flat 0-2500, rough from 2500): small against the ~7 per step
# for walking as asked (lessons L35: a larger cost makes standing still win).
ANKLE_STAGES_IT = ((0, 0.0), (700, 0.01), (1200, 0.03), (1800, 0.06), (4000, 0.1), (5000, 0.15))
BUS_STAGES_IT = ((0, 0.0), (700, 0.0003), (1200, 0.0006), (1800, 0.001))
PLAY_SPEED = 1.0
if qdd_v2.V2:
    FEET_SPACING = (0.10, 0.34)
    SWING_CLEARANCE_WEIGHT = {"flat": -14.0, "rough": -21.0}
    # the ankle motors run at a third of their rating: the same cost for 2.58 x the torque, halved
    ANKLE_STAGES_IT = tuple((it, w / 13.0) for it, w in ANKLE_STAGES_IT)
    BUS_STAGES_IT = tuple((it, 2.0 * w) for it, w in BUS_STAGES_IT)
    PLAY_SPEED = 1.29
    AXIS_SHARES |= dict(axis_forward=(0.13, 0.65), axis_backward=(0.13, 0.4), axis_lateral=(0.1, 0.26))
# --- Running (v2.0 only, resumed from its flat walking): the same policy inputs, a faster gait clock whose
# swing is longer than its stance, so both feet are up twice a stride (2 x 56 ms) ---
RUN_REAL_IMU_TASK_ID = "Mjlab-Velocity-Run-QddBipedArmsRealImu"
RUN_ITERATIONS = 1_000
RUN_PERIOD_S = 0.56  # 28 policy steps
RUN_SWING_FRACTION = 0.6
# (iteration, forward speeds m/s). Run 1 (from the walking policy, 0.3-0.8, 0.4-1.1 at 300, 0.5-1.4 at 700)
# learned a fast walk: 1.36 m/s, both feet up 0-4 % of the time. Run 2 resumes it with RUN_FLIGHT_WEIGHT.
RUN_STAGES_IT = ((0, (0.6, 1.4)),)
RUN_FLIGHT_WEIGHT = 10.0  # x 20 % of the stride
RUN_SWING_HEIGHT, RUN_MIN_CLEARANCE = 0.09, 0.05  # m
RUN_PLAY_SCHEDULE = (
    (0.0, 0.0, 0.0, 0.0),
    (1.0, 0.6, 0.0, 0.0),
    (4.0, 1.0, 0.0, 0.0),
    (9.0, 1.3, 0.0, 0.0),
    (14.0, 1.0, 0.0, 0.3),
    (17.0, 0.0, 0.0, 0.0),
)
# --- Quiet walking (2026-12-31, both robots): resumed from a walking policy, same policy inputs. The simulation has
# no sound; robo sim_bridge/tools/noise_check.py measures the energy of the footfalls, the scraping and the motors.
# Measured before: the soles come down at 0.45 m/s on both robots, what the sin(pi p) swing reference asks for. ---
QUIET_SUFFIX = "Quiet"  # ...RealQuiet, ...RealImuQuiet
QUIET_ITERATIONS = 1_000  # at most
QUIET_SWING_PEAK = 0.33  # share of the swing at the apex: more time to come down (run 1: 0.4)
# m/s, m/s^2: allowed at 5 mm 0.18 m/s, at the floor 0.05. Run 1 had 0.08, 5.0 (0.24 at 5 mm, one policy step
# before the floor) and its soles landed at 0.25: without the exploration noise it hardly paid any more.
QUIET_V_FLOOR, QUIET_BRAKE = 0.05, 3.0
QUIET_RAMP_IT = 200
QUIET_SWING_STD_SCALE = 0.7  # of GAIT_HEIGHT_STD: feet that stay on the floor got 80 % of the swing reward
# Two runs, each made to resume the one before; the weights move over the first QUIET_RAMP_IT iterations.
# Run 1 (from the walking policy) ended at QUIET_START: the impacts fell to 30 % (v1.1) and 35 % (v2.0) and stopped
# improving after 500 iterations, and the robots went sideways and back at 70 - 80 % of the command.
# Run 2 (from run 1) asks for more of both. Not more quiet alone: with -60 and the follow rewards of the walking
# task a v2.0 that stands still earned nearly as much as one that walks (10.0 / 10.3 per step, moving commands).
QUIET_START = {
    "quiet_descent": -30.0 if qdd_v2.V2 else -40.0,
    "touchdown_velocity": -10.0,
    "foot_slip": -3.0,
    "action_rate_l2": -0.4,
    "joint_speed": -0.003,
    "follow_lin": FOLLOW_LIN_WEIGHT,
    "follow_ang": FOLLOW_ANG_WEIGHT,
}
QUIET_WEIGHTS = QUIET_START | {
    "quiet_descent": 1.5 * QUIET_START["quiet_descent"],
    "action_rate_l2": -0.3,  # the largest cost of run 1 (-1.2), most of it the exploration noise
    "follow_lin": 2.0 * FOLLOW_LIN_WEIGHT,
    "follow_ang": 2.0 * FOLLOW_ANG_WEIGHT,
}
QUIET_ENTROPY = 0.005  # half of the walking task: less noise in the landings
FLAT_SCAN_NOISE_M = 0.05  # see mdp.height_scan_blurred
MIN_FOLLOW_TO_CLIMB = 0.6

# Video: every direction, not only forward (t_start_s, vx, vy, wz).
PLAY_SCHEDULE = (
    (0.0, 0.0, 0.0, 0.0),
    (1.0, 0.3, 0.0, 0.0),
    (4.0, -0.2, 0.0, 0.0),
    (7.0, 0.0, 0.2, 0.0),
    (10.0, 0.0, -0.2, 0.0),
    (13.0, 0.0, 0.0, 0.8),
    (16.0, 0.0, 0.0, -0.8),
    (19.0, 0.0, 0.0, 0.0),
)
PLAY_SCHEDULE = tuple((t, PLAY_SPEED * vx, PLAY_SPEED * vy, wz / PLAY_SPEED) for t, vx, vy, wz in PLAY_SCHEDULE)
PLAY_PERIOD_S = 20.0


def _real_spec(inner, arm_joint_kd: float = ARM_KD, free_arms: bool = False):
    """Robot spec with the remade legs, the measured rotor inertia, the arm kd and the joint ranges in use.
    ``arm_joint_kd``: 0 for the tasks whose arm kd is in the explicit PD. ``free_arms``:
    no simulated stop at the arms' lower limits (ARM_FREE_RANGE)."""
    spec = inner()
    if qdd_v2.V2:  # the XML is the design itself; only the arms' kd and the rotors move here
        for n in rc.QDD_ARMS_JOINT_NAMES:
            spec.joint(n).armature = qdd_v2.armature(n)
        for n in rc.QDD_ARM_JOINT_NAMES:
            j = spec.joint(n)
            d = list(j.damping)
            d[0] = rc.ARM_JOINT_DAMPING + arm_joint_kd
            j.damping = d
        return spec
    for side, y in (("l", 1.0), ("r", -1.0)):
        for link, (mass, com, inertia) in LEG_INERTIALS.items():
            b = spec.body(f"{side}_{link}")
            b.mass, b.ipos = mass, [com[0], y * com[1], com[2]]
            b.fullinertia = [*inertia[:3], y * inertia[3], inertia[4], y * inertia[5]]
        for g in spec.body(f"{side}_thigh").geoms:
            if abs(g.pos[1] - y * KNEE_MOTOR_Y[0]) < 1e-6:
                g.pos = [g.pos[0], y * KNEE_MOTOR_Y[1], g.pos[2]]
            elif not np.isnan(g.fromto[0]) and abs((g.fromto[1] + g.fromto[4]) / 2 - y * KNEE_MOTOR_Y[0]) < 1e-6:
                shift = y * (KNEE_MOTOR_Y[1] - KNEE_MOTOR_Y[0])
                g.fromto = [v + shift if k in (1, 4) else v for k, v in enumerate(g.fromto)]
        r = spec.joint(f"{side}_hip_pitch")
        r.range = [r.range[0], HIP_PITCH_BACK]
    for j in spec.joints:
        if j.name in rc.QDD_ARM_JOINT_NAMES:
            d = list(j.damping)
            d[0] = rc.ARM_JOINT_DAMPING + arm_joint_kd
            j.damping = d
        if j.name in rc.QDD_ARMS_JOINT_NAMES:
            small = j.name.endswith(("ankle_pitch", "shoulder_pitch", "elbow"))
            j.armature = ARMATURE_3510 if small else ARMATURE_6010
    r = spec.joint("l_hip_roll")
    r.range = [r.range[0], HIP_ROLL_OUT]
    r = spec.joint("r_hip_roll")
    r.range = [-HIP_ROLL_OUT, r.range[1]]
    for n in rc.QDD_ARM_JOINT_NAMES:
        r = spec.joint(n)
        if free_arms:
            r.range = [ARM_FREE_RANGE[n[2:]], r.range[1]]
        elif n.endswith("shoulder_pitch"):
            r.range = [SHOULDER_FORWARD, r.range[1]]
    return spec


def _walk_kp(name: str, kp: float) -> float:
    """kp of a joint (or of an actuator's pattern) in the walking tasks."""
    soft = qdd_v2.WALK_KP if qdd_v2.V2 else {}
    return next((v for j, v in soft.items() if name.endswith(j)), kp)


def _rotor_delay(joints: str, default: int) -> int:
    return ROTOR_COMMAND_DELAY_STEPS.get(joints.split("_", 1)[1], default) if qdd_v2.V2 else default


def _leg_gains(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """The robot's kd and delays on the legs, before add_arms_to_env_cfg copies them."""
    robot = cfg.scene.entities["robot"]
    mid = sum(COMMAND_DELAY_STEPS) // 2
    lo, hi = (mid, mid) if play else COMMAND_DELAY_STEPS
    acts = tuple(
        replace(
            a,
            stiffness=_walk_kp(a.target_names_expr[0], a.stiffness),
            damping=a.damping if qdd_v2.V2 else ANKLE_KD if a.motor == rc.ANKLE_MOTOR else LEG_KD,
            delay_min_lag=min(lo, _rotor_delay(a.target_names_expr[0], lo)),
            delay_max_lag=min(hi, _rotor_delay(a.target_names_expr[0], hi)),
        )
        for a in A._envelope_like(robot.articulation.actuators)
    )
    robot.articulation = replace(robot.articulation, actuators=acts)


def _real_robot(cfg: ManagerBasedRlEnvCfg, play: bool, imu: bool) -> None:
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(_real_spec, robot.spec_fn)
    acts = robot.articulation.actuators
    robot.articulation = replace(robot.articulation, actuators=acts[:-1] + (replace(acts[-1], stiffness=ARM_KP, delay_max_lag=max(a.delay_max_lag for a in acts)),))

    # kp in series with the flex replaces the plain gain scaling; kd is joint damping here
    cfg.events.pop("randomize_pd_gains", None)
    flex = dict(
        kp_range=(0.9, 1.1),
        stiffness_range=IMU_FLEX_STIFFNESS_RANGE if imu else FLEX_STIFFNESS_RANGE,
        soft_joints=r".*_ankle_pitch",
        soft_factor_range=FLEX_ANKLE_FACTOR,
        backlash_rad_range=BACKLASH_HALF_RAD,
    )
    if play:
        flex.update(
            kp_range=(1.0, 1.0), stiffness_range=(400.0, 400.0) if qdd_v2.V2 else (150.0, 150.0), soft_factor_range=(0.5, 0.5),
            backlash_rad_range=(0.002, 0.002), joint_spread=0.0,
        )
    cfg.events["randomize_flex_gains"] = EventTermCfg(
        func=microduck_mdp.randomize_qdd_flex_gains, mode="reset", params=flex
    )
    cfg.events["bus_current_limiter"] = EventTermCfg(
        func=microduck_mdp.qdd_install_bus_limiter, mode="startup", params={"limit_a": BUS_LIMIT_A}
    )
    if play:
        _rotors(cfg, play)
        return
    cfg.events["randomize_kd"] = EventTermCfg(
        func=dr.joint_damping,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
            "operation": "scale",
            "ranges": WALK_KD_RANGE,
        },
    )
    if qdd_v2.V2:
        _draw_armature(cfg)
    _rotors(cfg, play)
    cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS
    cfg.events["base_com"].params["ranges"] = TORSO_COM_RANGE
    import math

    cfg.events["randomize_mass_inertia"].params["alpha_range"] = tuple(math.log(x) / 2.0 for x in TORSO_MASS_RANGE)


def _draw_armature(cfg: ManagerBasedRlEnvCfg) -> None:
    """v2.0: the rotor inertias between the data sheet's and what others measured."""
    cfg.events["randomize_armature"].params.update(
        operation="abs",
        distribution="log_uniform",
        ranges={
            rf".*_{j}": (lo if re.fullmatch(ROTORS, f"l_{j}") else lo / 1.15, 1.15 * hi)
            for j, (lo, hi) in qdd_v2.ARMATURE.items()
        },
    )


def _rotors(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """v2.0: the big rotors swing against the flex of the leg, and the walking policy sees it (RotorOnFlex)."""
    if not (qdd_v2.V2 and ROTORS):
        return
    cfg.events["randomize_rotor"] = EventTermCfg(
        func=microduck_mdp.randomize_qdd_rotor,
        mode="reset",
        params=dict(
            joints=ROTORS,
            kd={j: v[3] for j, v in qdd_v2.JOINTS.items()},
            kd_range=(1.0, 1.0) if play else ROTOR_KD_RANGE,
            stiffness_range=(300.0, 300.0) if play else ROTOR_FLEX,
            flex_damping_range=(0.065, 0.065) if play else ROTOR_FLEX_DAMPING,
            delay_s_range=(0.00225, 0.00225) if play else ROTOR_DELAY_S,
            joint_damping=rc.ARM_JOINT_DAMPING,
            light_links=ROTOR_LIGHT_LINKS,
        ),
    )


def _real_signals(cfg: ManagerBasedRlEnvCfg, play: bool, imu: bool) -> None:
    """Target ramp, encoder-side joint angles, averaged velocities; imu: estimated gravity."""
    cfg.actions["joint_pos"] = microduck_mdp.QddRealJointPositionActionCfg(**vars(cfg.actions["joint_pos"]))
    actor = cfg.observations["actor"].terms
    for name, func in (
        ("joint_pos", microduck_mdp.qdd_measured_joint_pos),
        ("joint_vel", microduck_mdp.qdd_measured_joint_vel),
    ):
        actor[name].func = func
        actor[name].params = {}
    if imu:
        cfg.actions["joint_pos"].gravity_filter_kp = (1.0, 1.0) if play else GRAVITY_FILTER_KP
        g = actor["projected_gravity"]
        g.func = microduck_mdp.qdd_estimated_gravity
        g.params = {"max_angle_deg": g.params["max_angle_deg"]}


def _commands(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    twist = cfg.commands["twist"]
    if play:
        twist.schedule = PLAY_SCHEDULE
        twist.schedule_period_s = PLAY_PERIOD_S
        return
    new = microduck_mdp.DirectionalVelocityCommandCfg(**vars(twist), **AXIS_SHARES)
    new.rel_turn_in_place_envs = 0.0  # rel_axis_* instead
    new.rel_forward_envs = 0.0
    cfg.commands["twist"] = new


def _rewards(cfg: ManagerBasedRlEnvCfg, kind: str) -> None:
    for axis, w in (("lin", FOLLOW_LIN_WEIGHT), ("ang", FOLLOW_ANG_WEIGHT)):
        cfg.rewards[f"follow_{axis}"] = RewardTermCfg(
            func=microduck_mdp.qdd_command_follow, weight=w, params={"axis": axis}
        )
    r = cfg.rewards
    r["feet_spacing"].params.update(min_spacing=FEET_SPACING[0], max_spacing=FEET_SPACING[1])
    r["hip_yaw_roll"].weight = HIP_YAW_ROLL_WEIGHT
    for key in ("std_walking", "std_running"):
        r["pose"].params[key] = {**r["pose"].params[key], r".*hip_roll.*": HIP_ROLL_STD_WALKING}
    r["swing_clearance"].weight = SWING_CLEARANCE_WEIGHT[kind]
    r["gait_swing_height"].weight = SWING_HEIGHT_WEIGHT[kind]


def _run(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """Flat walking -> running (see RUN_* above)."""
    gait, twist = cfg.commands["gait"], cfg.commands["twist"]
    gait.period_s, gait.swing_fraction = RUN_PERIOD_S, RUN_SWING_FRACTION
    top = RUN_STAGES_IT[-1][1]
    if play:
        twist.schedule = RUN_PLAY_SCHEDULE
        twist.ranges.lin_vel_x = top
    else:
        twist.rel_axis_forward, twist.rel_axis_backward, twist.rel_axis_lateral, twist.rel_axis_turn = 0.7, 0, 0, 0
        twist.axis_forward = twist.ranges.lin_vel_x = RUN_STAGES_IT[0][1]
        cfg.curriculum["standing_envs"].params["standing_stages"] = [{"step": 0, "rel_standing_envs": 0.1}]
        cfg.curriculum["run_speed"] = CurriculumTermCfg(
            func=microduck_mdp.qdd_run_speed_stages, params={"stages": RUN_STAGES_IT, "every": NUM_STEPS_PER_ENV}
        )
    twist.ranges.lin_vel_y = (-0.1, 0.1)
    twist.ranges.ang_vel_z = (-0.4, 0.4)
    r = cfg.rewards
    r["track_linear_velocity"].params["std"] = 0.45
    r["track_linear_velocity_fine"].params["std"] = 0.2
    r["follow_lin"].weight = 2.0 * FOLLOW_LIN_WEIGHT
    r["gait_contact"].weight = 3.0
    r["flight"] = RewardTermCfg(  # the flight is what makes it a run
        func=microduck_mdp.qdd_flight_unloaded,
        weight=RUN_FLIGHT_WEIGHT,
        params={"sensor_name": r["gait_contact"].params["sensor_name"], "command_name": "gait"},
    )
    r["gait_swing_height"].params["swing_height"] = RUN_SWING_HEIGHT
    r["swing_clearance"].params["min_height"] = RUN_MIN_CLEARANCE
    r["foot_swing_height"].params["target_height"] = RUN_SWING_HEIGHT
    # a run lands harder, swings the legs wider and faster than a walk
    for key, k in (("touchdown_velocity", 0.3), ("soft_landing", 0.3), ("angular_momentum", 0.3), ("body_ang_vel", 0.5)):
        r[key].weight *= k
    for key in ("std_walking", "std_running"):
        std = r["pose"].params[key]
        r["pose"].params[key] = {**std, r".*hip_pitch.*": 0.7, r".*knee.*": 0.7, r".*ankle.*": 0.5}
    r["arm_swing"].params["v_full"] = 1.0


def _quiet(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """A walking task -> its quiet version (see QUIET_* above)."""
    r = cfg.rewards
    swing = r["gait_swing_height"].params
    sensor = {k: swing[k] for k in ("height_sensor_name", "height_offset") if k in swing}
    for key in ("gait_swing_height", "swing_clearance"):
        r[key].params["soft_peak"] = QUIET_SWING_PEAK
    swing["std"] *= QUIET_SWING_STD_SCALE
    r["quiet_descent"] = RewardTermCfg(
        func=microduck_mdp.qdd_quiet_descent,
        weight=0.0,
        params={"v_floor": QUIET_V_FLOOR, "brake": QUIET_BRAKE, "asset_cfg": deepcopy(swing["asset_cfg"]), **sensor},
    )
    r["joint_speed"] = RewardTermCfg(  # gears and bearings
        func=mdp.joint_vel_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=tuple(rc.QDD_JOINT_NAMES))},
    )
    if play:
        return
    cfg.curriculum.pop("action_rate_weight")
    cfg.curriculum["quiet_weights"] = CurriculumTermCfg(
        func=microduck_mdp.qdd_ramp_weights,
        params={
            "weights": {n: (QUIET_START[n], w) for n, w in QUIET_WEIGHTS.items()},
            "steps": QUIET_RAMP_IT * NUM_STEPS_PER_ENV,
        },
    )


def make_qdd_biped_quiet_env_cfg(kind: str, play: bool = False, imu: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = _make(kind, play, imu)
    _quiet(cfg, play)
    return cfg


def _box_soles(cfg: ManagerBasedRlEnvCfg) -> None:
    """v2.0 on box ground: soles made of boxes, a mesh sole sinks into the steps (rc.BOX_SOLES)."""
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(_box_sole_spec, robot.spec_fn)
    for name in ("foot_friction", "foot_solref"):
        if name in cfg.events:
            cfg.events[name].params["asset_cfg"].geom_names = rc.BOX_FOOT_GEOMS
    # one reading per foot, whichever of its boxes touches
    feet = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    feet.primary = replace(feet.primary, mode="body", pattern=r"^(l_foot|r_foot)$")


def _box_sole_spec(inner):
    return rc.add_box_soles(inner())


def _make(kind: str, play: bool, imu: bool = False) -> ManagerBasedRlEnvCfg:
    if kind == "run":
        cfg = _make("flat", play, imu)
        _run(cfg, play)
        return cfg
    from mjlab_microduck.tasks import qdd_biped_rough_env_cfg as rough
    from mjlab_microduck.tasks.qdd_biped_velocity_env_cfg import make_qdd_biped_velocity_env_cfg

    # Flat = the rough task on a plane: the same sensors, so the same critic inputs.
    cfg = rough.make_qdd_biped_rough_env_cfg(play=play)
    if kind == "flat":
        flat = make_qdd_biped_velocity_env_cfg(play=play)
        cfg.scene.terrain = flat.scene.terrain
        cfg.sim = flat.sim
        cfg.events["reset_base"] = flat.events["reset_base"]
        cfg.rewards["feet_flat"].weight = flat.rewards["feet_flat"].weight
        assert cfg.rewards["feet_flat"].weight < rough.FEET_FLAT_WEIGHT_ROUGH
        cfg.curriculum.pop("terrain_levels", None)
        scan = cfg.observations["critic"].terms["height_scan"]
        cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
            func=microduck_mdp.height_scan_blurred,
            params={**scan.params, "noise_m": FLAT_SCAN_NOISE_M},
            scale=scan.scale,
        )
    else:
        old = cfg.scene.terrain.terrain_generator
        cfg.scene.terrain.terrain_generator = qdd_box_terrains_cfg(rough.TERRAIN_PATCH_SIZE, old.num_rows)
        cfg.scene.terrain.terrain_generator.difficulty_range = old.difficulty_range
        # Without this flag mujoco_warp finds box-box contacts with its GJK code, which loses
        # corners of a slightly tilted foot (1 contact for 2-4, sometimes none): the walking
        # policy then falls on a flat box, and training on it ended in standing still.
        cfg.sim.mujoco.disableflags = (*cfg.sim.mujoco.disableflags, "nativeccd")
        # mjlab builds its buffers from the compiled pose, the robot at the world origin: there it
        # may be inside a grid tile or a stair (seen: 165 contacts)
        cfg.sim.nconmax = 250
        if qdd_v2.V2:
            _box_soles(cfg)
    if kind == "rough" and not play:
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=microduck_mdp.qdd_terrain_levels_follow, params={"min_follow": MIN_FOLLOW_TO_CLIMB}
        )

    _leg_gains(cfg, play)
    cfg = A.add_arms_to_env_cfg(cfg, policy_arms=True)
    A._set_arm_home(cfg)
    A._set_walk_legs(cfg)
    A._add_arm_swing(cfg)
    A._add_ankle_torque_cost(cfg, ANKLE_STAGES_IT)
    A._add_walk_bus_cost(cfg, BUS_STAGES_IT)
    if kind == "rough":  # only the spikes pay on rough ground (qdd_biped_arms ROUGH_BUS_THRESHOLD_A)
        cfg.rewards["bus_current"].params["threshold_a"] = A.ROUGH_BUS_THRESHOLD_A
    _real_robot(cfg, play, imu)
    _real_signals(cfg, play, imu)
    _commands(cfg, play)
    _rewards(cfg, kind)
    if play:
        cfg.curriculum = {}
    return cfg


def make_qdd_biped_flat_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _make("flat", play)


def make_qdd_biped_rough_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _make("rough", play)


def make_qdd_biped_flat_real_imu_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _make("flat", play, imu=True)


def make_qdd_biped_rough_real_imu_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _make("rough", play, imu=True)


def make_qdd_biped_run_real_imu_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _make("run", play, imu=True)


def build_real_policy_io(task: str) -> dict:
    """The arms walking contract with the gains and joint ranges trained here."""
    io = set_real_actuators(A.build_walking_arms_policy_io(task))
    acts = io["actuators"]
    acts["kp_nm_per_rad"] = [_walk_kp(n, kp) for n, kp in zip(acts["joint_order"], acts["kp_nm_per_rad"])]
    return io


def set_real_actuators(io: dict) -> dict:
    """Write the gains and joint ranges of the assembled robot into a policy_io (returned)."""
    acts = io["actuators"]
    if qdd_v2.V2:
        if io.get("task", "").startswith(RUN_REAL_IMU_TASK_ID):
            io["gait_clock"].update(period_s=RUN_PERIOD_S, swing_fraction=RUN_SWING_FRACTION)
            io["commands"].update(
                lin_vel_x_range=[0.0, RUN_STAGES_IT[-1][1][1]], lin_vel_y_range=[-0.1, 0.1], ang_vel_z_range=[-0.4, 0.4]
            )
        return io
    kd = {n: LEG_KD for n in rc.QDD_JOINT_NAMES}
    kd.update({n: ANKLE_KD for n in rc.QDD_JOINT_NAMES if n.endswith("ankle_pitch")})
    kd.update({n: ARM_KD for n in rc.QDD_ARM_JOINT_NAMES})
    names = acts["joint_order"]
    acts["kd_nm_s_per_rad"] = [kd[n] for n in names]
    acts["kp_nm_per_rad"] = [
        ARM_KP if n in rc.QDD_ARM_JOINT_NAMES else kp for n, kp in zip(names, acts["kp_nm_per_rad"])
    ]
    lim = dict(zip(names, acts["joint_pos_limits_rad"]))
    lim["l_hip_roll"] = [lim["l_hip_roll"][0], HIP_ROLL_OUT]
    lim["r_hip_roll"] = [-HIP_ROLL_OUT, lim["r_hip_roll"][1]]
    for n in ("l_shoulder_pitch", "r_shoulder_pitch"):
        lim[n] = [SHOULDER_FORWARD, lim[n][1]]
    acts["joint_pos_limits_rad"] = [lim[n] for n in names]
    return io


def real_policy_io_onnx_metadata(task: str) -> dict[str, str]:
    import hashlib
    import json

    text = json.dumps(build_real_policy_io(task), indent=2) + "\n"
    return {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


assert NUM_STEPS_PER_ENV == 24  # the *_STAGES_IT above are iterations of 24 steps
