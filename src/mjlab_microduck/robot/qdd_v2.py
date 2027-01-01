"""mochi v2.0 (design of 2026-12-30, not built yet): the switch and every number of the v2.0 body that is
not in robot/qdd_biped/qdd_biped_v2.xml. The QDD tasks (walking, run, jump, get-up) are shared with v1.1:
with the switch on, robot/qdd_biped_constants.py and the task files take their values from here.

Switch: a task id ending in "-MochiV2" on the command line (yatai passes only the task id), or QDD_ROBOT=v2.

The body against v1.1: legs 0.516 m (0.31), 13.4 kg (8.65), hip order pitch -> roll -> yaw, RobStride motors on
a 12-cell battery. Scaling used below: length x1.665, time and speed x1.29, torque x2.58.
"""

import math
import os
import sys
from pathlib import Path

TASK_SUFFIX = "-MochiV2"
V2 = os.environ.get("QDD_ROBOT", "") == "v2" or (
    "QDD_ROBOT" not in os.environ and any(a.endswith(TASK_SUFFIX) for a in sys.argv)
)
if V2:
    os.environ["QDD_ROBOT"] = "v2"  # worker processes

LENGTH, TIME, TORQUE = 1.665, 1.29, 2.58

DIR = Path(__file__).parent / "qdd_biped"
XML = DIR / "qdd_biped_v2.xml"
ARMS_JSON = DIR / "v2_arms.json"
JUMP_SPEC = "hop_v2"  # skills/hop_v2.json
DANCE_SPEC = "dance"  # skills/dance.json, its table and its arms (scripts/qdd_v2_dance.py)
HAS_JUMP = not V2 or (DIR / "skills" / f"{JUMP_SPEC}.json").exists()
GETUP_DEMO_NPZ, GETUP_ROLL_NPZ, GETUP_STATES_NPZ = (DIR / f"getup_{n}_v2.npz" for n in ("demo", "roll", "states"))
GETUP_FALLS_NPZ = DIR / "getup_falls_v2.npz"  # scripts/qdd_getup_states.py, what the search starts from
HAS_GETUP = not V2 or GETUP_DEMO_NPZ.exists()

LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch")
# hip pitch axis above the sole with the hip and ankle at -knee / 2 (MuJoCo; the ankle axis is 50 mm up)
THIGH, SHANK, ANKLE_H = 0.241, 0.225, 0.050


def stand_z(knee: float) -> float:
    return (THIGH + SHANK) * math.cos(knee / 2) + ANKLE_H


# --- motors: torque [Nm] available against speed [rpm] at 48 V (maker's curves read off the RS00 / RS06 manuals;
# RS02 and EduLite 05: only peak, rated and no-load speed known, the shape between them is assumed). At another
# voltage the curve moves by the loss of no-load speed. copper: heat in the windings [W / Nm^2], estimated from
# the torque constant and the line resistance.
MOTORS = {
    "rs00": dict(
        rpm=(45, 90, 140, 180, 200, 220, 240, 260, 280, 300, 315),
        nm=(14, 13, 12, 10.5, 9.3, 8, 7, 5.5, 4, 2.3, 0),
        copper=1.0,
    ),
    "rs02": dict(rpm=(150, 200, 250, 300, 360, 410), nm=(17, 15, 12, 9, 6, 0), copper=0.75),
    "rs06": dict(
        rpm=(250, 270, 290, 310, 330, 350, 370, 390, 410, 430, 450, 470, 490, 510),
        nm=(36, 35.5, 32, 30, 27, 23, 20, 17, 16, 15, 11, 7, 2, 0),
        copper=0.25,
    ),
    "el05": dict(rpm=(100, 430), nm=(6, 0), copper=4.6),
}
ANKLE_RATIO = 1.47  # ankle torque / motor torque (crank 34 mm, lever 50 mm)
# kd: a delayed speed term shakes the rotor J against the flex K of the leg when w x delay passes about pi / 2 at
# the w where J w^2 - K - kp = kd w (v1.1 hummed, robo L164 / L170; the v2.0 hip roll with kd 0.9 in the sim).
# 2027-01-01: 2.25 ms inside the driver, as measured on v1.1's motors (1.5 ms assumed before: with 2.25 the hip roll of
# every walking policy shook before the first step). For it: hip pitch kd 1.0 (2.5), arms 0.1 (0.2), and the walking
# tasks have softer hips (WALK_KP). robo's robot.toml has the same numbers as limits (walk_kp_max, kd_max).
# joint -> (motor, gear between motor and joint, kp, kd, peak torque at the joint)
JOINTS = {
    "hip_pitch": ("rs02", 1.0, 100.0, 1.0, 17.0),
    "hip_roll": ("rs00", 1.0, 80.0, 0.5, 14.0),
    "hip_yaw": ("rs00", 1.0, 60.0, 0.5, 14.0),
    "knee": ("rs06", 1.0, 120.0, 3.0, 36.0),
    "ankle_pitch": ("rs00", ANKLE_RATIO, 50.0, 1.0, 14.0 * ANKLE_RATIO),
    "shoulder_pitch": ("el05", 1.0, 25.0, 0.1, 6.0),
    "elbow": ("el05", 1.0, 25.0, 0.1, 6.0),
}
WALK_KP = {"hip_roll": 50.0, "hip_yaw": 50.0}  # only walking: the roll of the get-up needs the 80
ANKLE_RATED_NM = 5.0 * ANKLE_RATIO

V_NOMINAL = 43.0
V_RANGE = (38.0, 49.0)  # 12 cells under load: 3.2 .. 4.1 V
STRENGTH_RANGE = (0.8, 1.05)  # the curves above are the maker's, not measured
# Rotor inertia at the joint [kg m^2]: from as light as v1.1's motors or the data sheet to what others measured on these
# motors (RS00 20x, EL05 12x, RS06 1.7x the data sheet: github.com/orribbie/ActuBench, MotomindKR/bello-stack PR 157).
ARMATURE_RANGE = (0.6, 1.6)  # of the XML's (data sheet), for the tasks that are not "Real"
ARMATURE = {
    "hip_pitch": (0.0042, 0.012),
    "hip_roll": (0.0022, 0.0203),
    "hip_yaw": (0.0022, 0.0203),
    "knee": (0.012, 0.0203),
    "ankle_pitch": (0.00475, 0.0439),
    "shoulder_pitch": (0.0007, 0.0084),
    "elbow": (0.0007, 0.0084),
}
BUS_LIMIT_A = 30.0  # one string of P30B cells

SHOULDER_RANGE = (-math.pi, math.radians(30.0))  # - = forward / up
ELBOW_RANGE = (0.0, math.radians(120.0))
# The arm's sideways joint (rc.add_arm_side_joints), only in the tasks that move it: as the other two of the arm
ARM_SIDE = ("el05", 1.0, 25.0, 0.1, 6.0)
ARM_SIDE_ARMATURE = (0.0007, 0.0084)
ARM_SIDE_RANGE = (math.radians(-28.0), math.radians(100.0))  # + = outward
KNEE_MAX_DEG = 110.0  # no pose dependence: nothing is behind the hip


def joint(name: str) -> tuple:
    j = name.split("_", 1)[1]
    return ARM_SIDE if j == "shoulder_roll" else JOINTS[j]


def armature(name: str) -> float:
    """The middle of ARMATURE (geometric), for the runs without randomization."""
    lo, hi = ARMATURE[name.split("_", 1)[1]]
    return math.sqrt(lo * hi)


def motor_code(j: str) -> str:
    """'rs00' or 'rs00@1.47' (gear between the motor and the joint) for QddMotorActuatorCfg.motor."""
    m, g = JOINTS[j][:2]
    return m if g == 1.0 else f"{m}@{g}"


def copper_per_nm2(name: str) -> float:
    """winding heat [W / Nm^2] against the torque at the joint"""
    m, g = joint(name)[:2]
    return MOTORS[m]["copper"] / g**2
