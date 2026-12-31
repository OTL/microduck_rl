"""mochi v2.0 (design of 2026-12-30, not built): qdd_biped_v2.xml and the arm data for add_arms.

    python generate_mjcf_v2.py inertia.json     # link masses / inertias measured on the CAD

Frame: origin on the hip pitch axis, midway between the legs; x forward, y left, z up. The CAD frame of
the numbers below is the design's: the legs' plane is x = 12 mm, the shoulder axis x = 0.
Hip order: pitch -> roll (48 mm lower) -> yaw. The policy keeps the v1 joint names. Each arm also has a roll
joint; it is held at ARM_ROLL_DEG here (the policies of this version do not move it).
"""
import json
import sys
from pathlib import Path

import numpy as np

X0 = 12.0  # mm, CAD x of the leg plane
W, ZR, KZ, AZ, SOLE = 78.0, -48.0, -241.0, -466.0, -516.0
SH, YA, ZE = 304.0, 135.0, 139.0  # shoulder axis, arm roll axis, elbow axis
ARM_ROLL_DEG = 10.0  # both arms outward: the legs open to 40 deg beside them (5 deg: 26)
BLUE, WHITE, DARK = "0.15 0.35 0.75 1", "0.9 0.9 0.87 1", "0.17 0.18 0.2 1"
# output-side rotor inertia [kg m^2]: values used for RobStride models elsewhere, NOT measured: randomised widely
ARMATURE = dict(rs00=0.001, rs02=0.0042, rs06=0.012, el05=0.0007)
ANKLE_RATIO = 1.47  # joint torque / motor torque of the ankle linkage (crank 34, lever 50 mm)
D = np.pi / 180
# sole outline of the foot chosen on 2026-12-31 ("B"), left foot, mm in the leg's frame (y + = outward), 13 points
# of the CAD spline (ftb.py). The toe pad curling up is not in it. A few points only: MuJoCo then finds 4 contacts
# that span the sole; a fine mesh gives neighbouring ones.
FOOT = [(95, -6), (88, -34), (64, -45.5), (0, -44), (-45, -40.5), (-77, -34), (-92, -3), (-77, 28), (-45, 34.5)]
FOOT += [(0, 38.5), (62, 40), (80, 30), (93, 7)]
FOOT_H = 22.0


def f(*v):
    return " ".join(f"{float(x):.6g}" for x in np.ravel(v))


def link(d, name, origin):
    """mass, com and inertia (about the com) of a CAD group in the frame at `origin` [CAD mm]."""
    q = d["links"][name]
    return q["mass"], np.array(q["com"]) - np.array(origin) / 1000, np.array(q["I"])


def merge(*parts):
    m = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / m
    i = sum(p[2] + p[0] * (np.dot(p[1] - c, p[1] - c) * np.eye(3) - np.outer(p[1] - c, p[1] - c)) for p in parts)
    return m, c, i


def turn(p, a):
    """a link's inertial seen after turning it by `a` rad about x (the frame origin is on the axis)"""
    r = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return p[0], r @ p[1], r @ p[2] @ r.T


def inertial(p, s):
    m, c, i = p
    c = c * [1, s, 1]
    return f'<inertial pos="{f(c)}" mass="{m:.4g}" fullinertia="{f(i[0,0], i[1,1], i[2,2], s*i[0,1], i[0,2], s*i[1,2])}"/>'


def cyl(a, b, r, s, rgba=BLUE):
    a, b = np.array(a) * [1, s, 1] / 1000, np.array(b) * [1, s, 1] / 1000
    return f'<geom class="visual" type="cylinder" fromto="{f(a, b)}" size="{r/1000:.4g}" rgba="{rgba}"/>'


def box(lo, hi, s=1, rgba=WHITE, name=None):
    lo, hi = np.array(lo, float), np.array(hi, float)
    c, h = (lo + hi) / 2 * [1, s, 1] / 1000, (hi - lo) / 2 / 1000
    n = f'name="{name}" class="collision"' if name else 'class="visual"'
    return f'<geom {n} type="box" pos="{f(c)}" size="{f(h)}" rgba="{rgba}"/>'


def foot_mesh(sd):
    s = 1 if sd == "l" else -1
    v = [(x / 1000, s * y / 1000, (SOLE - AZ + z) / 1000) for x, y in FOOT for z in (0, FOOT_H)]
    return f'<mesh name="{sd}_foot" vertex="{f(v)}"/>'


def cap(a, b, r, s, name=None, rgba=WHITE):
    a, b = np.array(a) * [1, s, 1] / 1000, np.array(b) * [1, s, 1] / 1000
    n = f'name="{name}" class="collision"' if name else 'class="visual"'
    return f'<geom {n} type="capsule" fromto="{f(a, b)}" size="{r/1000:.4g}" rgba="{rgba}"/>'


def leg(d, sd):
    s = 1 if sd == "l" else -1
    ax = X0
    hp = link(d, "link", (ax, W, 0))
    hr = link(d, "yoke", (ax, W, ZR))
    th = link(d, "thigh", (ax, W, ZR))
    sh = link(d, "shank", (ax, W, KZ))
    ft = link(d, "foot", (ax, W, AZ))
    roll = (-20, 60) if s > 0 else (-60, 20)
    a = ARMATURE
    kz, az, so = KZ - ZR, AZ - KZ, SOLE - AZ
    x = [
        f'<body name="{sd}_hip_pitch_link" pos="{f(0, s*W/1000, 0)}">',
        f'<joint name="{sd}_hip_pitch" axis="0 1 0" range="{f(-120*D, 60*D)}" armature="{a["rs02"]}"/>',
        inertial(hp, s),
        cyl((-24.5, 0, ZR), (26.5, 0, ZR), 28.5, s),
        box((-30, -38, -90), (46, 40, 28), s, WHITE),
        f'<body name="{sd}_hip_roll_link" pos="{f(0, 0, ZR/1000)}">',
        f'<joint name="{sd}_hip_roll" axis="1 0 0" range="{f(roll[0]*D, roll[1]*D)}" armature="{a["rs00"]}"/>',
        inertial(hr, s),
        f'<body name="{sd}_thigh" pos="0 0 0">',
        f'<joint name="{sd}_hip_yaw" axis="0 0 1" range="{f(-60*D, 60*D)}" armature="{a["rs00"]}"/>',
        inertial(th, s),
        cyl((0, 0, -92), (0, 0, -42), 28.5, s),
        cyl((0, -26, kz), (0, 24.5, kz), 44, s),
        cap((0, 0, -70), (0, 0, kz + 30), 33, s),
        cap((0, 0, -75), (0, 0, kz + 45), 32, s, f"{sd}_thigh_collision"),
        f'<geom name="{sd}_knee_motor_collision" class="collision" type="sphere" pos="{f(0, 0, kz/1000)}" size="0.048"/>',
        f'<body name="{sd}_shank" pos="{f(0, 0, kz/1000)}">',
        f'<joint name="{sd}_knee" axis="0 1 0" range="{f(0, 110*D)}" armature="{a["rs06"]}"/>',
        inertial(sh, s),
        cyl((0, -26, -95), (0, 25, -95), 28.5, s),
        cap((0, 0, -45), (0, 0, az + 48), 31, s),
        cap((0, 0, -60), (0, 0, az + 48), 31, s, f"{sd}_shank_collision"),
        f'<body name="{sd}_foot" pos="{f(0, 0, az/1000)}">',
        f'<joint name="{sd}_ankle_pitch" axis="0 1 0" range="{f(-50*D, 30*D)}" armature="{a["rs00"]*ANKLE_RATIO**2:.5g}"/>',
        inertial(ft, s),
        f'<geom class="visual" type="mesh" mesh="{sd}_foot" rgba="{DARK}"/>',
        f'<geom name="{sd}_foot_collision" class="collision" type="mesh" mesh="{sd}_foot" rgba="{DARK}"/>',
        f'<site name="{sd}_foot_site" pos="{f(0, 0, so/1000)}"/>',
        "</body></body></body></body></body>",
    ]
    return "\n".join(x)


def main(src):
    d = json.load(open(src))
    m, c, i = link(d, "body", (X0, 0, 0))
    ears = [cap((10 - 42 * t0, 72 + 3 * t0, 412 + 145 * t0), (10 - 42 * t1, 72 + 3 * t1, 412 + 145 * t1), 5, s) for s in (1, -1) for t0, t1 in ((0, 0.5), (0.5, 1))]
    torso = [
        '<body name="torso" pos="0 0 0">',
        '<freejoint name="root"/>',
        '<site name="imu" pos="-0.03 0 0.27"/>',
        inertial((m, c, i), 1),
        cyl((0, 3, 0), (0, 48.7, 0), 39, 1),
        cyl((0, 3, 0), (0, 48.7, 0), 39, -1),
        box((-54, -33, -60), (44, 33, 33)),
        box((-52, -60, 33), (44, 60, 130)),
        box((-70, -100, 130), (48, 100, 343)),
        cap((-24, 0, 343), (-20, 0, 385), 13, 1, None, DARK),
        cap((22, -46, 402), (22, 46, 402), 21, 1),
        box((36, -46, 390), (46, 46, 414), 1, "0.05 0.05 0.06 1"),
        *ears,
        box((-70, -100, 135), (48, 100, 343), 1, WHITE, "torso_collision"),
        box((-52, -58, 33), (44, 58, 135), 1, WHITE, "torso_deck_collision"),
        leg(d, "l"),
        leg(d, "r"),
        "</body>",
    ]
    total = 0.0
    arm = {}
    pivot = (X0, YA, SH)  # body frame: x of the legs' plane; the shoulder axis is 12 mm behind
    r = ARM_ROLL_DEG * D
    base = (0.0, YA, SH)
    up = merge(link(d, "sh", base), turn(link(d, "up", base), r))
    fo = link(d, "fo", (0.0, YA, ZE))
    for n, p in (("upper", up), ("fore", fo)):
        arm[n] = dict(mass=p[0], com=p[1].tolist(), inertia=p[2].tolist())
    arm.update(shoulder_pos=[-X0 / 1000, YA / 1000, SH / 1000], roll_deg=ARM_ROLL_DEG, elbow_dz=(ZE - SH) / 1000, armature=ARMATURE["el05"])
    here = Path(__file__).parent
    (here / "v2_arms.json").write_text(json.dumps(arm, indent=1) + "\n")
    total = d["links"]["body"]["mass"] + 2 * sum(v["mass"] for k, v in d["links"].items() if k != "body")
    xml = f"""<!-- GENERATED by generate_mjcf_v2.py (mochi v2.0, CAD of 2026-12-30). Do not edit by hand. -->
<!-- total mass with the arms {total:.3f} kg -->
<mujoco model="qdd_biped">
  <compiler angle="radian" autolimits="true"/>
  <default>
    <joint damping="0.05" frictionloss="0.1"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="collision"><geom group="3" mass="0" friction="0.8 0.02 0.01"/></default>
  </default>
  <asset>
    {foot_mesh("l")}
    {foot_mesh("r")}
  </asset>
  <worldbody>
{chr(10).join(torso)}
  </worldbody>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_ang_vel" site="imu"/>
    <velocimeter name="imu_lin_vel" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
    <subtreeangmom name="root_angmom" body="torso"/>
  </sensor>
</mujoco>
"""
    (here / "qdd_biped_v2.xml").write_text(xml)
    print("total", round(total, 3))


if __name__ == "__main__":
    main(sys.argv[1])
