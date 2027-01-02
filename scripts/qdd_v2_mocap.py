"""Motion capture -> mochi v2.0 (or v1.1 with QDD_ROBOT=v1), with the steps: a dance recorded as joint angles of a Unitree G1 (CSV: root position [m],
root quaternion wxyz, dof_<joint>(rad)) becomes the motion of the robot, its torques and the files of the skill.

1. what the dancer does: torso orientation, hip height, where the feet are and when they are up, elbows and hands;
2. feet: one that is down stays where it is, flat; lifts and turns are kept; the stance width is scaled (v2.0 has no
   ankle roll: its soles are flat only with the legs upright);
3. the centre of mass is moved sideways / forwards so that the pressure point stays under the soles (shift());
4. inverse kinematics, then the floor forces at the corners of the soles that touch and the joint torques (dynamics()).

The recording is not in the repo (ChingMu MotionDecode: research, personal study and prototypes, no selling; credit it).

  python scripts/qdd_v2_mocap.py --csv X.csv --g1 g1.xml --from 45.7 --to 57.9 --npz out.npz
"""

import argparse
import math
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QDD_ROBOT", "v2")

import mujoco
import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import least_squares, nnls

sys.path.insert(0, str(Path(__file__).parent))
import qdd_v2_dance as K  # noqa: E402

from mjlab_microduck.robot import qdd_biped_constants as rc  # noqa: E402

D = math.radians
DT = 0.02
LEG = (0.466 if rc.V2 else 0.26) / 0.6  # leg length of the robot / G1
HIP_DOWN = 0.012  # m: the knees stay bent
STANCE_MIN = 0.0 if rc.V2 else 0.11  # m between the middles of the feet, sideways (v1.1: the shanks meet before)
FOOT_GAP = 0.0 if rc.V2 else 0.014  # m between the soles seen from above
SOLE = (0.075, 0.035)  # m, half (v1.1)
TOES_OUT = None if rc.V2 else D(12)  # rad, both hip yaws together: behind the hips the covers of the roll motors meet at 21 deg
LIFT_SOFT, LIFT_MAX = (9.0, 9.0) if rc.V2 else (0.05, 0.10)  # m: lifts above the first are pressed together below the second
COM_Z = 0.45 if rc.V2 else 0.29  # m
ARM_LINKS = (0.165, 0.2) if rc.V2 else (rc.ARM_UPPER, rc.ARM_LENGTH - rc.ARM_UPPER)  # m
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "elbow") if rc.V2 else ("shoulder_pitch", "elbow")
WIDTH_GAIN = 0.5  # of the dancer's stance width, around the robot's own
LEAD, TAIL = 1.0, 1.0  # s from standing into the dance and back
LIFT_Z, LIFT_V = 0.014, 0.35  # the dancer's foot is up: toes higher than this [m] or faster than this [m/s]
PITCH_GAIN = 0.7  # of the heel lifts
TOE_G1, TOE = np.array([0.12, 0.0, -0.035]), 0.095  # tip of the sole from the ankle of the G1 / from the foot site
if not rc.V2:
    TOE = 0.07
ARM_LO, ARM_HI = np.array([-3.05, D(6), 0.03]), np.array([0.49, D(98), 2.05])  # pitch, opening, elbow
if not rc.V2:  # the arm swings in one plane
    ARM_LO, ARM_HI = np.array([-1.35, 0.03]), np.array([2.1, 2.3])
G = 9.81


# --- the recording -----------------------------------------------------------------------------------------------
def load_g1(csv, xml, t0, t1, step=2):
    """body positions, orientations (by name) of the rows t0..t1 (120 Hz) every ``step`` rows, and their period"""
    x = re.sub(r'<mesh [^>]*/>|<geom [^>]*mesh="[^>]*/>', "", Path(xml).read_text())
    m = mujoco.MjModel.from_xml_string(x)
    with open(csv) as f:
        head = [c.split("(")[0] for c in f.readline().strip().split(",")]
    a = np.loadtxt(csv, delimiter=",", skiprows=1)[int(t0 * 120) : int(t1 * 120) + 1 : step]
    q = np.zeros((len(a), m.nq))
    q[:, :7] = a[:, :7]
    for j in range(1, m.njnt):
        q[:, m.jnt_qposadr[j]] = a[:, head.index("dof_" + m.joint(j).name)]
    d = mujoco.MjData(m)
    P, R = np.zeros((len(q), m.nbody, 3)), np.zeros((len(q), m.nbody, 9))
    com = np.zeros((len(q), 3))
    for k in range(len(q)):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        P[k], R[k], com[k] = d.xpos, d.xmat, d.subtree_com[0]
    R = R.reshape(len(q), m.nbody, 3, 3)
    n = [m.body(i).name for i in range(m.nbody)]
    return {**{b: P[:, i] for i, b in enumerate(n)}, "com": com}, {b: R[:, i] for i, b in enumerate(n)}, step / 120


def smooth(x, dt, s):
    k = np.arange(-int(4 * s / dt) - 1, int(4 * s / dt) + 2) * dt
    w = np.exp(-0.5 * (k / s) ** 2)
    y = np.pad(x, [(len(k) // 2,) * 2] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda c: np.convolve(c, w / w.sum(), "valid"), 0, y)


def orth(A):
    u, _, v = np.linalg.svd(A)
    return u @ v


def log3(R):
    """rotation vector of small to middle rotations, last two axes = matrix"""
    w = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.linalg.norm(w, axis=-1, keepdims=True)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1)[..., None] - 1)
    return w * np.where(s > 1e-6, np.arctan2(s, c) / np.maximum(s, 1e-6), 1.0)


def rotz(a):
    c, s, o = np.cos(a), np.sin(a), 0 * a
    return np.moveaxis(np.array([[c, -s, o], [s, c, o], [o, o, o + 1]]), (0, 1), (-2, -1))


def roty(a):
    c, s, o = np.cos(a), np.sin(a), 0 * a
    return np.moveaxis(np.array([[c, o, s], [o, o + 1, o], [-s, o, c]]), (0, 1), (-2, -1))


# v1.1: the motor of the elbow passes the bracket of the hip yaw motor and the plug of the hip pitch motor within mm, and
# the collision shapes of the training have neither. Boxes around these parts [mm, axes of the link, left side], from the CAD.
ARM_GUARDS = {
    "elbow_motor": ("upper_arm", (-23, 15.5, -122.9), (23, 68.5, -77.1)),
    "yaw_bracket_top": ("hip_yaw_link", (-94, -46, -12), (17, 46, 0)),
    "yaw_bracket_back": ("hip_yaw_link", (-95.5, -46, -110), (-74, 46, 0)),
    "pitch_plug": ("hip_roll_link", (10.3, 39.5, 10.3), (44.5, 54.5, 44.5)),
}
ARM_KEEP = 0.013  # m, wanted between them


class Arms:
    """shoulder pitch, opening and elbow of one side from where the person's elbow and hand are"""

    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.d.qpos[:] = model.qpos0
        self.d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]

    def solve(self, side, upper, fore):
        m, d, sg = self.m, self.d, 1 if side == "l" else -1
        qa = [m.joint(f"{side}_{j}").qposadr[0] for j in ARM_JOINTS]
        sh, el, hand = m.site(f"{side}_shoulder_site").id, m.site(f"{side}_elbow_site").id, m.body(f"{side}_forearm").id
        L1, L2 = ARM_LINKS
        out, x = np.zeros((len(upper), len(qa))), None
        sign = np.array([1, sg, 1.0] if len(qa) == 3 else [1, 1.0])

        def f(x, k, prev):
            d.qpos[qa] = sign * x
            mujoco.mj_kinematics(m, d)
            s, e = d.site_xpos[sh], d.site_xpos[el]
            h = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ [0, 0, -L2]
            want = upper[k] * L1
            r = [3 * (e - s - want), 5 * (h - s - want - fore[k] * L2)]
            return np.concatenate(r + ([0.08 * (x - prev)] if prev is not None else []))

        for k in range(len(upper)):
            starts = [x] if x is not None else [np.array(a) for a in ((0, 0.3, 1), (-1.5, 0.3, 1), (-2.5, 0.5, 1), (0, 1.2, 1))]
            starts = [np.r_[a[0], a[-1]] for a in starts] if len(qa) == 2 and x is None else starts
            x = min(
                (least_squares(f, np.clip(a, ARM_LO + 1e-3, ARM_HI - 1e-3), bounds=(ARM_LO, ARM_HI), args=(k, x), xtol=1e-5) for a in starts),
                key=lambda s: s.cost,
            ).x  # fmt: skip
            out[k] = x
        return out


# --- the robot ---------------------------------------------------------------------------------------------------
SIDE = tuple(rc.QDD_ARM_SIDE_JOINTS) if rc.V2 else ()
SIDE_HOME = [rc.ARM_SIDE_HOME, -rc.ARM_SIDE_HOME][: len(SIDE)]


class MocapBody(K.Body):
    """scripts/qdd_v2_dance.py Body with the arms' sideways joints"""

    def __init__(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "robot.xml"
            f.write_text(side_spec().to_xml())
            super().__init__(str(f))
        self.qs, self.vs = (np.array([getattr(self.m.joint(n), a)[0] for n in SIDE], dtype=int) for a in ("qposadr", "dofadr"))
        self.arm_q = np.array([self.m.joint(f"{s}_{j}").qposadr[0] for s in "lr" for j in ARM_JOINTS])
        self.arm_sign = np.array([1, 1, 1, 1, -1, 1.0]) if rc.V2 else np.ones(4)
        self.leg_v = self.r.va[:10]
        d = self.d
        d.qpos[self.qs] = SIDE_HOME
        mujoco.mj_forward(self.m, d)
        c = []
        for s, i in zip("lr", self.feet):  # the corners of the sole in the axes of the foot site
            g = self.m.geom(f"{s}_foot_collision").id
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                v = self.m.geom_size[g] * [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            else:
                a, n = self.m.mesh_vertadr[self.m.geom_dataid[g]], self.m.mesh_vertnum[self.m.geom_dataid[g]]
                v = self.m.mesh_vert[a : a + n]
            v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.site_xpos[i]
            lo, hi = v.min(0), v.max(0)
            p = np.array([[x, y, lo[2]] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
            c.append(p @ d.site_xmat[i].reshape(3, 3))
        self.corner = np.array(c)
        self.hip_z = 0.5 * (d.xanchor[self.m.joint("l_hip_roll").id] + d.xanchor[self.m.joint("r_hip_roll").id])[2] + self.z0

    def corners(self):
        return np.array([self.d.site_xpos[i] + c @ self.d.site_xmat[i].reshape(3, 3).T for i, c in zip(self.feet, self.corner)])


def side_spec():
    from mjlab_microduck.tasks import qdd_biped_real as R

    spec = R._real_spec(lambda: (rc.add_arm_side_joints if rc.V2 else lambda s: s)(rc.get_qdd_biped_getup_arms_spec()), 0.0, free_arms=True)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], friction=[1, 0.005, 0.0001])
    for s, sg in (("l", 1), ("r", -1)) if not rc.V2 else ():
        for n, (body, lo, hi) in ARM_GUARDS.items():
            lo, hi = np.array(lo) / 1e3, np.array(hi) / 1e3
            c = (lo + hi) / 2 * [1, sg, 1]
            g = dict(name=f"{s}_{n}", pos=c, contype=0, conaffinity=0, mass=0)
            if n == "elbow_motor":
                y = np.array([0, (hi[1] - lo[1]) / 2, 0])
                g = {**g, "type": mujoco.mjtGeom.mjGEOM_CYLINDER, "fromto": np.r_[c - y, c + y], "size": [(hi[0] - lo[0]) / 2, 0, 0]}
                del g["pos"]
            else:
                g |= dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=(hi - lo) / 2)
            spec.body(f"{s}_{body}").add_geom(**g)
    spec.compile()
    return spec


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def sole_gap(f, yaw, down_only=False):
    """distance of the two soles seen from above [m], negative: how deep they overlap; rows of two rectangles"""
    c = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * SOLE
    R = rotz(yaw)[:, :, :2, :2]
    P = f[:, :, None, :2] + np.einsum("nfij,cj->nfci", R, c)
    best = np.full(len(f), -9.0)
    for i in (0, 1):  # separating axes: the largest gap along a side of either sole
        for j in (0, 1):
            a = np.einsum("nfci,ni->nfc", P, R[:, i, :, j])
            best = np.maximum(best, np.maximum(a[:, 0].min(1) - a[:, 1].max(1), a[:, 1].min(1) - a[:, 0].max(1)))
    return best


def targets(b, csv, g1, t0, t1):
    """rows every DT, standing at both ends: dict t, hip (n,3), torso (n,3,3), foot (n,2,3), yaw, pitch (n,2), down (n,2), arm (n,6)"""
    P, R, h = load_g1(csv, g1, t0, t1)
    n = len(P["pelvis"])
    sides = ("left", "right")
    ank = np.stack([P[f"{s}_ankle_roll_link"] for s in sides], 1)
    Rf = np.stack([R[f"{s}_ankle_roll_link"] for s in sides], 1)
    hip = 0.5 * (P["left_hip_roll_link"] + P["right_hip_roll_link"])
    chest = R["torso_link"]
    yaw = np.unwrap(np.arctan2(chest[:, 1, 0], chest[:, 0, 0]))
    fyaw = np.arctan2(Rf[:, :, 1, 0], Rf[:, :, 0, 0])
    fyaw = np.unwrap((fyaw - np.median(yaw) + np.pi) % (2 * np.pi) - np.pi, axis=0)
    pitch = np.arcsin(np.clip(-Rf[:, :, 2, 0], -1, 1))
    toe = ank + np.einsum("nfij,j->nfi", Rf, TOE_G1)
    z = toe[:, :, 2] - np.percentile(toe[:, :, 2], 15, axis=0)
    flat = np.abs(pitch - np.percentile(pitch, 20, axis=0)) < D(6)
    pitch = pitch - np.array([np.median(pitch[flat[:, i], i]) for i in (0, 1)])
    pitch = PITCH_GAIN * np.clip(pitch - D(5), 0, D(45))  # the sole is flat below 5 deg
    # straight ahead = the mean direction of the two feet where the piece starts and ends
    k = int(0.15 / h)
    ahead = 0.5 * (fyaw[:k].mean() + fyaw[-k:].mean())
    Z = rotz(np.array(-np.median(yaw) - ahead))
    fyaw = fyaw - ahead
    mid0 = ank[:k].mean((0, 1)) * [1, 1, 0]
    toe, com, chest = (toe - mid0) @ Z.T, (P["com"] - mid0) @ Z.T, Z @ chest
    v = np.linalg.norm(np.gradient(smooth(toe, h, 0.02), h, axis=0), axis=2)
    up = (z > LIFT_Z) | (v > LIFT_V)
    for i in (0, 1):  # neither contacts nor lifts shorter than 0.08 s
        for lift in (False, True):
            for a, c in runs(up[:, i] == lift):
                if (c - a) * h < 0.08 and a > 0 and c < n:
                    up[a:c, i] = not lift
    both = up.all(1)  # v2.0 does not jump: the lower foot stays down
    low = np.argmin(smooth(z, h, 0.03), 1)
    up[both, low[both]] = False
    up[:k] = up[-k:] = False
    # from the toes to the middle of the sole (flat), the stance width, then the feet that are down stay in place
    own = b.foot0[0, 1] - b.foot0[1, 1]
    sole = toe - rotz(fyaw) @ np.array([TOE_G1[0] - 0.035, 0, 0])
    mid, half = sole.mean(1), 0.5 * (sole[:, 0] - sole[:, 1])
    f = np.zeros((n, 2, 3))
    base = np.array([0, 0.5 * 0.237, 0])
    for i, sg in ((0, 1), (1, -1)):
        f[:, i] = mid * LEG + sg * ((half - base) * LEG * [1, WIDTH_GAIN, 0] + [0, 0.5 * own, 0])
        f[:, i, 2] = np.where(up[:, i], np.maximum(z[:, i] - 0.004, 0) * LEG, 0)
        over = np.maximum(f[:, i, 2] - LIFT_SOFT, 0)
        f[:, i, 2] -= over - (LIFT_MAX - LIFT_SOFT) * np.tanh(over / max(LIFT_MAX - LIFT_SOFT, 1e-9)) if LIFT_MAX > LIFT_SOFT else 0
    if TOES_OUT:
        out = np.maximum(fyaw[:, 0] - fyaw[:, 1] - TOES_OUT, 0)
        fyaw = fyaw - 0.5 * out[:, None] * [1, -1]
    if STANCE_MIN:  # in the robot's own direction; a crossed or a closed stance opens
        ax = rotz(yaw - np.median(yaw) - ahead)[:, :2, 1]
        gap = np.einsum("nj,nj->n", f[:, 0, :2] - f[:, 1, :2], ax)
        f[:, :, :2] += 0.5 * np.maximum(STANCE_MIN - gap, 0)[:, None, None] * np.stack([ax, -ax], 1)
    ofs, oyaw = np.zeros((n, 2, 3)), np.zeros((n, 2))
    for i in (0, 1):
        ks, vs, ys = [], [], []
        for a, c in runs(~up[:, i]):
            place, ang = np.median(f[a:c, i], 0), fyaw[a:c, i]
            if a == 0 or c == n:
                place, ang = b.foot0[i] - [b.mid[0], b.mid[1], 0], np.zeros(c - a)
            pin = place - f[a:c, i]
            pin[:, 2] = 0
            ks += list(range(a, c))
            vs += list(pin)
            ys += list(ang - fyaw[a:c, i])
        ofs[:, i] = np.stack([np.interp(np.arange(n), ks, np.array(vs)[:, j]) for j in range(3)], 1)
        oyaw[:, i] = np.interp(np.arange(n), ks, ys)
    f, fyaw = f + ofs, fyaw + oyaw
    for _ in range(12 if FOOT_GAP else 0):  # soles that overlap go apart; one that is down moves as a whole
        miss = np.maximum(FOOT_GAP - sole_gap(f, fyaw), 0)
        if miss.max() < 1e-3:
            break
        for i, sg in ((0, 1), (1, -1)):
            need = miss.copy()
            for a, c in runs(~up[:, i]):
                need[a:c] = 0 if a == 0 or c == n else miss[a:c].max()
            air = smooth(np.array([need[max(0, k - 6) : k + 7].max() for k in range(n)]), h, 0.03)
            f[:, i, :2] += (0.55 * sg * np.where(up[:, i], air, need))[:, None] * ax
    sway = (com[:, :2] - sole[:, :, :2].mean(1)) * LEG
    sway = sway - np.median(sway, 0) + f[:, :, :2].mean(1)
    hz = hip[:, 2] * LEG
    hz = np.minimum(hz - np.percentile(hz, 95), 0) - HIP_DOWN
    # arms
    arm, A = Arms(b.m), []
    for s, sd in (("left", "l"), ("right", "r")):
        u, w = P[f"{s}_elbow_link"] - P[f"{s}_shoulder_roll_link"], P[f"{s}_wrist_yaw_link"] - P[f"{s}_elbow_link"]
        u, w = (np.einsum("nji,nj->ni", R["torso_link"], v / np.linalg.norm(v, axis=1, keepdims=True))[::2] for v in (u, w))
        a = arm.solve(sd, u, w)
        A.append(np.stack([np.interp(np.arange(n), np.arange(n)[::2], a[:, j]) for j in range(a.shape[1])], 1))
    A = np.hstack(A)
    # rows every DT with the ends held, faded into the standing pose
    N = int(round((LEAD + TAIL + (n - 1) * h) / DT)) + 1
    t = np.arange(N) * DT
    src = np.clip((t - LEAD) / h, 0, n - 1)
    at = lambda x: np.stack([np.interp(src, np.arange(n), c) for c in x.reshape(n, -1).T], 1).reshape((N, *x.shape[1:]))  # noqa: E731
    w = np.clip(np.minimum(t / LEAD, (t[-1] - t) / TAIL), 0, 1)
    w = w**3 * (10 - 15 * w + 6 * w * w)
    down = at((~up).astype(float)) > 0.5
    fy = smooth(at(fyaw), DT, 0.03)
    fp = smooth(w[:, None] * at(pitch), DT, 0.03)  # flat where the robot stands, also if the dancer is on the toes there
    tor = log3(at(chest))  # fade the rotation vector
    tor = smooth(w[:, None] * tor, DT, 0.05)
    Rt = np.zeros((N, 3, 3))
    for j in range(N):
        q = np.zeros(4)
        an = np.linalg.norm(tor[j])
        mujoco.mju_axisAngle2Quat(q, tor[j] / max(an, 1e-9), an)
        o = np.zeros(9)
        mujoco.mju_quat2Mat(o, q)
        Rt[j] = o.reshape(3, 3)
    foot = at(f)
    foot = smooth(foot, DT, 0.02)
    # the sole turns about its tip
    tip = np.array([TOE, 0, 0])
    foot += rotz(fy) @ tip - np.einsum("nfij,j->nfi", rotz(fy) @ roty(fp), tip)
    hipz = b.hip_z + smooth(w * (at(hz[:, None])[:, 0] - 0.0), DT, 0.05)
    home = np.array([K.SH0, *SIDE_HOME[:1], K.EL0] * 2)
    return dict(
        t=t, w=w, torso=Rt, foot=foot + [b.mid[0], b.mid[1], 0], hipz=hipz, sway=smooth(w[:, None] * at(sway), DT, 0.05),
        yaw=fy, pitch=fp, down=down, firm=smooth(down.astype(float), DT, 0.03),
        arm=smooth(home + w[:, None] * (at(A) - home), DT, 0.045),
    )  # fmt: skip


def clear_arms(b, T, Q):
    """v1.1: turns the shoulders away where the elbow motor comes closer than ARM_KEEP to the hip: the path through
    (time, shoulder angle) with the least of too close + away from the dancer + sudden (dynamic programming)"""
    m, d = b.m, b.d
    off = np.radians(np.arange(-30, 31, 2.0))
    arm = T["arm"].copy()
    for i, s in enumerate("lr"):
        a = m.geom(f"{s}_elbow_motor").id
        others = [m.geom(f"{s}_{n}").id for n in ARM_GUARDS if n != "elbow_motor"]
        j = m.joint(f"{s}_shoulder_pitch").qposadr[0]
        cost = np.zeros((len(Q), len(off)))
        for k in range(len(Q)):
            d.qpos[:] = Q[k]
            for n, x in enumerate(off):
                d.qpos[j] = np.clip(arm[k, 2 * i] + x, ARM_LO[0], ARM_HI[0])
                mujoco.mj_kinematics(m, d)
                gap = min(mujoco.mj_geomDistance(m, d, a, o, ARM_KEEP, None) for o in others)
                cost[k, n] = 30 * (1 - gap / ARM_KEEP) ** 2
        cost += T["w"][:, None] * (off / D(10)) ** 2 + (1 - T["w"][:, None]) * 1e3 * (off != 0)
        step = ((off[:, None] - off[None]) / DT / 4.0) ** 2  # rad/s
        best, back = cost[0], np.zeros(cost.shape, int)
        for k in range(1, len(Q)):
            c = best[None] + step
            back[k] = c.argmin(1)
            best = cost[k] + c.min(1)
        n = int(best.argmin())
        path = np.zeros(len(Q))
        for k in range(len(Q) - 1, -1, -1):
            path[k] = off[n]
            n = back[k, n]
        arm[:, 2 * i] = np.clip(arm[:, 2 * i] + smooth(path[:, None], DT, 0.04)[:, 0], ARM_LO[0], ARM_HI[0])
    return arm


def solve(b, T, com, it=6):
    """inverse kinematics (Gauss-Newton on root + legs): the rows of qpos, and the errors of com, feet [m]"""
    m, d, r = b.m, b.d, b.r
    N = len(T["t"])
    Q, err = np.zeros((N, m.nq)), np.zeros((N, 3))
    d.qpos[:] = 0
    d.qpos[:7] = [0, 0, b.z0, 1, 0, 0, 0]
    d.qpos[r.qa] = b.stand
    dof = np.r_[np.arange(6), b.leg_v]
    lo, hi = r.lo[:10] + D(2), r.hi[:10] - D(2)
    knee = [3, 8]
    lo[knee] = np.maximum(lo[knee], D(8))
    jh = [m.joint(f"{k}_hip_roll").id for k in "lr"]
    hb = [m.jnt_bodyid[j] for j in jh]
    Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    sg = np.array([1, -1])
    for k in range(N):
        d.qpos[b.arm_q] = b.arm_sign * T["arm"][k]
        ref = Q[k - 1, r.qa[:10]] if k else b.stand[:10]
        Rg = [rotz(np.array(T["yaw"][k, i])) @ roty(np.array(T["pitch"][k, i])) for i in (0, 1)]
        for n in range(it if k else 30):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e, J = [], []

            def add(x, j, w):
                e.append(np.atleast_1d(x) * w)
                J.append(np.atleast_2d(j) * np.reshape(w, (-1, 1)))

            mujoco.mj_jacSubtreeCom(m, d, Jp, 0)
            add(d.subtree_com[0, :2] - com[k], Jp[:2], 12.0)
            hz = 0.5 * (d.xanchor[jh[0]] + d.xanchor[jh[1]])[2]
            jz = np.zeros(m.nv)
            for i in (0, 1):
                mujoco.mj_jac(m, d, Jp, None, d.xanchor[jh[i]], hb[i])
                jz += 0.5 * Jp[2]
            add(hz - T["hipz"][k], jz, 5.0)
            Rt = d.xmat[r.torso].reshape(3, 3)
            mujoco.mj_jacBody(m, d, None, Jr, r.torso)
            add(log3(Rt @ T["torso"][k].T), Jr, np.array([0.8, 2.0, 2.0]))
            for i, s in enumerate(b.feet):
                mujoco.mj_jacSite(m, d, Jp, Jr, s)
                on = T["firm"][k, i] * (T["pitch"][k, i] < D(3))
                add(d.site_xpos[s] - T["foot"][k, i], Jp, np.array([25, 25, 40.0]))
                Rs = d.site_xmat[s].reshape(3, 3) @ b.Rf[i].T
                Y = rotz(np.array(T["yaw"][k, i]))
                add(Y.T @ log3(Rs @ Rg[i].T), Y.T @ Jr, np.array([0.8 + 3.2 * on, 5.0, 2.5]))
            q = d.qpos[r.qa[:10]]
            je = np.zeros((10, m.nv))
            je[np.arange(10), b.leg_v] = 1
            add(q - ref, je, np.array([0.15, 0.15, 0.4, 0.15, 0.15] * 2))
            over = np.maximum(q - hi, 0) + np.minimum(q - lo, 0)
            add(over, je * (over != 0)[:, None], 20.0)
            if TOES_OUT:
                j = np.zeros((1, m.nv))
                j[0, b.leg_v[[0, 5]]] = 1, -1
                out = q[0] - q[5] - TOES_OUT - D(2)
                add(max(out, 0), j * (out > 0), 20.0)
            e_, J_ = np.concatenate(e), np.vstack(J)[:, dof]
            dx = -np.linalg.solve(J_.T @ J_ + 1e-5 * np.eye(16), J_.T @ e_)
            dv = np.zeros(m.nv)
            dv[dof] = np.clip(dx, -0.3, 0.3)
            mujoco.mj_integratePos(m, d.qpos, dv, 1.0)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        Q[k] = d.qpos
        err[k] = [np.linalg.norm(d.subtree_com[0, :2] - com[k])] + [np.linalg.norm(d.site_xpos[s] - T["foot"][k, i]) for i, s in enumerate(b.feet)]
    Q[:, r.qa[:10]] = smooth(Q[:, r.qa[:10]], DT, 0.03)
    Q[:, :7] = smooth(Q[:, :7], DT, 0.03)
    Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
    return Q, err


def contact_points(b, down, near=0.01):
    """corners of the soles, and which of them carry load: the lowest ones of a foot that is down"""
    c = b.corners()
    return c, (c[:, :, 2] < c[:, :, 2].min(1, keepdims=True) + near) & down[:, None]


def _hull_project(p, pts, margin):
    """nearest point to p inside the convex hull of pts (n,2), ``margin`` [m] from its edges where there is room"""
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c)
    from scipy.spatial import ConvexHull

    if len(pts) < 3 or s[-1] < 1e-3:
        v = vt[0]
        a = (pts - c) @ v
        return c + v * np.clip((p - c) @ v, a.min() + min(margin, np.ptp(a) / 2), a.max() - min(margin, np.ptp(a) / 2))
    eq = ConvexHull(pts).equations
    x = p.copy()
    for _ in range(40):
        g = eq[:, :2] @ x + eq[:, 2] + margin
        i = np.argmax(g)
        if g[i] < 1e-5:
            break
        x = x - eq[i, :2] * g[i]
    return x


def dynamics(b, t, Q, down, mu=0.7):
    """joint torques (14 policy joints, 2 sideways), what the floor cannot give at the torso (force N, moment N m), the
    pressure point the motion asks for, the contact corners per row, load per foot"""
    m, d, r = b.m, b.d, b.r
    dt, n = t[1] - t[0], len(t)
    V = np.zeros((n, m.nv))
    for k in range(n):
        a, c = max(0, k - 1), min(n - 1, k + 1)
        mujoco.mj_differentiatePos(m, V[k], (c - a) * dt, Q[a], Q[c])
    A = np.gradient(V, dt, axis=0)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
    tau, miss, zmp, load, hulls = np.zeros((n, 14 + len(SIDE))), np.zeros((n, 6)), np.zeros((n, 2)), np.zeros((n, 2)), []
    dirs = np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1.0]])
    W = np.array([1, 1, 1, 8, 8, 8.0])
    J = np.zeros((3, m.nv))
    for k in range(n):
        d.qpos[:], d.qvel[:], d.qacc[:] = Q[k], V[k], A[k]
        mujoco.mj_inverse(m, d)
        g = d.qfrc_inverse.copy()
        pts, on = contact_points(b, down[k])
        cols, own = [], []
        for i in (0, 1):
            for p in pts[i][on[i]]:
                mujoco.mj_jac(m, d, J, None, p, m.site_bodyid[b.feet[i]])
                for u in dirs:
                    cols.append(J.T @ u)
                    own.append((i, u[2]))
        C_ = np.array(cols).T
        f, _ = nnls(np.vstack([C_[:6] * W[:, None], 0.03 * np.eye(C_.shape[1])]), np.r_[g[:6] * W, np.zeros(C_.shape[1])])
        rest = g - C_ @ f
        miss[k] = rest[:6]
        tau[k] = np.r_[rest[r.va], rest[b.vs]]
        for x, (i, u) in zip(f, own):
            load[k, i] += x * u
        # pressure point: moment of the root wrench about the floor (free joint: force in world axes, torque in body axes)
        F = g[:3]
        M = d.xmat[r.torso].reshape(3, 3) @ g[3:6] + np.cross(d.qpos[:3], F)
        zmp[k] = np.array([-M[1], M[0]]) / max(F[2], 0.3 * G * b.m.body_subtreemass[1])
        hulls.append(pts[on][:, :2])
    return tau, V, miss, zmp, load, hulls


def shift(t, zmp, hulls, height, margin=0.012, w_pos=0.02, w_acc=2e-5, free=None):
    """how to move the centre of mass [m, (n,2)] so that the pressure point lies inside the contact corners: the inverted
    pendulum, zmp' = zmp + s - h/g s''; small moves and soft accelerations are preferred"""
    n, dt = len(t), t[1] - t[0]
    a = height / G / dt**2
    s = np.zeros((n, 2))
    # M s = s - h/g s''; normal matrix, 5 bands
    M = np.diag(np.full(n, 1 + 2 * a)) + np.diag(np.full(n - 1, -a), 1) + np.diag(np.full(n - 1, -a), -1)
    L = (np.diag(np.full(n, -2.0)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / dt**2
    hold = np.zeros(n)
    hold[:3] = hold[-3:] = 1e3
    H = M.T @ M + w_pos * np.eye(n) + w_acc * L.T @ L + np.diag(hold)
    ab = np.zeros((3, n))
    for j in range(3):
        ab[2 - j, j:] = np.diag(H, j)
    for _ in range(150):
        z = zmp + M @ s
        p = np.array([_hull_project(z[k], hulls[k], margin) for k in range(n)])
        s = solveh_banded(ab, M.T @ (p - zmp))
    z = zmp + M @ s
    out = np.array([np.linalg.norm(z[k] - _hull_project(z[k], hulls[k], 0.0)) for k in range(n)])
    return s, out


def build(csv, g1, t0, t1, rounds=3, log=print):
    b = MocapBody()
    T = targets(b, csv, g1, t0, t1)
    t = T["t"]
    com0 = b.com0
    com = com0 + T["sway"]
    # over the middle of the soles for the dance
    com[:, 0] += T["w"] * (b.mid[0] - com0[0])
    for n in range(rounds + 1):
        Q, err = solve(b, T, com)
        if n == 0 and not rc.V2:
            arm = clear_arms(b, T, Q)
            log(f"shoulders turned away by at most {np.degrees(np.abs(arm - T['arm']).max()):.0f} deg")
            T["arm"] = arm
        D_ = dynamics(b, t, Q, T["down"])
        s, out = shift(t, D_[3], D_[5], COM_Z)
        now = np.array([np.linalg.norm(z - _hull_project(z, h, 0.0)) for z, h in zip(D_[3], D_[5])])
        log(f"round {n}: pressure point outside {1000 * now.mean():.1f} mm mean {1000 * now.max():.0f} max; com err {1000 * err[:, 0].mean():.1f}, "
            f"feet {1000 * err[:, 1:].mean():.1f} / {1000 * err[:, 1:].max():.0f} mm; after the shift {1000 * out.mean():.1f} / {1000 * out.max():.0f}, "
            f"shift max {1000 * np.abs(s).max():.0f} mm")  # fmt: skip
        if n < rounds:
            com = smooth(com + s, DT, 0.02)
    return b, T, Q, err, D_


def limits(n):
    """peak and continuous torque of a joint [N m]"""
    if rc.V2:
        mot, g, *_, peak = rc.qdd_v2.joint(n)[:5]
        return peak, {"rs00": 5, "rs02": 6, "rs06": 11, "el05": 1.8}[mot] * g
    return (11.0, 5.0) if re.search("hip|knee", n) else (rc.ANKLE_PEAK, 1.0)


def report(b, T, Q, D_):
    tau, V, miss, zmp, load, _ = D_
    r, t = b.r, T["t"]
    names = list(r.names) + list(SIDE)
    qa, va = np.r_[r.qa, b.qs], np.r_[r.va, b.vs]
    for j, n in enumerate(names):
        peak, rate = limits(n)
        rng = b.m.joint(n).range
        q = np.degrees(Q[:, qa[j]])
        print(f"{n:17s} {q.min():6.1f}..{q.max():6.1f} deg ({math.degrees(rng[0]):.0f}..{math.degrees(rng[1]):.0f})  {np.abs(V[:, va[j]]).max():5.2f} rad/s  "
              f"{np.abs(tau[:, j]).max():5.1f} Nm of {peak:.0f}  rms {np.sqrt((tau[:, j] ** 2).mean()):4.1f} (rated {rate:.1f})")  # fmt: skip
    print(f"missing force {np.linalg.norm(miss[:, :3], axis=1).mean():.1f} N mean, moment {np.linalg.norm(miss[:, 3:], axis=1).mean():.2f} Nm mean {np.abs(miss[:, 3:]).max():.1f} max")
    up = ~T["down"]
    print(f"one foot up {100 * (up.sum(1) == 1).mean():.0f} %, both {100 * up.all(1).mean():.0f} %, steps {[len(runs(up[:, i])) for i in (0, 1)]}, lift {1000 * T['foot'][:, :, 2].max(0).round(3)} mm")


def clearance(b, t, Q, step=3):
    """smallest distances [mm] between parts that are not neighbours (arms, legs, head), and when"""
    m, d = b.m, b.d
    g = {i: m.body(m.geom_bodyid[i]).name for i in range(m.ngeom) if (m.geom_contype[i] or m.geom_conaffinity[i]) and m.geom_bodyid[i]}
    arm = {i: n[0] for i, n in g.items() if n.endswith(("forearm", "upper_arm"))}
    pairs = [(i, j) for i in arm for j in g if j not in arm and g[i].endswith("forearm")]
    pairs += [(i, j) for i in arm for j in arm if arm[i] == "l" and arm[j] == "r"]
    pairs += [(i, j) for i in g for j in g if i not in arm and j not in arm and g[i].startswith("l_") and g[j].startswith("r_")]
    best = {}
    for k in range(0, len(t), step):
        d.qpos[:] = Q[k]
        mujoco.mj_kinematics(m, d)
        for i, j in pairs:
            if np.linalg.norm(d.geom_xpos[i] - d.geom_xpos[j]) > m.geom_rbound[i] + m.geom_rbound[j] + 0.03:
                continue
            x = mujoco.mj_geomDistance(m, d, i, j, 0.1, None)
            if x <= 0:  # sometimes a false 0 between meshes 50 mm apart: once more, a little moved
                keep = d.geom_xpos[i].copy()
                d.geom_xpos[i] += 1e-4
                x = mujoco.mj_geomDistance(m, d, i, j, 0.1, None)
                d.geom_xpos[i] = keep
            if x < best.get((g[i], g[j]), (0.1, 0))[0]:
                best[g[i], g[j]] = (x, t[k])
    return sorted((round(1000 * x, 1), n, round(s, 2)) for n, (x, s) in best.items())[:8]


def export(b, T, Q, tau, name, source) -> Path:
    """The motion of the skill, rows every 10 ms: skills/<name>.npz (tasks/qdd_biped_track.py reads it and writes the
    table of the controller from it). Both ends are the standing pose at rest without feed-forward."""
    from scipy.interpolate import CubicSpline

    from mjlab_microduck.robot import qdd_v2

    r, t = b.r, T["t"]
    n = int(round(t[-1] / K.DT_TABLE))
    tt = np.arange(n + 1) * K.DT_TABLE
    tt[-1] = t[-1]
    names = list(r.names) + list(SIDE)
    stand = np.r_[b.stand, SIDE_HOME]
    on = np.clip(np.minimum(tt, t[-1] - tt) / 0.4, 0, 1)
    on = (on * on * (3 - 2 * on))[:, None]
    q = CubicSpline(t, np.hstack([Q[:, r.qa], Q[:, b.qs]]))(tt)
    lim = np.array([b.m.joint(j).range for j in names])
    q = stand + on * (np.clip(q, lim[:, 0] + D(2), lim[:, 1] - D(2)) - stand)
    dq = np.gradient(q, K.DT_TABLE, axis=0)
    dq[0] = dq[-1] = 0
    peak = np.array([limits(j)[0] for j in names])
    ff = CubicSpline(t, smooth(tau, DT, 0.02))(tt)
    ff = on * np.clip(ff, -0.8 * peak, 0.8 * peak)
    ff[:, 10:] = 0  # the arms: none, as the controller's other skills
    root = CubicSpline(t, Q[:, :7])(tt)
    root[:, :2] -= root[0, :2]
    root[:, 3:] /= np.linalg.norm(root[:, 3:], axis=1, keepdims=True)
    down = T["down"][np.clip(np.round(tt / DT).astype(int), 0, len(t) - 1)]
    f = qdd_v2.DIR / "skills" / f"{name}.npz"
    np.savez_compressed(f, dt=K.DT_TABLE, joint_names=names, q=q.astype("f4"), dq=dq.astype("f4"), tau=ff.astype("f4"),
                        root=root.astype("f4"), down=down, source=source)  # fmt: skip
    return f


SOURCE = "ChingMu MotionDecode (samples/5.Dance, %s, %.1f - %.1f s), research / personal study / prototypes only, no selling"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--g1", required=True, help="G1 model (mode_13_15) the recording is in")
    p.add_argument("--from", dest="t0", type=float, default=45.7)
    p.add_argument("--to", dest="t1", type=float, default=57.9)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--npz")
    p.add_argument("--export", help="name of the skill: writes skills/<name>.npz")
    a = p.parse_args()
    b, T, Q, err, D_ = build(a.csv, a.g1, a.t0, a.t1, a.rounds)
    report(b, T, Q, D_)
    print("closest [mm]:", *clearance(b, T["t"], Q), sep="\n  ")
    if a.npz:
        np.savez(a.npz, Q=Q, tau=D_[0], miss=D_[2], zmp=D_[3], load=D_[4], **T)
    if a.export:
        print("wrote", export(b, T, Q, D_[0], a.export, SOURCE % (Path(a.csv).stem, a.t0, a.t1)))
