"""The dance of mochi v2.0: the choreography as beats, then the feed-forward table of the skill
(mochi-skill-reference-1, tasks/qdd_skill.py): skills/dance_ref.json + dance.json + dance_arms.json.

Both soles stay flat on the floor; the torso bounces, leans, twists and bows over them and the arms do the rest.
Per row: the torso pose of the choreography, the legs by inverse kinematics (soles fixed, the centre of mass
held over them), the torques by inverse dynamics with the floor forces shared between the feet.

  QDD_ROBOT=v2 python scripts/qdd_v2_dance.py check            # numbers: torque, speed, ZMP, joint ranges
  QDD_ROBOT=v2 python scripts/qdd_v2_dance.py play --npz x.npz # the table alone in MuJoCo (delay, torque limits)
  QDD_ROBOT=v2 python scripts/qdd_v2_dance.py export
"""

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent / "qdd_getup_search"))
import real_cem as C  # noqa: E402

NAME = "dance"
BEAT = 0.5  # s (120 per minute)
T0 = 0.6  # s before the first beat (the controller fades the walking pose out over 0.4 s)
N_BEATS = 24
DURATION = T0 + N_BEATS * BEAT + 0.4
SETTLE = 2.0  # stands this long in the training too (robo L222)
DT_TABLE = 0.01
DT_SIM = 0.002
SH0, EL0 = 0.15, 1.0  # the walking arm pose (qdd_biped_arms.ARM_WALK_*)
D = math.radians

# The torso, as keys at beats: (beat, value); smoothstep between them. down [m], the angles [deg]:
# pitch + = bow, roll + = left side up, yaw + = to the left.
BOUNCE = [  # (first beat, last beat, depth m): down on every beat, up between them
    (0, 4, 0.035),
    (4, 12, 0.03),
    (12, 16, 0.05),
]
DOWN = [(0, 0), (16, 0), (17.5, 0.13), (18, 0.13), (19.5, -0.012), (20, -0.012), (20.5, 0.0), (24, 0)]
ROLL = [(0, 0), (1, 6), (2, -6), (3, 6), (4, 0), (24, 0)]
PITCH = [(0, 0), (12, 0), (13, 6), (15, 6), (16, 0), (17.5, 14), (18, 14), (19.5, -3), (20, 0), (21.5, 27), (22.5, 27), (24, 0)]
YAW = [(0, 0), (4, 0), (5, 20), (6, 20), (7, -20), (8, -20), (9, 20), (10, 20), (11, -20), (12, 0), (24, 0)]
# The arms (shoulder deg: - = forward / up, elbow deg: + = bent): (beat, left sh, left el, right sh, right el)
S, E = math.degrees(SH0), math.degrees(EL0)
ARMS = [
    (0, S, E, S, E),
    (1, -50, 85, 25, 70),  # groove: swing in turn
    (2, 25, 70, -50, 85),
    (3, -50, 85, 25, 70),
    (4, S, E, S, E),
    (5, 25, 95, -155, 8),  # point to the ceiling, turn to that side
    (6, 25, 95, -155, 8),
    (7, -155, 8, 25, 95),
    (8, -155, 8, 25, 95),
    (9, 25, 95, -155, 8),
    (10, 25, 95, -155, 8),
    (11, -155, 8, 25, 95),
    (12, -130, 80, -130, 80),
    (12.5, -150, 15, -150, 15),  # raise the roof
    (13, -130, 80, -130, 80),
    (13.5, -150, 15, -150, 15),
    (14, -130, 80, -130, 80),
    (14.5, -150, 15, -150, 15),
    (15, -130, 80, -130, 80),
    (15.5, -150, 15, -150, 15),
    (17.5, 20, 40, 20, 40),  # down ...
    (18, 20, 40, 20, 40),
    (19.5, -165, 5, -165, 5),  # ... and up
    (20, -165, 5, -165, 5),
    (21.5, 22, 10, 22, 10),  # bow
    (22.5, 22, 10, 22, 10),
    (24, S, E, S, E),
]  # fmt: skip


def keys(ks, t):
    """smoothstep from key to key at times t (beats -> s)"""
    from mjlab_microduck.tasks.mdp import smoothstep_keys

    return smoothstep_keys([(T0 + b * BEAT, v) for b, v in ks], t)[0]


def choreography(t):
    """down [m], pitch, roll, yaw [rad], arms [rad, (n, 4)] at times t"""
    b = (t - T0) / BEAT
    down = keys(DOWN, t)
    for b0, b1, depth in BOUNCE:
        on = np.clip((b - b0) / 0.5, 0, 1) * np.clip((b1 - b) / 0.5, 0, 1)
        on = on * on * (3 - 2 * on)
        down = down + on * depth * 0.5 * (1 + np.cos(2 * math.pi * b))
    arms = np.stack([keys([(a[0], a[1 + k]) for a in ARMS], t) for k in range(4)], axis=1)
    return down, D(1) * keys(PITCH, t), D(1) * keys(ROLL, t), D(1) * keys(YAW, t), D(1) * arms


def smooth(x, t, s=0.03):
    """gaussian over s seconds: no jumps of the acceleration where two keys meet"""
    dt = t[1] - t[0]
    k = np.arange(-int(4 * s / dt), int(4 * s / dt) + 1) * dt
    w = np.exp(-0.5 * (k / s) ** 2)
    pad = len(k) // 2
    y = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda c: np.convolve(c, w / w.sum(), "valid"), 0, y)


class Body:
    def __init__(self, mjcf=""):
        self.r = r = C.Robot(mjcf)
        self.m, self.d = r.m, mujoco.MjData(r.m)
        self.feet = [self.m.site(f"{s}_foot_site").id for s in "lr"]
        self.stand = r.stand.copy()
        self.stand[10:] = [SH0, EL0, SH0, EL0]
        d = self.d
        d.qpos[3] = 1
        d.qpos[r.qa] = self.stand
        mujoco.mj_forward(self.m, d)
        self.z0 = -d.site_xpos[self.feet, 2].mean()
        self.foot0 = d.site_xpos[self.feet] + [0, 0, self.z0]
        self.Rf = [d.site_xmat[i].reshape(3, 3).copy() for i in self.feet]
        self.mid = self.foot0[:, :2].mean(0)
        self.com0 = d.subtree_com[0, :2].copy()

    def solve(self, down, pitch, roll, yaw, arms, com_x, x0):
        """root x, y + legs for soles flat in place and the CoM at com_x; x0 = last answer (12,)"""
        r, m, d = self.r, self.m, self.d
        q4 = np.zeros(4)
        R = np.zeros(9)
        mujoco.mju_euler2Quat(q4, [yaw, pitch, -0.0], "ZYX")  # yaw, then pitch, then roll
        q2 = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q2, np.array([1.0, 0, 0]), roll)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q4, q2)

        def f(x):
            d.qpos[:3] = [x[0], x[1], self.z0 - down]
            d.qpos[3:7] = out
            d.qpos[r.qa[:10]] = x[2:]
            d.qpos[r.qa[10:]] = arms
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e = [(d.subtree_com[0, :2] - [self.mid[0] + com_x, self.mid[1]]) * 10]
            for k, i in enumerate(self.feet):
                mujoco.mju_copy(R, d.site_xmat[i])
                Re = R.reshape(3, 3) @ self.Rf[k].T
                w = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
                e += [(d.site_xpos[i] - self.foot0[k]) * 30, w * [3, 6, 3]]
            return np.concatenate(e)

        s = least_squares(f, x0, method="lm", xtol=1e-9, ftol=1e-9)
        return s.x, f(s.x), d.qpos.copy()


def build(com_gain=1.0):
    b = Body()
    r = b.r
    t = np.arange(int(round(DURATION / DT_TABLE)) + 1) * DT_TABLE
    down, pitch, roll, yaw, arms = (smooth(c, t) for c in choreography(t))
    arms = np.clip(arms, r.lo[10:] + 0.03, r.hi[10:] - 0.03)
    c0 = b.com0[0] - b.mid[0]
    # the centre of mass moves from where it stands to the middle of the soles for the dance
    com_x = c0 * (1 - keys([(-0.8, 0), (0.5, 1), (22.5, 1), (24, 0)], t))
    Q = np.zeros((len(t), r.m.nq))
    err = np.zeros(len(t))
    x = np.r_[0.0, 0.0, b.stand[:10]]
    for k in range(len(t)):
        x, e, Q[k] = b.solve(down[k], pitch[k], roll[k], yaw[k], arms[k], com_x[k], x)
        err[k] = np.abs(np.r_[e[2:5] / 30, e[8:11] / 30]).max()
    return b, t, Q, err, yaw


def dynamics(b, t, Q):
    """joint torques and the foot wrenches of the motion; the pressure point per foot [m from the site]"""
    m, d, r = b.m, b.d, b.r
    dt = t[1] - t[0]
    n = len(t)
    V = np.zeros((n, m.nv))
    for k in range(n):
        a, c = max(0, k - 1), min(n - 1, k + 1)
        mujoco.mj_differentiatePos(m, V[k], (c - a) * dt, Q[a], Q[c])
    A = np.gradient(V, dt, axis=0)
    tau = np.zeros((n, len(r.qa)))
    cop = np.zeros((n, 2, 2))
    fz = np.zeros((n, 2))
    zmp = np.zeros((n, 2))
    wgt = np.diag(1 / np.array([1, 1, 2, 0.05, 0.1, 0.05] * 2) ** 2)  # cheap: fz; dear: moments
    flag = m.opt.disableflags
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
    for k in range(n):
        d.qpos[:], d.qvel[:], d.qacc[:] = Q[k], V[k], A[k]
        mujoco.mj_inverse(m, d)
        g = d.qfrc_inverse.copy()
        J = np.zeros((12, m.nv))
        for i, s in enumerate(b.feet):
            mujoco.mj_jacSite(m, d, J[6 * i : 6 * i + 3], J[6 * i + 3 : 6 * i + 6], s)
        G = J[:, :6].T
        W = np.linalg.inv(wgt)
        f = W @ G.T @ np.linalg.solve(G @ W @ G.T, g[:6])
        tau[k] = (g - J.T @ f)[r.va]
        p = np.zeros(2)
        for i in (0, 1):
            F, M = f[6 * i : 6 * i + 3], f[6 * i + 3 : 6 * i + 6]
            cop[k, i] = [-M[1] / F[2], M[0] / F[2]]
            fz[k, i] = F[2]
            p += F[2] * (d.site_xpos[b.feet[i], :2] + cop[k, i])
        zmp[k] = p / fz[k].sum() - b.mid
    m.opt.disableflags = flag
    return tau, V[:, r.va], fz, zmp


def play(b, t, Q, tau, flex=400.0, delay=0.008, volt=43.0, mass=0.0, fric=0.8, T=None, video=None):
    """The table alone (no policy) on the simulated robot; returns the rows (t, qpos, torque, target)."""
    r, m = b.r, b.m
    m.opt.timestep = DT_SIM
    d = mujoco.MjData(m)
    d.qpos[:] = Q[0]
    d.qpos[2] += 0.002
    sole = [m.geom(f"{s}_foot_collision").id for s in "lr"]
    m.geom_friction[sole, 0] = fric
    m0 = m.body_mass[r.torso]
    m.body_mass[r.torso] += mass
    gain = 1 / (1 + r.kp / np.where(r.ankle, 0.5 * flex, flex))
    q_t, dq_t = Q[:, r.qa], np.gradient(Q[:, r.qa], t[1] - t[0], axis=0)
    ff = tau.copy()
    ff[:, 10:] = 0  # the controller has no torque feed-forward for the arms
    lag = int(round(delay / DT_SIM))
    out = []
    for i in range(int((T or t[-1] + SETTLE + 2) / DT_SIM)):
        s = max(0, i - lag) * DT_SIM
        tg, dtg, f = (np.array([np.interp(s, t, a[:, j]) for j in range(14)]) for a in (q_t, dq_t, ff))
        q, w = d.qpos[r.qa], d.qvel[r.va]
        raw = gain * (r.kp * (tg - q) + r.kd * (dtg - w) + f)
        u = np.clip(raw, -r.eff, r.eff)
        av = r.limit(w, volt)
        u = np.where(u * w > 0, np.clip(u, -av, av), u)
        d.qfrc_applied[r.va] = u
        mujoco.mj_step(m, d)
        out.append((i * DT_SIM, d.qpos.copy(), u, tg))
        if d.xmat[r.torso, 8] < 0.5:
            break
    m.body_mass[r.torso] = m0
    return out


def report(b, t, Q, err, tau, V, fz, zmp):
    from mjlab_microduck.robot import qdd_v2

    r = b.r
    print(f"{len(t)} rows, {t[-1]:.1f} s, soles off by at most {1000 * err.max():.1f} mm")
    rated = {"rs00": 5, "rs02": 6, "rs06": 11, "el05": 1.8}
    for j, n in enumerate(r.names):
        mot, g = qdd_v2.joint(n)[:2]
        q = np.degrees(Q[:, r.qa[j]])
        print(
            f"{n:17s} {q.min():7.1f}..{q.max():6.1f} deg (range {math.degrees(r.lo[j]):.0f}..{math.degrees(r.hi[j]):.0f})"
            f"  {np.abs(V[:, j]).max():5.2f} rad/s  {np.abs(tau[:, j]).max():5.1f} Nm of {r.eff[j]:.0f}"
            f"  rms {np.sqrt((tau[:, j] ** 2).mean()):4.1f} (rated {rated[mot] * g:.1f})"
        )
    i = (t > T0) & (t < t[-1] - 0.1)
    print(f"zmp x {100 * zmp[i, 0].min():.1f}..{100 * zmp[i, 0].max():.1f} cm (soles +-8.8), y {100 * zmp[i, 1].min():.1f}.."
          f"{100 * zmp[i, 1].max():.1f}; load per foot {fz.min():.0f}..{fz.max():.0f} N")  # fmt: skip


def export(b, t, Q, tau) -> None:
    from mjlab_microduck.robot import qdd_v2
    from mjlab_microduck.robot import qdd_biped_constants as rc

    legs = b.r.qa[:10]
    stand = b.stand[:10]
    on = np.clip(t / 0.4, 0, 1) * np.clip((t[-1] - t) / 0.4, 0, 1)
    on = (on * on * (3 - 2 * on))[:, None]  # both ends: the standing pose at rest, no torque
    q = stand + on * (Q[:, legs] - stand)
    dq = np.gradient(q, DT_TABLE, axis=0)
    dq[0] = dq[-1] = 0.0
    rs = np.interp(t, [0, 0.1, 0.4], [0.1, 0.1, 1.0])
    rnd = lambda a_, k: np.round(a_, k).tolist()  # noqa: E731
    skills = qdd_v2.DIR / "skills"
    out = dict(
        format="mochi-skill-reference-1",
        description="Feed-forward of the v2.0 dance, written by scripts/qdd_v2_dance.py. Fields as skills/hop_ref.json.",
        dt=DT_TABLE, joint_order=list(rc.QDD_JOINT_NAMES), n_rows=len(t),
        q=rnd(q, 5), dq=rnd(dq, 4), tau_ff=rnd(on * tau[:, :10], 3), residual_scale=rnd(rs, 3),
    )  # fmt: skip
    (skills / f"{NAME}_ref.json").write_text(json.dumps(out) + "\n")
    at = lambda s: q[int(round(s / DT_TABLE))]  # noqa: E731
    beats = (1, 2, 5, 7, 11, 13, 15, 18, 20, 22)
    spec = dict(
        schema_version=2, name=NAME,
        description="v2.0 の踊り（13 秒、1 分に 120 拍、両足は床に付けたまま）: 拍に合わせて腕を振る、体をひねって天井を指す、"
        "両手を上げてひじを曲げ伸ばす、しゃがんで伸び上がる、お辞儀。元の動きは scripts/qdd_v2_dance.py。方策はその補正だけを学ぶ。",
        duration_s=round(float(t[-1]), 3), settle_s=SETTLE, interpolation="pchip", policy_rate_hz=50, support="both_feet",
        reference_table=f"{NAME}_ref.json",
        keyframes=[dict(t=0.0, note="standing")]
        + [
            dict(t=round(T0 + k * BEAT, 3), joints_deg={n: round(math.degrees(v), 1) for n, v in zip(rc.QDD_JOINT_NAMES, at(T0 + k * BEAT))})
            for k in beats
        ]
        + [dict(t=round(float(t[-1]), 3), note="standing again")],
        reward_weights=dict(
            joint_tracking=3.0, torso_orientation=2.0, torso_height=1.0, balance=1.0, feet_contact=2.0, final_stand=2.0,
            joint_torques=5.0e-5, foot_slip=3.0,
        ),
    )  # fmt: skip
    (skills / f"{NAME}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
    names = ("l_shoulder_pitch", "l_elbow", "r_shoulder_pitch", "r_elbow")
    keys_ = {n: [[round(T0 + a[0] * BEAT, 3), round(D(a[1 + k]), 4)] for a in ARMS] for k, n in enumerate(names)}
    (skills / f"{NAME}_arms.json").write_text(json.dumps(dict(keys=keys_)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("check", "play", "export"))
    p.add_argument("--npz")
    a = p.parse_args()
    b, t, Q, err, yaw = build()
    tau, V, fz, zmp = dynamics(b, t, Q)
    report(b, t, Q, err, tau, V, fz, zmp)
    if a.what == "play":
        for kw in ({}, dict(flex=210.0, delay=0.012), dict(mass=0.5, fric=0.5), dict(volt=40.0, mass=-0.4)):
            o = play(b, t, Q, tau, **kw)
            up = np.array([1 - 2 * (q[4] ** 2 + q[5] ** 2) for _, q, _, _ in o])
            print(kw, f"{'stands' if up[-1] > 0.97 else 'FELL'} {o[-1][0]:.1f} s, tilt max {math.degrees(math.acos(up.min())):.0f}")
            if not kw and a.npz:
                np.savez(a.npz, t=[x[0] for x in o], qpos=[x[1] for x in o], ref=Q, t_ref=t)
    if a.what == "export":
        export(b, t, Q, tau)
