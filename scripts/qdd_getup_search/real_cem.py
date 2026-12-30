"""CPU keyframe search (CEM) for the get-up of the assembled QDD biped with arms (2026-12-28).

Same idea as gpu_cem.py (joint keys ramped one after the other from wherever the fall left the
joints), but on the robot of tasks/qdd_biped_real.py: kd 0.6 / 0.2 / 0.1, arm kp 10, measured
rotor inertia, shoulders not beyond -1.4 rad forward, 6 ms command + 2 ms state delay, leg flex
in series with the PD, and the GIM6010-8 / GIM3510-8 torque-speed envelopes. The old motion
(getup_demo_traj_arms.npz, a fast kip from the back) stands from 0 of 32 falls there; its roll
needs the arms at -3.3 rad. Goals:

  stand  from lying on the front: hands and knees, hands and feet, squat, stand (left-right
         symmetric: 6 values per key)
  roll   from lying on the back onto the front (12 values per key)
  lunge  as stand, but left and right on their own (12 values per key): one foot after the other

Every candidate is scored on --ns falls with friction 0.6-1.2, flex 80-400 Nm/rad, kp +-8 %,
20-24 V and 0-0.15 kg more on each shank. v2.0 (QDD_ROBOT=v2): its own ranges and build_spread().

  uv run python scripts/qdd_getup_search/real_cem.py stand --init KEYS.npz --out logs/getup_real/stand.npz
  uv run python scripts/qdd_getup_search/real_cem.py roll --init KEYS.npz --out logs/getup_real/roll.npz
  ... --eval                  success count of --init over 48 random falls
  ... --mjcf train scene_arms.xml   half of the falls on the robo repo's model (its collision
                              shapes differ: a roll found on one model alone did 5 of 24 on the other)

A result (best = keys [+ durations], nk) goes to export_real_ref.py. ~7 s per iteration on 4 cores.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import mjlab_microduck.tasks  # noqa: F401  (first: registers the tasks once)
import mujoco
import numpy as np

DT = 0.002
PREP_S, HOLD_S = 1.0, 1.5
MIN_DUR_S = float(os.environ.get("MIN_DUR_S", "0.06"))
COMMAND_DELAY_STEPS = 3  # command: 6 ms
# v2.0: the push-off with the arms needs all of the EduLite 05 (6 Nm): below about 42 V no motion was found,
# so the search and the training (GETUP_V_RANGE_V2) are for a battery that is at least half full.
V2_VOLT = (42.0, 49.0)
V2_STRENGTH = (0.88, 1.05)  # of the motor curves
ARM_PAST_OK = 0.12  # rad beyond the arms' lower limits (weight on the hands pushes them there)
SYM = [1, 2, 3, 4, 10, 11]  # hip roll, hip pitch, knee, ankle, shoulder, elbow (left)
RIGHT = [6, 7, 8, 9, 12, 13]
V2 = os.environ.get("QDD_ROBOT") == "v2"
if V2:  # joint order pitch, roll, yaw, knee, ankle
    SYM, RIGHT = [1, 0, 3, 4, 10, 11], [6, 5, 8, 9, 12, 13]
ROLL_END = np.array([0, 0, 0, 0.2, 0] * 2 + [0, 0.3, 0, 0.3])  # lying straight, arms along the body


class Robot:
    def __init__(self, mjcf: str = ""):
        from mjlab_microduck.robot import qdd_biped_constants as rc
        from mjlab_microduck.tasks import qdd_biped_real as R

        self.names = list(rc.QDD_ARMS_JOINT_NAMES)
        if mjcf:
            m = mujoco.MjModel.from_xml_path(mjcf)
            for n in rc.QDD_ARM_JOINT_NAMES:
                m.joint(n).range[0] = R.ARM_FREE_RANGE[n[2:]]
        else:
            spec = R._real_spec(rc.get_qdd_biped_getup_arms_spec, 0.0, free_arms=True)
            spec.worldbody.add_geom(
                name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], friction=[1, 0.005, 0.0001]
            )
            m = spec.compile()
        m.opt.timestep = DT
        self.m = m
        self.qa = np.array([m.joint(n).qposadr[0] for n in self.names])
        self.va = np.array([m.joint(n).dofadr[0] for n in self.names])
        small = np.array([n.endswith(("ankle_pitch", "shoulder_pitch", "elbow")) for n in self.names])
        arm = np.array([n in rc.QDD_ARM_JOINT_NAMES for n in self.names])
        yaw_roll = np.array([n.endswith(("hip_yaw", "hip_roll")) for n in self.names])
        self.small, self.ankle = small, small & ~arm
        m.dof_armature[self.va] = np.where(small, R.ARMATURE_3510, R.ARMATURE_6010)
        self.kp = np.where(arm, R.ARM_KP, np.where(small, 20.0, np.where(yaw_roll, 30.0, 40.0)))
        self.kd = np.where(arm, R.ARM_KD, np.where(small, R.ANKLE_KD, R.LEG_KD))
        self.eff = np.where(small, rc.ARM_PEAK, 11.0).astype(float)
        lo, hi = np.array([m.joint(n).range for n in self.names]).T
        lo, hi = lo.copy(), hi.copy()
        for k, n in enumerate(self.names):
            if n == "l_hip_roll":
                hi[k] = min(hi[k], R.HIP_ROLL_OUT)
            if n == "r_hip_roll":
                lo[k] = max(lo[k], -R.HIP_ROLL_OUT)
            if arm[k]:
                lo[k] = 0.0 if n.endswith("elbow") else R.SHOULDER_FORWARD
        self.lo, self.hi = lo, hi
        self.arm = arm
        if rc.V2:
            self._v2(rc.qdd_v2, m)
            return
        c = math.radians(rc.CROUCH_KNEE_DEG)
        self.stand = np.array([0, 0, -c / 2, c, -c / 2] * 2 + [0] * 4, float)
        self.knee_max = rc.knee_max
        self.stand_z = rc.STAND_BASE_Z
        self.torso = m.body(rc.TORSO_BODY).id
        self.feet = [m.body(n).id for n in ("l_foot", "r_foot")]
        self.shanks = [m.body(n).id for n in ("l_shank", "r_shank")]
        # GIM6010-8 motoring torque against speed, at 20 .. 24 V
        import torch

        from mjlab_microduck.actuator.qdd_motor import gim6010_motoring_limit

        self.w = np.linspace(0, 60, 241)
        self.vs = np.linspace(20, 24, 5)
        w = torch.tensor(self.w, dtype=torch.float32)[None]
        self.tau6010 = [gim6010_motoring_limit(w, torch.tensor([[float(v)]]))[0].numpy() for v in self.vs]

    def _v2(self, v2, m) -> None:
        """mochi v2.0: gains, peaks and torque-speed curves of robot/qdd_v2.py; ankle flex as v1.1."""
        from mjlab_microduck.robot import qdd_biped_constants as rc

        J = [v2.joint(n) for n in self.names]
        self.kp, self.kd, self.eff = (np.array([j[i] for j in J]) for i in (2, 3, 4))
        spec = R_arm_ranges(m, self.names)
        self.lo[self.arm], self.hi[self.arm] = spec[0][self.arm], spec[1][self.arm]
        c = math.radians(rc.CROUCH_KNEE_DEG)
        self.stand = np.array([-c / 2, 0, 0, c, -c / 2] * 2 + [0] * 4, float)
        self.knee_max, self.stand_z = rc.knee_max, rc.STAND_BASE_Z
        self.torso = m.body(rc.TORSO_BODY).id
        self.feet = [m.body(n).id for n in ("l_foot", "r_foot")]
        self.shanks = [m.body(n).id for n in ("l_shank", "r_shank")]
        self.hands = [i for i in range(m.ngeom) if "arm_" in m.geom(i).name]
        curves = {k: (np.r_[0, c["rpm"]] * 2 * math.pi / 60, np.r_[c["nm"][0], c["nm"]]) for k, c in v2.MOTORS.items()}
        # [volt, joint, speed / 0.1 rad/s]: the loss of no-load speed moves the curve
        w = np.arange(700) * 0.1
        self.volts = np.arange(36.0, 51.0)
        self.table = np.array(
            [[j[1] * np.interp(w * j[1] + c[0][-1] * (1 - v / 48.0), *c) for j in J for c in (curves[j[0]],)] for v in self.volts]
        )
        self.rows = np.arange(len(J))

    def limit(self, w_now, volt):
        """motoring torque [Nm] available at the joints"""
        k = np.minimum((np.abs(w_now) * 10).astype(int), 699)
        return self.table[int(round(volt - self.volts[0])), self.rows, k]

    def torque(self, tgt, q, dq, kp, kd, w_now, volt):
        if hasattr(self, "table"):
            eff = self.eff * self.strength
            tau = np.clip(kp * (tgt - q) - kd * dq, -eff, eff)
            av = self.limit(w_now, volt) * self.strength
            return np.where(tau * w_now > 0, np.clip(tau, -av, av), tau)
        tau = np.clip(kp * (tgt - q) - kd * dq, -self.eff, self.eff)
        aw = np.abs(w_now)
        big = np.interp(aw, self.w, self.tau6010[int(np.argmin(np.abs(self.vs - volt)))])
        av = np.where(self.small, 6.28 * np.maximum(0.0, 1.0 - aw / (42.4 * volt / 24.0)), big)
        av = np.minimum(av, self.eff)
        return np.where(tau * w_now > 0, np.clip(tau, -av, av), tau)


def R_arm_ranges(m, names) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.array([m.joint(n).range for n in names]).T
    lo = np.where([n.endswith("elbow") for n in names], np.maximum(lo, 0.0), lo)
    return lo, hi


G: dict = {}


def _init(*mjcfs: str) -> None:
    """Loads the models ("" or "train": the training one); rollout() uses the first."""
    G["all"] = [Robot("" if p == "train" else p) for p in mjcfs]
    G["r"] = G["all"][0]


def _rollout_on(job):
    G["r"] = G["all"][job[0]]
    return rollout(job[1])[:2]


def unpack(r: Robot, x: np.ndarray, nk: int, goal: str) -> tuple[np.ndarray, np.ndarray]:
    """(nk + 1 keys x 14 joints, nk durations): the last key is the goal's end pose."""
    q = np.zeros((nk, 14))
    if goal == "stand":
        k = x[: nk * 6].reshape(nk, 6)
        q[:, SYM] = k
        q[:, RIGHT] = k * np.array([-1, 1, 1, 1, 1, 1])
        end = r.stand
    else:
        k = x[: nk * 12].reshape(nk, 12)
        q[:, SYM], q[:, RIGHT] = k[:, :6], k[:, 6:]
        end = r.stand if goal == "lunge" else ROLL_END
    q = np.clip(q, r.lo, r.hi)
    for row in q:
        for h in (3, 8):
            row[h] = min(row[h], r.knee_max(row[h - 1]))
    return np.r_[q, end[None]], np.clip(x[-nk:], MIN_DUR_S, 1.8 if V2 else 1.5)


def reference(keys, durs, q0, t):
    if t < PREP_S:
        return q0 + t / PREP_S * (keys[0] - q0)
    edges = PREP_S + np.r_[0.0, np.cumsum(durs)]
    j = int(np.searchsorted(edges, t, side="right")) - 1
    if j >= len(durs):
        return keys[-1]
    return keys[j] + (t - edges[j]) / durs[j] * (keys[j + 1] - keys[j])


def progress(r: Robot, d: mujoco.MjData, goal: str) -> float:
    up = d.xmat[r.torso, 8]
    if goal == "roll":  # torso x axis: +1 up (on the back) .. -1 down (on the front)
        return 1.0 - d.xmat[r.torso, 6] - 0.5 * max(0.0, abs(up) - 0.4)
    c, f = d.subtree_com[0], d.xpos[r.feet].mean(0)
    flat = max(0.0, min(d.xmat[b, 8] for b in r.feet))
    over_feet = max(0.0, 1.0 - math.hypot(c[0] - f[0], c[1] - f[1]) / (0.4 if V2 else 0.25))
    return up + 1.5 * over_feet * flat + min(d.qpos[2] / r.stand_z, 1.0)


def rollout(job, record: bool = False):
    """(score, ok, qpos / qvel every 20 ms when recorded)."""
    x, nk, goal, start, (friction, flex, mass, kp_scale, volt, delay, strength, hand, build) = job
    bias, com, rub, rotor = build or (np.zeros(14), np.zeros(3), 1.0, 1.0)
    r: Robot = G["r"]
    r.strength = strength
    m = r.m
    keys, durs = unpack(r, x, nk, goal)
    kp = r.kp * kp_scale
    gain = 1.0 / (1.0 + kp / np.where(r.ankle, 0.5 * flex, flex))
    kp, kd = kp * gain, r.kd * gain
    keep = ("geom_friction", "body_mass", "body_inertia", "body_ipos", "dof_frictionloss", "dof_armature")
    saved = [getattr(m, k).copy() for k in keep]
    m.body_ipos[r.torso] += com
    m.dof_frictionloss[r.va] *= rub
    m.dof_armature[r.va] *= rotor
    m.geom_friction[:, 0] *= friction
    if V2:  # the hands' own (the floor's 1.0 won before, and the found push-off slipped in the training environment)
        m.geom_friction[r.hands, 0] = hand
        m.geom_priority[r.hands] = 2
    for b in r.shanks:
        m.body_inertia[b] *= 1 + mass / m.body_mass[b]
        m.body_mass[b] += mass
    d = mujoco.MjData(m)
    d.qpos[:] = start
    mujoco.mj_forward(m, d)
    q0 = d.qpos[r.qa] + bias  # what the encoders read
    prev = (q0.copy(), np.zeros(14))
    cmds = [q0.copy()] * (delay + 1)
    n = int(round((PREP_S + durs.sum() + HOLD_S) / DT))
    best, spin, frames, past = 0.0, 0.0, [], 0.0
    if record:
        frames.append((d.qpos.copy(), d.qvel.copy()))
    for i in range(n):
        cmds = cmds[1:] + [reference(keys, durs, q0, i * DT)]
        now = d.qpos[r.qa] + bias, d.qvel[r.va].copy()
        tau = r.torque(cmds[0], *prev, kp, kd, now[1], volt)
        prev = now
        d.qfrc_applied[r.va] = tau
        mujoco.mj_step(m, d)
        if (i + 1) % 10 == 0:
            if i * DT > PREP_S:
                best = max(best, progress(r, d, goal))
            spin = max(spin, float(np.linalg.norm(d.qvel[3:6])))
            past = max(past, float((r.lo - d.qpos[r.qa])[r.arm].max()))
            if record:
                frames.append((d.qpos.copy(), d.qvel.copy()))
            if not np.isfinite(d.qpos).all() or np.abs(d.qvel).max() > 200:
                break
    for k, v in zip(keep, saved):
        getattr(m, k)[:] = v
    if not np.isfinite(d.qpos).all():
        return -10.0, False, frames
    speed = float(np.linalg.norm(d.qvel[:6]))
    if goal != "roll":
        ok = d.xmat[r.torso, 8] > 0.9 and abs(d.qpos[2] - r.stand_z) < 0.03
    else:
        ok = d.xmat[r.torso, 6] < -0.8 and speed < 0.4
    # nothing stops the arms at their lower limits: the controller cuts the motors 0.2 rad beyond
    ok = ok and past < ARM_PAST_OK
    score = -10.0 * max(past - 0.05, 0.0) + 1.5 * progress(r, d, goal) + 2 * best - 0.3 * max(spin - 5, 0) + 3 * ok - 0.15 * min(speed, 6)
    return float(score), bool(ok), frames


def fall_starts(r: Robot, prone: bool) -> np.ndarray:
    """Real falls of the library lying on the front / back, joints inside the limits."""
    from mjlab_microduck.robot import qdd_biped_constants as rc

    lib = np.load(rc.QDD_GETUP_ARMS_STATES_NPZ)
    order = [[str(n) for n in lib["joint_names"]].index(n) for n in r.names]
    kinds = [str(k) for k in lib["kinds"]]
    w, x, y, z = lib["root_quat"].T
    sel = np.isin(lib["kind"], [kinds.index(k) for k in ("push", "stride", "drop")])
    gx = 2 * (x * z - w * y)  # world z of the torso x axis
    sel &= gx < -0.7 if prone else gx > 0.7
    ids = np.flatnonzero(sel)
    out = np.zeros((len(ids), r.m.nq))
    out[:, 2] = lib["root_z"][ids] + 0.003
    out[:, 3:7] = lib["root_quat"][ids]
    out[:, r.qa] = np.clip(lib["joint_pos"][ids][:, order], r.lo, r.hi)
    return out


def build_spread(rng) -> tuple:
    """What no two robots share, as the training spreads it: encoder zeros, centre of mass of the
    torso, joint friction, rotor inertia. A get-up found without it stood 30 of 40 falls in the
    training environment without these events and 14 of 40 with them (the zeros and the centre of
    mass did it)."""
    return (
        rng.uniform(-0.03, 0.03, 14),
        rng.uniform([-0.025, -0.015, -0.02], [0.025, 0.015, 0.03]),
        rng.uniform(0.5, 2.0),
        rng.uniform(0.6, 1.6),
    )


def params(rng, n: int) -> list[tuple]:
    return [
        (
            rng.uniform(0.45, 1.1) if V2 else rng.uniform(0.6, 1.2),
            math.exp(rng.uniform(math.log(200), math.log(1000)) if V2 else rng.uniform(math.log(80), math.log(400))),
            rng.uniform(0, 0.15),
            rng.uniform(0.87, 1.06) if V2 else rng.uniform(0.92, 1.08),
            rng.uniform(*V2_VOLT) if V2 else rng.uniform(20, 24),
            int(rng.integers(3, 9)) if V2 else COMMAND_DELAY_STEPS,
            rng.uniform(*V2_STRENGTH) if V2 else 1.0,
            rng.uniform(0.35, 1.0) if V2 else 1.0,
            build_spread(rng) if V2 else None,
        )
        for _ in range(n)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", choices=("stand", "roll", "lunge"))
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--mjcf", nargs="+", default=["train"], help="models the falls are shared between")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--key", choices=("best", "mu"), default="best", help="of --init")
    ap.add_argument("--n", type=int, default=48, help="falls of --eval")
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--ns", type=int, default=5)
    ap.add_argument("--sd", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-s", type=float, default=600)
    a = ap.parse_args()
    _init(*a.mjcf)
    starts = [fall_starts(r, prone=a.goal != "roll") for r in G["all"]]
    f = np.load(a.init)
    mu, nk = f[a.key].copy(), int(f["nk"])
    rng = np.random.default_rng(a.seed)
    with Pool(a.procs, _init, a.mjcf) as pool:

        def run(X, ns):
            ids, par = rng.integers(len(starts[0]), size=ns), params(rng, ns)
            which = [k % len(starts) for k in range(ns)]
            jobs = [(k, (x, nk, a.goal, starts[k][i], p)) for x in X for k, i, p in zip(which, ids, par)]
            s = np.array(pool.map(_rollout_on, jobs, chunksize=2), float).reshape(len(X), ns, 2)
            return s[..., 0].mean(1), s[..., 1].mean(1)

        if a.eval:
            s, ok = run([mu], a.n)
            print(f"{a.goal}: {round(ok[0] * a.n)} / {a.n} (score {s[0]:.2f})")
            return
        sd = np.r_[np.full(mu.size - nk, a.sd), np.full(nk, 0.05)]
        t0, keep, it = time.time(), [], 0
        while time.time() - t0 < a.budget_s:
            X = mu + sd * rng.normal(size=(a.pop, mu.size))
            X[0] = mu
            for j, x in enumerate(keep):
                X[1 + j] = x
            s, ok = run(X, a.ns)
            el = np.argsort(s)[::-1][: max(6, a.pop // 8)]
            mu = 0.5 * mu + 0.5 * X[el].mean(0)
            sd = 0.6 * sd + 0.4 * X[el].std(0) + 0.004
            keep = [X[i].copy() for i in el[:2]]
            np.savez(a.out, best=X[el[0]], mu=mu, nk=nk, goal=a.goal)
            if it % 5 == 0:
                print(f"{it} best {s[el[0]]:.2f} ok {ok[el[0]]:.2f} elite {ok[el].mean():.2f} mu {ok[0]:.2f} {time.time() - t0:.0f} s", flush=True)
            it += 1


if __name__ == "__main__":
    main()
