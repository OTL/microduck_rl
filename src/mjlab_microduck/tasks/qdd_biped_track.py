"""mochi dances what a person danced, steps included: v2.0 ``Mjlab-Track-Bling-QddBipedArmsReal-MochiV2``
(OTL 2027-01-01: "from public motion capture"; the song Bling-Bang-Bang-Born), v1.1
``Mjlab-Track-Shuffle-QddBipedArmsReal`` (2027-01-02, a shuffle dance: its arms only swing forwards and back).

The motion is skills/bling.npz from scripts/qdd_v2_mocap.py: legs, arms (with the arm's sideways joint, which no
other task moves), torso and which foot is down, every 10 ms. Training is whole-body tracking as in BeyondMimic
(mjlab.tasks.tracking): body poses and speeds against the motion, starts anywhere in it, more often where it fails.
Robot, signals and the residual around the motion's own targets and torques are those of the other real skills
(qdd_biped_real_skills.py). What is new for the controller:

* the policy sees the motion it should be in now (``skill_reference``: joint angles and speeds), not only the clock;
* the table also has the sideways joints. The controller plays them with the gains it holds them with; the policy
  neither sees nor drives them.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import CommandTerm, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp as mj_mdp
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_mul,
    yaw_quat,
)

from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.tasks import mdp as M
from mjlab_microduck.tasks import qdd_biped_real as R
from mjlab_microduck.tasks import qdd_biped_real_skills as S

MOTION = "bling" if rc.V2 else "shuffle"
TASK_ID = f"Mjlab-Track-{MOTION.capitalize()}-QddBipedArmsReal"
EXPERIMENT = f"qdd_track_{MOTION}"
DESCRIPTION = {
    "bling": "Bling-Bang-Bang-Born: a person's dance, 12 s with steps",
    "shuffle": "shuffle dance: a person's, 12 s with steps",
}
SIDE_JOINTS = tuple(rc.QDD_ARM_SIDE_JOINTS) if rc.V2 else ()
SETTLE_S = 2.0  # stands this long after the dance (robo L222)
RESIDUAL_RAMP_S = (0.1, 0.4)  # as the other skills: 0.1 of the residual at first
RESIDUAL_START = 0.1
ITERATIONS = 3_000
INIT_STD = 0.5 if rc.V2 else 0.3  # of a residual of 0.25 rad
# v1.1 (24 V): at the 20 A and 0.05 of the skills the bus current cost as much as the whole dance pays, with the table alone
# (-2.8 per step). The controller limits at 42 A, the battery gives 30 A for long.
BUS_COST = None if rc.V2 else (28.0, -0.02)  # A, per A^2 above

# The ankle's rotor on the flex too, unlike the other tasks: with the heavy one (0.044 kg m2, 110 Nm/rad) it swings at 8 Hz
# under the standing foot, and the policy of run 1 at 500 fed that on the controller until it fell (2027-01-01). kg m2 on the
# link, stiffest and softest flex [Nm/rad] (robo walk_directions.py: 200 and 110)
ANKLE_ROTOR = (0.002, 250.0, 90.0) if rc.V2 else None  # v1.1's small motor swings at 50 Hz and more
ANKLE_DELAY_S = (0.0025, 0.0075)  # the command's, next to the driver's in the rotor model; scripts/joint_response.py

BODIES = tuple(["torso"] + [f"{s}_{b}" for s in "lr" for b in ("thigh", "shank", "foot", "upper_arm", "forearm")])
FEET = ("l_foot", "r_foot")
START_FRACTION = 0.15  # of the episodes start standing, as on the robot
UNIFORM_FRACTION = 0.3  # of the rest start anywhere; the others where it falls
BIN_S = 0.5
RSI_JOINT_NOISE, RSI_VEL_NOISE, RSI_TILT_NOISE = 0.05, 0.15, 0.05  # rad, m/s and rad/s, rad
PUSH = (-0.25, 0.25)  # m/s
LOST_TORSO_Z, LOST_FOOT_Z, LOST_TILT = 0.12, 0.13, 0.7  # m, m, rad away from the motion: the episode ends

WEIGHTS = dict(
    body_pos=1.5, body_ori=1.0, body_lin_vel=1.0, body_ang_vel=0.5, root_pos=0.5, root_ori=0.5, joint_tracking=1.0,
    arm_tracking=1.0, feet_contact=1.0, final_stand=1.0,
)  # fmt: skip
STD = dict(body_pos=0.12, body_ori=0.4, body_lin_vel=0.6, body_ang_vel=2.5, root_pos=0.3, root_ori=0.3, joint=0.2, arm=0.25)
if not rc.V2:  # 0.56 x the legs
    PUSH = (-0.2, 0.2)
    LOST_TORSO_Z, LOST_FOOT_Z = 0.07, 0.08
    STD |= dict(body_pos=0.07, body_lin_vel=0.45, root_pos=0.2)
# v1.1: behind the hips the brackets of the two roll motors meet when both hip yaws together turn out by 18 deg (CAD,
# 2027-01-02). The collision shapes here let 27 deg pass. rad, per rad^2
TOES_OUT, TOES_OUT_WEIGHT = None if rc.V2 else math.radians(14.0), -100.0
ANKLE_TORQUE_WEIGHT = 0.0 if rc.V2 else -0.02  # per (N m)^2: the table alone asks for twice the rating of the GIM3510-8
FALL_TILT_DEG = 50.0  # of the torso; the controller stops there (robot.toml max_tilt_deg)
SLIP_WEIGHT = -2.0
ACTION_RATE_WEIGHT = -0.1
TORQUE_LIMIT_WEIGHT = -0.05  # per Nm over 80 % of the driver's limit


def load_motion(name: str = MOTION) -> dict:
    f = np.load(rc.qdd_v2.DIR / "skills" / f"{name}.npz")
    m = {k: f[k] for k in f.files}
    m["joint_names"] = [str(x) for x in m["joint_names"]]
    return {**m, "dt": float(m["dt"]), "source": str(m["source"]), "name": name}


def motion_times(m: dict) -> tuple[float, float]:
    """length of the dance and of the whole skill [s], on the 50 Hz grid"""
    d = math.ceil((len(m["q"]) - 1) * m["dt"] / 0.02 - 1e-6) * 0.02
    return d, d + SETTLE_S


def table(m: dict) -> dict:
    """what mdp.SkillReferenceJointPositionAction reads"""
    t = np.arange(len(m["q"])) * m["dt"]
    rs = np.interp(t, [0, *RESIDUAL_RAMP_S], [RESIDUAL_START, RESIDUAL_START, 1.0])
    return dict(dt=m["dt"], joint_names=m["joint_names"], q=m["q"], dq=m["dq"], tau_ff=m["tau"], residual_scale=rs)


# --- the clock and the motion ---------------------------------------------------------------------------------------
class TrackCommand(M.SkillClockCommand):
    """The skill clock on a recorded whole-body motion; every episode dances in its own place and direction."""

    def __init__(self, cfg: "TrackCommandCfg", env: ManagerBasedRlEnv):
        CommandTerm.__init__(self, cfg, env)
        m = load_motion(cfg.motion)
        dur, total = motion_times(m)
        dt, dev = env.step_dt, self.device
        self.n = int(round(total / dt))
        t = np.arange(self.n + 1) * dt
        from mjlab_microduck.tasks import qdd_skill

        src = {"dt": m["dt"], "q": m["q"], "dq": m["dq"], "root": m["root"]}
        q, dq, root = (qdd_skill.sample_table(src, t, k) for k in ("q", "dq", "root"))
        root[:, 3:] /= np.linalg.norm(root[:, 3:], axis=1, keepdims=True)
        down = m["down"][np.clip(np.round(t / m["dt"]).astype(int), 0, len(m["down"]) - 1)]
        self.spec = {"_table": table(m), "name": m["name"]}
        self.asset = env.scene[cfg.asset_name]

        def f(a):
            return torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)

        legs = [m["joint_names"].index(n) for n in rc.QDD_JOINT_NAMES]
        self.ref_q, self.ref_dq = f(q[:, legs]), f(dq[:, legs])
        ids = lambda names: torch.tensor(self.asset.find_joints(list(names), preserve_order=True)[0], device=dev)  # noqa: E731
        self.joint_ids = ids(rc.QDD_JOINT_NAMES)
        self.policy_ids = ids(rc.QDD_ARMS_JOINT_NAMES)
        self.all_ids = ids(m["joint_names"])
        self.arm_ids = ids([n for n in m["joint_names"] if n not in rc.QDD_JOINT_NAMES])
        cols = [m["joint_names"].index(n) for n in rc.QDD_ARMS_JOINT_NAMES]
        self.all_q, self.all_dq = f(q), f(dq)
        self.arm_q = f(q[:, [i for i, n in enumerate(m["joint_names"]) if n not in rc.QDD_JOINT_NAMES]])
        self.default = self.asset.data.default_joint_pos[:1].clone()
        self.obs_ref = torch.cat([f(q[:, cols]) - self.default[:, self.policy_ids], f(dq[:, cols])], dim=1)
        self.in_skill = torch.tensor(t < dur - 1e-9, device=dev)
        self.ref_down = torch.tensor(down, dtype=torch.bool, device=dev)
        self.ref_fast_window = torch.zeros(self.n + 1, dtype=torch.bool, device=dev)
        self.ref_root = f(root)
        self._bodies(env, q, root, t, m["joint_names"])
        n_env = self.num_envs
        self.k0 = torch.zeros(n_env, dtype=torch.long, device=dev)
        self.entry_offset = torch.zeros(n_env, self.asset.num_joints, device=dev)
        # where this episode's dance is: ref (x, y, z) -> world = at + turn * (ref - ref_xy(k0))
        self.at = torch.zeros(n_env, 3, device=dev)
        self.turn = torch.zeros(n_env, 4, device=dev)
        self.turn[:, 0] = 1
        self.last_k = torch.zeros(n_env, dtype=torch.long, device=dev)
        self.bin = torch.arange(self.n + 1, device=dev) // int(round(BIN_S / dt))
        self.fails = torch.ones(int(self.bin.max()) + 1, device=dev)
        self.rsi_last = int(self.in_skill.sum()) - 10
        self._cache = (-1, None)

    def _bodies(self, env, q, root, t, names) -> None:
        """poses and speeds of BODIES along the motion, from the robot's own model"""
        import mujoco

        m = env.sim.mj_model
        d = mujoco.MjData(m)
        pre = next(m.joint(i).name for i in range(m.njnt) if m.joint(i).name.endswith("l_knee"))[: -len("l_knee")]
        free = next(i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
        a0 = m.jnt_qposadr[free]
        adr = [m.joint(pre + n).qposadr[0] for n in names]
        body = [m.body(pre + b).id for b in BODIES]
        P, Q = np.zeros((len(t), len(body), 3)), np.zeros((len(t), len(body), 4))
        for k in range(len(t)):
            d.qpos[a0 : a0 + 7], d.qpos[adr] = root[k], q[k]
            mujoco.mj_kinematics(m, d)
            P[k], Q[k] = d.xpos[body], d.xquat[body]
        V, W = np.gradient(P, t, axis=0), np.zeros_like(P)
        for k in range(len(t)):
            a, b = max(0, k - 1), min(len(t) - 1, k + 1)
            for i in range(len(body)):
                c, r = np.zeros(4), np.zeros(4)
                mujoco.mju_negQuat(c, Q[a, i])
                mujoco.mju_mulQuat(r, Q[b, i], c)
                mujoco.mju_quat2Vel(W[k, i], r, t[b] - t[a])
        dev = self.device
        self.b_pos, self.b_quat, self.b_vel, self.b_ang = (torch.tensor(x, dtype=torch.float32, device=dev) for x in (P, Q, V, W))
        self.body_ids = torch.tensor(self.asset.find_bodies(list(BODIES), preserve_order=True)[0], device=dev)
        self.foot_rows = [BODIES.index(f) for f in FEET]

    # --- the motion in the world of every env ---
    def target(self) -> dict:
        """body poses and speeds the robot should have now, in the world: pos, quat, vel, ang [B, bodies, 3 | 4]"""
        stamp = (self._env.common_step_counter, int(self._env.episode_length_buf.sum()), self._version)
        if self._cache[0] == stamp:
            return self._cache[1]
        k = self.step_index
        turn = self.turn[:, None].expand(-1, len(BODIES), -1)
        origin = self.ref_root[self.k0] * torch.tensor([1.0, 1, 0, 0, 0, 0, 0], device=self.device)
        out = dict(
            pos=self.at[:, None] + quat_apply(turn, self.b_pos[k] - origin[:, None, :3]),
            quat=quat_mul(turn, self.b_quat[k]),
            vel=quat_apply(turn, self.b_vel[k]),
            ang=quat_apply(turn, self.b_ang[k]),
        )
        self._cache = (stamp, out)
        return out

    _version = 0

    def robot(self) -> dict:
        d, i = self.asset.data, self.body_ids
        return dict(pos=d.body_link_pos_w[:, i], quat=d.body_link_quat_w[:, i], vel=d.body_link_lin_vel_w[:, i], ang=d.body_link_ang_vel_w[:, i])

    def local_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        """positions [B, bodies, 3] and orientations [B, bodies] off the motion, the torsos laid over each other
        (place and direction; not height)"""
        t, r = self.target(), self.robot()
        turn = yaw_quat(quat_mul(r["quat"][:, 0], quat_conjugate(t["quat"][:, 0])))[:, None].expand(-1, len(BODIES), -1)
        o = t["pos"][:, :1]
        at = torch.cat([r["pos"][:, :1, :2], o[..., 2:]], dim=-1)
        want = at + quat_apply(turn, t["pos"] - o)
        return r["pos"] - want, quat_error_magnitude(r["quat"], quat_mul(turn, t["quat"]))

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        self.last_k = self.step_index.clone()

    # --- starts ---
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n, dev, asset = len(env_ids), self.device, self.asset
        if n == 0:
            return
        u = lambda *s: 2.0 * torch.rand(*s, device=dev) - 1.0  # noqa: E731
        k0 = torch.zeros(n, dtype=torch.long, device=dev)
        if self.cfg.rsi_fraction > 0:
            fell = self._env.termination_manager.terminated[env_ids]
            hits = torch.bincount(self.bin[self.last_k[env_ids][fell]], minlength=len(self.fails)).float()
            self.fails = self.fails * (1 - 0.02 * n / self.num_envs) + 0.02 * hits
            p = (self.fails + torch.roll(self.fails, -1))[self.bin[: self.rsi_last]]  # also the half second before
            p = (1 - UNIFORM_FRACTION) * p / p.sum() + UNIFORM_FRACTION / self.rsi_last
            pick = torch.multinomial(p, n, replacement=True)
            k0 = torch.where(torch.rand(n, device=dev) < self.cfg.rsi_fraction, pick, k0)
        self.k0[env_ids], self.last_k[env_ids] = k0, k0
        self._version += 1
        inside = (k0 > 0).float()[:, None]
        yaw = math.pi * u(n) * (1.0 if self.cfg.rsi_fraction > 0 else 0.0)
        z = torch.zeros(n, device=dev)
        turn = quat_from_euler_xyz(z, z, yaw)
        self.turn[env_ids] = turn
        self.at[env_ids] = self._env.scene.env_origins[env_ids]
        # inside the dance: there, with its speeds and a little off
        q, dq = self.default.expand(n, -1).clone(), torch.zeros(n, asset.num_joints, device=dev)
        q[:, self.all_ids] = self.all_q[k0] + RSI_JOINT_NOISE * inside * u(n, len(self.all_ids))
        dq[:, self.all_ids] = self.all_dq[k0]
        # standing: as the walking policy stands
        off = self._walking_pose(n) * (1 - inside)
        self.entry_offset[env_ids] = off
        col = {j: [asset.joint_names.index(f"{s}_{j}") for s in "lr"] for j in ("hip_pitch", "knee", "ankle_pitch")}

        def legs(x):
            hip, knee = x[:, col["hip_pitch"]], x[:, col["knee"]]
            return (torch.cos(hip) + torch.cos(hip + knee)).mean(dim=1)

        up = self.cfg.leg_segment_m * (legs(q + off) - legs(q))
        q = q + off
        lim = asset.data.joint_pos_limits[env_ids]
        q = torch.clamp(q, lim[..., 0], lim[..., 1])
        asset.write_joint_state_to_sim(q, dq, env_ids=env_ids)
        root = torch.zeros(n, 13, device=dev)
        root[:, :2] = self.at[env_ids, :2]
        root[:, 2] = self.at[env_ids, 2] + self.ref_root[k0, 2] + self.cfg.rsi_height_offset + up
        pitch = -sum(off[:, c].mean(dim=1) for c in col.values())
        tilt = RSI_TILT_NOISE * inside * u(n, 3)
        lean = quat_mul(quat_from_euler_xyz(tilt[:, 0], tilt[:, 1] + pitch, tilt[:, 2]), self.ref_root[k0, 3:])
        root[:, 3:7] = quat_mul(turn, lean)
        root[:, 7:10] = inside * quat_apply(turn, self.b_vel[k0, 0]) + RSI_VEL_NOISE * inside * u(n, 3)
        ang = inside * quat_apply(turn, self.b_ang[k0, 0]) + 2 * RSI_VEL_NOISE * inside * u(n, 3)
        root[:, 10:13] = ang
        asset.write_root_state_to_sim(root, env_ids=env_ids)

    def _walking_pose(self, n: int) -> torch.Tensor:
        names, dev = list(self.asset.joint_names), self.device
        off = torch.zeros(n, len(names), device=dev)
        for pat, x in (self.cfg.start_pose_offset or {}).items():
            off[:, [k for k, nm in enumerate(names) if re.fullmatch(pat, nm)]] = x
        lo, hi = self.cfg.start_pose_scale
        off *= lo + (hi - lo) * torch.rand(n, 1, device=dev)
        noise = self.cfg.start_pose_noise * (2.0 * torch.rand_like(off) - 1.0)
        noise[:, [k for k, nm in enumerate(names) if nm in rc.QDD_ARM_SIDE_JOINTS]] = 0.0
        return off + noise


@dataclass(kw_only=True)
class TrackCommandCfg(M.SkillClockCommandCfg):
    motion: str = MOTION

    def build(self, env: ManagerBasedRlEnv) -> TrackCommand:
        return TrackCommand(self, env)


def _cmd(env) -> TrackCommand:
    return env.command_manager.get_term("skill")


# --- action: the sideways joints play the table ----------------------------------------------------------------------
class TrackReferenceAction(M.QddRealSkillReferenceAction):
    """The residual action of the real skills; the arm's sideways joints, which the policy does not have, follow
    the table as the controller drives them."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        m = _cmd(env).spec["_table"]
        from mjlab_microduck.tasks import qdd_skill

        t = np.arange(self._n_sub) * env.physics_dt
        cols = [m["joint_names"].index(n) for n in SIDE_JOINTS]
        f = lambda k: torch.tensor(qdd_skill.sample_table(m, t, k)[:, cols], dtype=torch.float32, device=self.device)  # noqa: E731
        self.side_q, self.side_dq = f("q"), f("dq")
        found = self._entity.find_joints(list(SIDE_JOINTS), preserve_order=True)[0] if SIDE_JOINTS else []
        self.side_ids = torch.tensor(found, dtype=torch.long, device=self.device)

    def apply_actions(self) -> None:
        i = self._index()
        super().apply_actions()
        if not SIDE_JOINTS:
            return
        bias = self._entity.data.encoder_bias[:, self.side_ids]
        self._entity.set_joint_position_target(self.side_q[i] - bias, joint_ids=self.side_ids)
        self._entity.set_joint_velocity_target(self.side_dq[i], joint_ids=self.side_ids)


@dataclass(kw_only=True)
class TrackReferenceActionCfg(M.QddRealSkillReferenceActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> TrackReferenceAction:
        return TrackReferenceAction(self, env)


# --- observations -----------------------------------------------------------------------------------------------------
def obs_joint_pos(env) -> torch.Tensor:
    return M.qdd_measured_joint_pos(env)[:, _cmd(env).policy_ids]


def obs_joint_vel(env) -> torch.Tensor:
    return M.qdd_measured_joint_vel(env)[:, _cmd(env).policy_ids]


def obs_reference(env) -> torch.Tensor:
    """[q_ref - default, dq_ref] of the policy joints now (the controller's ``skill_reference``)"""
    c = _cmd(env)
    return c.obs_ref[c.step_index]


def obs_critic(env) -> torch.Tensor:
    """what the robot cannot see: where it is against the motion, the motion ahead"""
    c = _cmd(env)
    t, r = c.target(), c.robot()
    q = r["quat"][:, 0]
    qb = q[:, None].expand(-1, len(BODIES), -1)
    inv = lambda x: quat_apply_inverse(qb, x).flatten(1)  # noqa: E731
    rel = quat_mul(quat_conjugate(q), t["quat"][:, 0])
    k = c.step_index
    ahead = [c.all_q[torch.clamp(k + j, max=c.n)] for j in (5, 15)]
    out = torch.cat(
        [
            inv(t["pos"] - r["pos"][:, :1]), inv(r["pos"] - r["pos"][:, :1]), inv(t["vel"]), inv(r["vel"]),
            matrix_from_quat(rel)[..., :2].flatten(1), r["pos"][:, 0, 2:] - env.scene.env_origins[:, 2:],
            c.ref_down[k].float(), *ahead,
        ],
        dim=1,
    )  # fmt: skip
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).clamp(-20.0, 20.0)


# --- rewards, ends ----------------------------------------------------------------------------------------------------
def _exp(err: torch.Tensor, std: float) -> torch.Tensor:
    return torch.nan_to_num(torch.exp(-err / std**2), nan=0.0)


def body_pos(env, std: float) -> torch.Tensor:
    e, _ = _cmd(env).local_error()
    e = e.square().sum(-1).mean(-1)
    env.extras["log"]["Metrics/track_body_cm"] = 100 * torch.nan_to_num(e).sqrt().mean()
    return _exp(e, std)


def body_ori(env, std: float) -> torch.Tensor:
    return _exp(_cmd(env).local_error()[1].square().mean(-1), std)


def body_lin_vel(env, std: float) -> torch.Tensor:
    c = _cmd(env)
    return _exp((c.target()["vel"] - c.robot()["vel"]).square().sum(-1).mean(-1), std)


def body_ang_vel(env, std: float) -> torch.Tensor:
    c = _cmd(env)
    return _exp((c.target()["ang"] - c.robot()["ang"]).square().sum(-1).mean(-1), std)


def root_pos(env, std: float) -> torch.Tensor:
    c = _cmd(env)
    e = (c.target()["pos"][:, 0] - c.robot()["pos"][:, 0]).square().sum(-1)
    env.extras["log"]["Metrics/track_place_cm"] = 100 * torch.nan_to_num(e).sqrt().mean()
    return _exp(e, std)


def root_ori(env, std: float) -> torch.Tensor:
    c = _cmd(env)
    return _exp(quat_error_magnitude(c.target()["quat"][:, 0], c.robot()["quat"][:, 0]).square(), std)


def arm_tracking(env, std: float) -> torch.Tensor:
    c = _cmd(env)
    e = (c.asset.data.joint_pos[:, c.arm_ids] - c.arm_q[c.step_index]).square().mean(-1)
    env.extras["log"]["Metrics/track_arm_deg"] = torch.rad2deg(torch.nan_to_num(e).sqrt().mean())
    return _exp(e, std)


def _touch(env) -> torch.Tensor:
    return env.scene["feet_ground_contact"].data.found.view(env.num_envs, 2) > 0


def feet_contact(env) -> torch.Tensor:
    """share of the two feet that are down / up when the dance has them so"""
    c = _cmd(env)
    return (_touch(env) == c.ref_down[c.step_index]).float().mean(-1)


def foot_slip(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """COST: (m/s)^2 of a sole that should stand and touches"""
    c = _cmd(env)
    v = c.asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].square().sum(-1)
    return torch.nan_to_num((v * (_touch(env) & c.ref_down[c.step_index])).sum(-1))


def peak_torque(joint: str) -> float:
    """what the driver gives at a joint [N m]"""
    if rc.V2:
        return rc.qdd_v2.joint(joint)[4]
    if joint.endswith("ankle_pitch"):
        return rc.ANKLE_PEAK
    return rc.ARM_PEAK if joint in rc.QDD_ARM_JOINT_NAMES else 11.0


def toes_out(env, limit: float) -> torch.Tensor:
    """COST [rad^2]: both hip yaws together turn the toes out by more than ``limit``"""
    c = _cmd(env)
    ids = env.__dict__.get("_track_yaw")
    if ids is None:
        ids = env.__dict__["_track_yaw"] = c.asset.find_joints(["l_hip_yaw", "r_hip_yaw"], preserve_order=True)[0]
    q = c.asset.data.joint_pos[:, ids]
    return torch.nan_to_num((q[:, 0] - q[:, 1] - limit).clamp(min=0).square())


def ankle_torque(env) -> torch.Tensor:
    """COST [(N m)^2]: heat of the ankle motors"""
    c = _cmd(env)
    ids = env.__dict__.get("_track_ankles")
    if ids is None:
        ids = env.__dict__["_track_ankles"] = c.asset.find_joints(["l_ankle_pitch", "r_ankle_pitch"])[0]
    return torch.nan_to_num(c.asset.data.qfrc_actuator[:, ids].square().sum(-1))


def torque_near_limit(env, fraction: float = 0.8) -> torch.Tensor:
    """COST [Nm]: joint torques above ``fraction`` of what the driver gives"""
    c = _cmd(env)
    lim = env.__dict__.get("_track_effort")
    if lim is None:
        lim = torch.tensor([peak_torque(n) for n in c.asset.joint_names], device=env.device)
        env.__dict__["_track_effort"] = lim
    return torch.nan_to_num((c.asset.data.qfrc_actuator.abs() - fraction * lim).clamp(min=0)).sum(-1)


def lost(env, torso_z: float, foot_z: float, tilt: float) -> torch.Tensor:
    """TERMINATION: too far from the motion to come back into it"""
    c = _cmd(env)
    t, r = c.target(), c.robot()
    dz = (t["pos"][..., 2] - r["pos"][..., 2]).abs()
    up = lambda q: quat_apply_inverse(q, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(len(q), 3))  # noqa: E731
    lean = torch.acos((up(t["quat"][:, 0]) * up(r["quat"][:, 0])).sum(-1).clamp(-1, 1))
    bad = (dz[:, 0] > torso_z) | (dz[:, c.foot_rows] > foot_z).any(-1) | (lean > tilt)
    return bad & (env.episode_length_buf > 2)


# --- the task -----------------------------------------------------------------------------------------------------------
def _with_side_joints(inner):
    return rc.add_arm_side_joints(inner())


def _add_side_joints(robot) -> None:
    v2 = rc.qdd_v2
    robot.spec_fn = partial(_with_side_joints, robot.spec_fn)
    arm = next(a for a in robot.articulation.actuators if "shoulder_pitch" in a.target_names_expr[0])
    mot, _, kp, kd, peak = v2.ARM_SIDE
    side = replace(arm, target_names_expr=(r".*_shoulder_roll",), stiffness=kp, damping=kd, effort_limit=peak, motor=mot)
    robot.articulation = replace(robot.articulation, actuators=(*robot.articulation.actuators, side))
    home = {"l_shoulder_roll": rc.ARM_SIDE_HOME, "r_shoulder_roll": -rc.ARM_SIDE_HOME}
    robot.init_state = replace(robot.init_state, joint_pos={**dict(robot.init_state.joint_pos), **home})


def make_qdd_biped_track_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = S.make_qdd_biped_dance_real_env_cfg(play=play)  # robot, signals, disturbances of the dance with still feet
    _, total = motion_times(load_motion())
    cfg.episode_length_s = total + 1.0
    robot = cfg.scene.entities["robot"]
    if SIDE_JOINTS:
        _add_side_joints(robot)

    if ANKLE_ROTOR:
        p = cfg.events["randomize_rotor"].params
        p["joints"] = r".*_(hip_roll|hip_yaw|hip_pitch|knee|ankle_pitch)"
        mid = math.sqrt(ANKLE_ROTOR[1] * ANKLE_ROTOR[2])
        p["light_links"] = {**p["light_links"], "ankle_pitch": (ANKLE_ROTOR[0], mid, mid) if play else ANKLE_ROTOR}
        lo, hi = (int(round(x / cfg.sim.mujoco.timestep)) for x in ((sum(ANKLE_DELAY_S) / 2,) * 2 if play else ANKLE_DELAY_S))
        robot.articulation = replace(
            robot.articulation,
            actuators=tuple(
                replace(a, delay_min_lag=lo, delay_max_lag=hi) if "ankle" in a.target_names_expr[0] else a
                for a in robot.articulation.actuators
            ),
        )

    old = cfg.commands["skill"]
    cfg.commands["skill"] = TrackCommandCfg(
        start_pose_offset=dict(S.JUMP_START_OFFSET), leg_segment_m=old.leg_segment_m,
        rsi_fraction=0.0 if play else 1.0 - START_FRACTION,
        **(dict(start_pose_scale=(1.0, 1.0), start_pose_noise=0.0) if play else {}),
    )  # fmt: skip
    act = vars(cfg.actions["joint_pos"]) | dict(
        extra_keys=None, actuator_names=(r".*_(hip_.*|knee|ankle_pitch|shoulder_pitch|elbow)",)
    )
    cfg.actions["joint_pos"] = TrackReferenceActionCfg(**act)

    actor = cfg.observations["actor"].terms
    actor["joint_pos"].func, actor["joint_vel"].func = obs_joint_pos, obs_joint_vel
    actor["skill_reference"] = ObservationTermCfg(func=obs_reference)
    critic = cfg.observations["critic"].terms
    critic["skill_reference"] = ObservationTermCfg(func=obs_reference)
    critic["track"] = ObservationTermCfg(func=obs_critic)
    for t in critic.values():
        t.noise = None

    feet = SceneEntityCfg("robot", site_names=rc.FOOT_SITES)
    o, w = cfg.rewards, WEIGHTS
    rew = lambda f, weight, **p: RewardTermCfg(func=f, weight=weight, params=p)  # noqa: E731
    cfg.rewards = {
        **{f.__name__: rew(f, w[f.__name__], std=STD[f.__name__]) for f in (body_pos, body_ori, body_lin_vel, body_ang_vel, root_pos, root_ori)},
        "joint_tracking": rew(M.skill_joint_tracking, w["joint_tracking"], std=STD["joint"], command_name="skill"),
        "arm_tracking": rew(arm_tracking, w["arm_tracking"], std=STD["arm"]),
        "feet_contact": rew(feet_contact, w["feet_contact"]),
        "final_stand": replace(o["final_stand"], weight=w["final_stand"]),
        "foot_slip": rew(foot_slip, SLIP_WEIGHT, asset_cfg=feet),
        "torque_near_limit": rew(torque_near_limit, TORQUE_LIMIT_WEIGHT),
        "action_rate_l2": rew(mj_mdp.action_rate_l2, ACTION_RATE_WEIGHT),
        **{k: o[k] for k in ("joint_torques", "dof_pos_limits", "knee_limit", "self_collisions", "termination", "bus_current")},
    }
    if BUS_COST:
        cfg.rewards["bus_current"] = replace(o["bus_current"], weight=BUS_COST[1], params={**o["bus_current"].params, "threshold_a": BUS_COST[0]})
    if TOES_OUT:
        cfg.rewards["toes_out"] = rew(toes_out, TOES_OUT_WEIGHT, limit=TOES_OUT)
    if ANKLE_TORQUE_WEIGHT:
        cfg.rewards["ankle_torque"] = rew(ankle_torque, ANKLE_TORQUE_WEIGHT)
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(FALL_TILT_DEG)
    cfg.curriculum = {}
    if not play:
        cfg.terminations["lost"] = TerminationTermCfg(
            func=lost, params=dict(torso_z=LOST_TORSO_Z, foot_z=LOST_FOOT_Z, tilt=LOST_TILT)
        )
        cfg.events["push_robot"].params["velocity_range"] = {"x": PUSH, "y": PUSH, "yaw": (-0.4, 0.4)}
    if SIDE_JOINTS and not play:
        lo, hi = rc.qdd_v2.ARM_SIDE_ARMATURE
        cfg.events["randomize_armature"].params["ranges"][r".*_shoulder_roll"] = (lo / 1.15, 1.15 * hi)
    if play:
        cfg.viewer.azimuth = 180.0
        cfg.viewer.distance = 2.2 if rc.V2 else 1.3
    return cfg


# --- what the controller needs ------------------------------------------------------------------------------------------
def build_track_policy_io() -> dict:
    """The dance policy_io (qdd_biped_real_skills.py) with this motion, its table (v2.0: over 16 joints) and the new term."""
    io = S.build_dance_real_policy_io()
    m = load_motion()
    dur, total = motion_times(m)
    n = int(round(total / io["policy_dt_s"]))
    io["task"] = TASK_ID
    io.pop("arm_swing", None)
    nj = io["action"]["dim"]
    dim = io["observation"]["dim"]
    io["observation"]["terms"].append(
        dict(
            name="skill_reference", source="skill_reference", size=2 * nj, start=dim,
            description="[q_ref - default_joint_pos, dq_ref] of the policy joints in the table at k * policy_dt_s",
        )
    )  # fmt: skip
    io["observation"]["dim"] = dim + 2 * nj
    io["onnx"]["input"]["shape"] = [1, dim + 2 * nj]
    old_total = io["skill"]["total_s"]
    clock = io["gait_clock"]
    assert abs(clock["period_s"] - 2 * old_total) < 1e-6
    clock.update(period_s=2 * total, initial_phase=1.0 - io["policy_dt_s"] / (2 * total))
    tb = table(m)
    rnd = lambda a, k: np.round(np.asarray(a, dtype=float), k).tolist()  # noqa: E731
    io["skill"].update(
        name=MOTION, description=DESCRIPTION[MOTION], duration_s=dur, settle_s=SETTLE_S,
        total_s=total, n_steps=n, support="steps", source=m["source"],
        reference=dict(
            format="mochi-skill-reference-1", dt=tb["dt"], joint_order=tb["joint_names"], q=rnd(tb["q"], 5), dq=rnd(tb["dq"], 4),
            tau_ff=rnd(tb["tau_ff"], 3), residual_scale=rnd(tb["residual_scale"], 3),
        ),
        contact_schedule=[{"t": 0.0, "feet": "both"}],
    )  # fmt: skip
    io["skill"]["fall_termination_tilt_deg"] = FALL_TILT_DEG
    w, x, y, z = (m["root"][:, 3:] / np.linalg.norm(m["root"][:, 3:], axis=1, keepdims=True)).T
    lean = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))).max()
    io["skill"]["max_torso_pitch_deg"] = float(math.ceil(lean) + 4)  # the controller's fall check is this + 5 deg
    io["skill"].pop("spec_sha256", None)
    return io


def track_policy_io_onnx_metadata() -> dict[str, str]:
    import hashlib

    text = json.dumps(build_track_policy_io()) + "\n"
    return {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode()).hexdigest()}
