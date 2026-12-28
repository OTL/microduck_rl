"""QDD biped with arms: the get-up and the jump trained again with what the assembled robot
turned out to be (OTL 2026-12-28: "the simulation has the real robot's characteristics now,
redo the get-up and the jump"): Mjlab-Getup-Chain-QddBipedArmsReal and
Mjlab-Skill-Hop-ArmSwing-QddBipedArmsReal.

Why: chain4 (get-up) and arms10 (jump) were trained in 2026-10/11 on the design values. In the
robo repo's sim bridge with the 2026-12-27 robot (sim_bridge/tools/skill_check.py) neither
works: chain4 no longer lifts the body with the lowered gains (kd 0.6 / 0.2 / 0.1, arm kp 10),
arms10 falls or its ankles trip the shake monitor with the delays and the leg flex.

What changes against qdd_biped_arms.py (the constants are qdd_biped_real.py's):
  - gains, rotor inertia, joint ranges (shoulders not beyond -1.4 rad forward: the spiral cable),
    42 A limiter, 6-12 ms command delay;
  - leg flex: kp, kd and the torque feed-forward in series with it (randomize_qdd_flex_gains);
    the encoders show the motor side, one physics step old, velocities averaged over 20 ms;
  - joint zeros off by up to 0.03 rad, torso mass / CoM as in the walking tasks, and legs up to
    LEG_MASS_RANGE heavier (the stronger shank and thigh under design on 2026-12-28).
There is no target ramp: the controller ramps only walking targets.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import qdd_biped_arms as A
from mjlab_microduck.tasks import qdd_biped_real as R

GETUP_REAL_TASK_ID = "Mjlab-Getup-Chain-QddBipedArmsReal"
JUMP_REAL_TASK_ID = "Mjlab-Skill-Hop-ArmSwing-QddBipedArmsReal"
GETUP_REAL_EXPERIMENT = "qdd_getup_real"
JUMP_REAL_EXPERIMENT = "qdd_jump_real"

COMMAND_DELAY_S = (0.006, 0.012)  # Pi -> CAN 6 ms + driver loop 2.3 ms, with some margin
LEG_MASS_RANGE = (1.0, 1.2)  # thigh and shank (0.59 / 0.43 kg): the new parts add ~0.15 kg per leg


def _real_robot(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    robot = cfg.scene.entities["robot"]
    dt = cfg.sim.mujoco.timestep
    lo, hi = (int(round(s / dt)) for s in COMMAND_DELAY_S)
    if play:
        lo = hi = int(round(sum(COMMAND_DELAY_S) / 2 / dt))
    acts = []
    arm_joint_kd = R.ARM_KD
    for a in robot.articulation.actuators:
        new = dict(delay_min_lag=lo, delay_max_lag=hi)
        if any("elbow" in e for e in a.target_names_expr):
            new["stiffness"] = R.ARM_KP
            if a.damping > 0:  # the arm kd is in the explicit PD, not in the joint damping
                new["damping"] = R.ARM_KD
                arm_joint_kd = 0.0
        else:
            assert a.damping > 0  # both tasks: physics <= 2.5 ms, explicit kd on the legs
            new["damping"] = R.ANKLE_KD if a.motor == rc.ANKLE_MOTOR else R.LEG_KD
        acts.append(replace(a, **new))
    robot.articulation = replace(robot.articulation, actuators=tuple(acts))
    robot.spec_fn = partial(R._real_spec, robot.spec_fn, arm_joint_kd)

    cfg.events.pop("randomize_pd_gains", None)
    flex = dict(
        kp_range=(0.9, 1.1),
        kd_range=R.KD_RANGE,
        stiffness_range=R.FLEX_STIFFNESS_RANGE,
        soft_joints=r".*_ankle_pitch",
        soft_factor_range=R.FLEX_ANKLE_FACTOR,
        backlash_rad_range=R.BACKLASH_HALF_RAD,
    )
    if play:
        flex.update(
            kp_range=(1.0, 1.0), kd_range=(1.0, 1.0), stiffness_range=(150.0, 150.0),
            soft_factor_range=(0.5, 0.5), backlash_rad_range=(0.002, 0.002), joint_spread=0.0,
        )
    cfg.events["randomize_flex_gains"] = EventTermCfg(
        func=microduck_mdp.randomize_qdd_flex_gains, mode="reset", params=flex
    )
    cfg.events["bus_current_limiter"] = EventTermCfg(
        func=microduck_mdp.qdd_install_bus_limiter, mode="startup", params={"limit_a": R.BUS_LIMIT_A}
    )
    if play:
        return
    cfg.events["encoder_bias"].params["bias_range"] = R.ENCODER_BIAS
    cfg.events["base_com"].params["ranges"] = R.TORSO_COM_RANGE

    def alpha(r):
        return tuple(math.log(x) / 2.0 for x in r)

    cfg.events["randomize_mass_inertia"].params["alpha_range"] = alpha(R.TORSO_MASS_RANGE)
    cfg.events["randomize_leg_mass"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(r"[lr]_thigh", r"[lr]_shank")),
            "alpha_range": alpha(LEG_MASS_RANGE),
        },
    )


def _real_signals(cfg: ManagerBasedRlEnvCfg, action_cfg_cls) -> None:
    cfg.actions["joint_pos"] = action_cfg_cls(**vars(cfg.actions["joint_pos"]))
    actor = cfg.observations["actor"].terms
    for name, func in (
        ("joint_pos", microduck_mdp.qdd_measured_joint_pos),
        ("joint_vel", microduck_mdp.qdd_measured_joint_vel),
    ):
        actor[name].func = func
        actor[name].params = {}


def make_qdd_biped_getup_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = A.make_qdd_biped_getup_chain_arms_env_cfg(play=play)
    _real_robot(cfg, play)
    _real_signals(cfg, microduck_mdp.QddRealGetupReferenceActionCfg)
    cfg.events["reset_getup"].params["clamp_joints"] = True  # library falls: arms up to -3.3 rad
    return cfg


def make_qdd_biped_jump_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = A.make_qdd_biped_jump_armswing_env_cfg(play=play)
    _real_robot(cfg, play)
    _real_signals(cfg, microduck_mdp.QddRealSkillReferenceActionCfg)
    return cfg


def build_getup_real_policy_io() -> dict:
    io = R.set_real_actuators(A.build_getup_chain_arms_policy_io())
    io["task"] = GETUP_REAL_TASK_ID
    return io


def build_jump_real_policy_io(spec: dict | None = None) -> dict:
    io = R.set_real_actuators(A.build_jump_armswing_policy_io(spec))
    io["task"] = JUMP_REAL_TASK_ID
    return io


def real_skill_policy_io_onnx_metadata(task: str, spec: dict | None = None) -> dict[str, str]:
    import hashlib

    io = build_getup_real_policy_io() if task == GETUP_REAL_TASK_ID else build_jump_real_policy_io(spec)
    text = json.dumps(io, indent=2) + "\n"
    out = {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    if spec is not None and "_text" in spec:
        out["skill_spec"] = spec["_text"]
    return out
