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
  - joint zeros off by up to 0.03 rad, torso mass / CoM as in the walking tasks, and the
    legs remade on 2026-12-28 (R.LEG_INERTIALS) within LEG_MASS_RANGE.
The jump since its second run also has the controller's gravity filter, a longer delay, the residual's
ramp over the policy step and the entry from the walking pose (JUMP_* below).

The get-up's references are new too (scripts/qdd_getup_search/real_cem.py, searched on this
robot): chain4's kip from the back needs torque the lowered gains do not give, and its roll the
arms at -3.3 rad. Now it goes from the front (hands and knees, hands and feet, squat, stand);
from the back it first rolls onto the front.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import qdd_biped_arms as A
from mjlab_microduck.tasks import qdd_biped_real as R
from mjlab_microduck.tasks.qdd_biped_velocity_env_cfg import NUM_STEPS_PER_ENV

GETUP_REAL_TASK_ID = "Mjlab-Getup-Chain-QddBipedArmsReal"
JUMP_REAL_TASK_ID = "Mjlab-Skill-Hop-ArmSwing-QddBipedArmsReal"
GETUP_REAL_EXPERIMENT = "qdd_getup_real"
DANCE_REAL_TASK_ID = "Mjlab-Skill-Dance-QddBipedArmsReal"  # v2.0 only
DANCE_REAL_EXPERIMENT = "qdd_dance_real"
JUMP_REAL_EXPERIMENT = "qdd_jump_real"

# Target -> motor, measured as target -> encoder reading with scripts/joint_response.py against the robo
# repo's sim_bridge/tools/response_check.py (2026-12-28): 5-15 ms brackets the controller on the
# robot-like simulation (the flex and the ramps are modelled apart). 6-12 ms missed the soft legs;
# the 10-22 ms of jump run 2 was 7 ms too slow on average.
COMMAND_DELAY_S = (0.005, 0.015)
JUMP_ENTRY_FADE_S = 0.4  # robot.toml [skills] entry_fade_s
# the walking pose minus the jump's: the controller fades exactly this out (start_pose_noise: how the
# robot really stands)
JUMP_START_OFFSET = {r".*_hip_pitch": 0.1927, r".*_knee": -0.3854, r".*_ankle_pitch": 0.1927}  # rad
JUMP_ACTION_RATE_SCALE = 2.0
JUMP_FLEX_V2 = (150.0, 600.0)  # Nm/rad
JUMP_PUSH_INTERVAL_S = (1.9, 3.5)
# v2.0's first get-up run (1,200 iterations) stayed at the push-off with the arms: the EduLite 05 at the shoulders
# are at their 6 Nm there, and with an empty battery (38 V) and 0.8 of the maker's curve nothing found gets up.
# So the get-up is for a battery at least half full; the controller has to check that before it starts one.
GETUP_V_RANGE_V2 = (42.0, 49.0)
GETUP_STRENGTH_V2 = (0.88, 1.05)
# Runs 1 and 2 (noise 0.3 growing to 0.6 - 0.9, reverse curriculum) got worse than their own reference: replayed alone
# it stands 6 / 20 falls and 16 / 20 of the starts along it, model_1000 of run 2 stood 0 and 11 with no noise, and
# 0.15 of noise on the reference alone leaves 0 / 20. The push-off and the flip do not survive the exploration. So:
# noise that the reference survives (0.05: 5 / 20 falls), hardly any pull to more of it, all starts from the first
# iteration (the reference stands from them already) and a horizon that reaches from the push-off to standing (4 s).
GETUP_INIT_STD_V2 = 0.07
GETUP_ENTROPY_V2 = 2.0e-4
GETUP_GAMMA_V2 = 0.997
# The controller's lower limits of the arms: no mechanical stop there (R.ARM_FREE_RANGE), so a
# hand that is leaned on can push the arm beyond; 0.2 rad further is a joint-limit fault.
ARM_LOWER = {r".*_shoulder_pitch": R.SHOULDER_FORWARD, r".*_elbow": 0.0}  # rad
ARM_LOWER_FAULT_MARGIN = 0.2  # rad (robot.toml limit_fault_margin)
ARM_LOWER_FAULT_FROM_IT = 500  # iterations: only the cost before
ARM_LOWER_WEIGHT = -5.0
# The dance (v2.0, 2027-01-01): both soles on the floor, scripts/qdd_v2_dance.py. Alone its table falls in 3 of 4 simulated
# robots, so the policy is there for the balance; the arms are half of the show and are tracked closer than the jump's.
DANCE_ARM_STD = 0.25  # rad
DANCE_ARM_WEIGHT = 3.0
DANCE_INIT_STD = 0.2
# CAN delay per joint. With exactly the robot of robo's flex A and B (joint_response.py against response_check.py), the
# walking tasks' delays left hip pitch and knee 5 ms (and hip roll) ahead of the controller (they were matched at 5 ms
# steps, here 2.5 ms), and the jump's 5 - 15 ms left the arms 9 ms behind; the ankle needs both ends.
DANCE_DELAY_S = {
    "hip_roll": (0.005, 0.01), "hip_pitch": (0.005, 0.01), "knee": (0.005, 0.01), "hip_yaw": (0.0, 0.005),
    "ankle_pitch": (0.0, 0.015), "shoulder_pitch": (0.0, 0.005), "elbow": (0.0, 0.005),
}  # fmt: skip
DANCE_PUSH_INTERVAL_S = (3.0, 6.0)
# v1.1 has no choreography of its own: a spec that stands still, under the recorded dances (qdd_biped_track.py)
DANCE_BASE_SPEC = rc.qdd_v2.DANCE_SPEC if rc.V2 else "still"
GETUP_EPISODE_S = 12.0  # roll 4-5 s + get-up 3.5 s, then standing
GETUP_KIND_PROBS = {"push": 0.2, "stride": 0.2, "drop": 0.2, "crouch": 0.1, "path": 0.3}
LEG_MASS_RANGE = (0.95, 1.1)  # thigh and shank around R.LEG_INERTIALS: printed parts, screws, spare wire


def _real_robot(cfg: ManagerBasedRlEnvCfg, play: bool, free_arms: bool = False) -> None:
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
            if not rc.V2:  # v2.0: the gains of robot/qdd_v2.py are already in
                new["damping"] = R.ANKLE_KD if a.motor == rc.ANKLE_MOTOR else R.LEG_KD
        acts.append(replace(a, **new))
    robot.articulation = replace(robot.articulation, actuators=tuple(acts))
    robot.spec_fn = partial(R._real_spec, robot.spec_fn, arm_joint_kd, free_arms)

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
            kp_range=(1.0, 1.0), kd_range=(1.0, 1.0), stiffness_range=(400.0, 400.0) if rc.V2 else (150.0, 150.0),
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


def _filtered_gravity(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    """The gravity direction of the controller's filter instead of the true one."""
    cfg.actions["joint_pos"].gravity_filter_kp = (1.0, 1.0) if play else R.GRAVITY_FILTER_KP
    g = cfg.observations["actor"].terms["projected_gravity"]
    g.func = microduck_mdp.qdd_estimated_gravity
    g.params = {"max_angle_deg": g.params.get("max_angle_deg", 0.0)}


def make_qdd_biped_getup_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = A.make_qdd_biped_getup_chain_arms_env_cfg(play=play)
    _real_robot(cfg, play, free_arms=True)
    _real_signals(cfg, microduck_mdp.QddRealGetupReferenceActionCfg)
    act = cfg.actions["joint_pos"]
    act.demo_path = str(rc.QDD_GETUP_REAL_DEMO_NPZ)
    act.roll_path = str(rc.QDD_GETUP_REAL_ROLL_NPZ)
    act.roll_start_face = "supine"
    act.target_lower = dict(ARM_LOWER)
    act.controller_targets = True
    _filtered_gravity(cfg, play)
    cfg.rewards["arms_past_limit"] = RewardTermCfg(
        func=microduck_mdp.joints_past_lower_cost, weight=ARM_LOWER_WEIGHT, params={"limits": dict(ARM_LOWER)}
    )
    if not play:
        cfg.terminations["arm_limit_fault"] = TerminationTermCfg(
            func=microduck_mdp.joints_past_lower,
            params={
                "limits": dict(ARM_LOWER),
                "margin": ARM_LOWER_FAULT_MARGIN,
                "from_step": ARM_LOWER_FAULT_FROM_IT * NUM_STEPS_PER_ENV,
            },
        )
    if rc.V2:
        for ev in cfg.events.values():
            if "v_bus_range" in ev.params:
                ev.params.update(v_bus_range=GETUP_V_RANGE_V2, strength_range=GETUP_STRENGTH_V2)
    cfg.episode_length_s = GETUP_EPISODE_S
    reset = cfg.events["reset_getup"].params  # (its library is inside ARM_LOWER already)
    reset["states_path"] = str(rc.QDD_GETUP_REAL_STATES_NPZ)
    reset["kind_probs"] = dict(GETUP_KIND_PROBS)
    reset["frontiers"] = {"path": reset["frontiers"]["path"]}
    if "path_frontier" in cfg.curriculum:
        cfg.curriculum["path_frontier"].params["steps"] = {}
    if rc.V2 and "path" in reset["frontiers"]:
        reset["frontiers"] = {"path": {**reset["frontiers"]["path"], "start": 100.0}}  # s: past its end = every start
    return cfg


def make_qdd_biped_jump_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = A.make_qdd_biped_jump_armswing_env_cfg(play=play)
    _real_robot(cfg, play)
    _real_signals(cfg, microduck_mdp.QddRealSkillReferenceActionCfg)
    act = cfg.actions["joint_pos"]
    act.residual_ramp = True
    _filtered_gravity(cfg, play)
    act.entry_fade_s = JUMP_ENTRY_FADE_S
    sk = cfg.commands["skill"]
    sk.start_pose_offset = dict(JUMP_START_OFFSET)
    if rc.V2:
        sk.leg_segment_m = 0.5 * (rc.qdd_v2.THIGH + rc.qdd_v2.SHANK)
        if not play:
            # Run 1 stood after the landing here and fell 4 / 4 on the controller once the legs flexed (400 / 210
            # Nm/rad, hips and knees; rigid legs were fine): train around those, not mostly above them
            cfg.events["randomize_flex_gains"].params["stiffness_range"] = JUMP_FLEX_V2
            # pushes after the landing (1.74 s) instead of 3 - 6 s, when the skill was nearly over
            cfg.events["push_robot"].interval_range_s = JUMP_PUSH_INTERVAL_S
        # it flew 20 cm instead of the planned 11 and landed 0.13 s late: nothing for more than the plan
        cfg.rewards["foot_clearance"].params["cap"] = 1.0
    if play:
        (sk.start_pose_scale, sk.start_pose_noise) = ((1.0, 1.0), 0.0)
    cfg.rewards["action_rate_l2"].weight *= JUMP_ACTION_RATE_SCALE
    if not play:
        # the 32 A of the first jump tasks was the old hot-swap trip; it is 48.5 A now
        # (robo PR #49) and the controller limits at 42 A
        cfg.terminations["bus_overcurrent"].params["limit_a"] = A.GETUP_BUS_LIMIT_A
    return cfg


def make_qdd_biped_dance_real_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """A skill without a flight on a reference table: the legs' table and the arms' keys plus a residual."""
    from mjlab_microduck.tasks.qdd_biped_skill_env_cfg import make_qdd_biped_skill_env_cfg

    cfg = A.add_arms_to_env_cfg(make_qdd_biped_skill_env_cfg(DANCE_BASE_SPEC, play=play), policy_arms=True)
    A._set_arm_home(cfg)
    _real_robot(cfg, play)
    robot = cfg.scene.entities["robot"]  # the walking tasks' softer hips, and the rotors swing behind the flex
    dt = cfg.sim.mujoco.timestep
    acts = []
    for a in robot.articulation.actuators:
        name = a.target_names_expr[0]
        delay = DANCE_DELAY_S[name.split("_", 1)[1]] if rc.V2 else COMMAND_DELAY_S
        lo, hi = (int(round(s / dt)) for s in ((sum(delay) / 2,) * 2 if play else delay))
        acts.append(replace(a, stiffness=R._walk_kp(name, a.stiffness), delay_min_lag=lo, delay_max_lag=hi))
    robot.articulation = replace(robot.articulation, actuators=tuple(acts))
    if rc.V2 and not play:
        R._draw_armature(cfg)
    R._rotors(cfg, play)
    _real_signals(cfg, microduck_mdp.QddRealSkillReferenceActionCfg)
    act = cfg.actions["joint_pos"]
    act.residual_ramp = True
    act.entry_fade_s = JUMP_ENTRY_FADE_S
    act.extra_keys = dance_arm_keys() if rc.V2 else None
    _filtered_gravity(cfg, play)
    sk = cfg.commands["skill"]
    sk.start_pose_offset = dict(JUMP_START_OFFSET)
    if rc.V2:
        sk.leg_segment_m = 0.5 * (rc.qdd_v2.THIGH + rc.qdd_v2.SHANK)
    sk.rsi_action_name = "joint_pos"
    if play:
        cfg.viewer.azimuth = 150.0  # from the front: the arms and the twist show
        (sk.start_pose_scale, sk.start_pose_noise) = ((1.0, 1.0), 0.0)
    else:
        cfg.events["push_robot"].interval_range_s = DANCE_PUSH_INTERVAL_S
        cfg.terminations["bus_overcurrent"].params["limit_a"] = A.GETUP_BUS_LIMIT_A
    cfg.rewards["balance"].params["command_name"] = "skill"
    cfg.rewards["action_rate_l2"].weight *= JUMP_ACTION_RATE_SCALE
    cfg.rewards["arm_swing"] = RewardTermCfg(
        func=microduck_mdp.skill_extra_ref_tracking,
        weight=DANCE_ARM_WEIGHT,
        params={"std": DANCE_ARM_STD, "joint_names": tuple(rc.QDD_ARM_JOINT_NAMES)},
    )
    return cfg


def dance_arm_keys() -> dict:
    """joint -> ((t_s, rad), ...) of the dance"""
    d = json.loads((rc.qdd_v2.DIR / "skills" / f"{rc.qdd_v2.DANCE_SPEC}_arms.json").read_text())
    return {n: tuple((float(t), float(q)) for t, q in ks) for n, ks in d["keys"].items()}


def build_dance_real_policy_io(spec: dict | None = None) -> dict:
    from mjlab_microduck.tasks import qdd_skill
    from mjlab_microduck.tasks.qdd_biped_skill_env_cfg import build_skill_policy_io

    spec = spec or qdd_skill.load_spec(DANCE_BASE_SPEC)
    io = A.extend_policy_io_with_arms(build_skill_policy_io(spec), DANCE_REAL_TASK_ID, A._arm_walk_default())
    io = R.set_real_actuators(io)
    acts = io["actuators"]
    acts["kp_nm_per_rad"] = [R._walk_kp(n, kp) for n, kp in zip(acts["joint_order"], acts["kp_nm_per_rad"])]
    if not rc.V2:
        return io
    io["arm_swing"] = {
        "keys": {n: [list(k) for k in ks] for n, ks in dance_arm_keys().items()},
        "rule": "as the jump's: smoothstep from key to key, the velocity target its derivative, plus action_scale * "
        "residual_scale(t) * action",
    }
    return io


def build_getup_real_policy_io() -> dict:
    io = R.set_real_actuators(A.build_getup_chain_arms_policy_io())
    io["task"] = GETUP_REAL_TASK_ID
    order = io["action"]["joint_order"]
    ref, old = io["reference"], io["reference"]["roll"]
    ref.update(_table(rc.QDD_GETUP_REAL_DEMO_NPZ, order))
    ref["roll"] = {
        **_table(rc.QDD_GETUP_REAL_ROLL_NPZ, order),
        "start_face": "supine",
        "when": "the torso lies on its back at the start: torso x axis pointing up, i.e. "
        "2 (x z - w y) >= 0 for the torso quaternion (w, x, y, z)",
        "rule": old["rule"],
    }
    io["getup"]["episode_length_s"] = GETUP_EPISODE_S
    io["getup"]["note"] = "from the back: the roll stage onto the front first, then the get-up from the front"
    return io


def _table(path, order: list[str]) -> dict:
    """prep_s / keys_rad / durs_s / t_end_s of a reference npz, joints in ``order``."""
    import numpy as np

    f = np.load(path)
    idx = [[str(n) for n in f["joint_names"]].index(n) for n in order]
    durs = [float(x) for x in f["ref_durs_s"]]
    prep = float(f["ref_prep_s"])
    return {
        "prep_s": prep,
        "keys_rad": [[float(v) for v in k[idx]] for k in f["ref_keys"]],
        "durs_s": durs,
        "t_end_s": prep + sum(durs),
    }


def build_jump_real_policy_io(spec: dict | None = None) -> dict:
    io = R.set_real_actuators(A.build_jump_armswing_policy_io(spec))
    io["task"] = JUMP_REAL_TASK_ID
    return io


def real_skill_policy_io_onnx_metadata(task: str, spec: dict | None = None) -> dict[str, str]:
    import hashlib

    if task == GETUP_REAL_TASK_ID:
        io = build_getup_real_policy_io()
    else:
        io = (build_dance_real_policy_io if task == DANCE_REAL_TASK_ID else build_jump_real_policy_io)(spec)
    text = json.dumps(io, indent=2) + "\n"
    out = {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    if spec is not None and "_text" in spec:
        out["skill_spec"] = spec["_text"]
    return out
