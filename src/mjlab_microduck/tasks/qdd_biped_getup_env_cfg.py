"""QDD biped get-up after a fall — Mjlab-Getup-QddBiped.

The robot starts LYING STILL on a flat floor in a pose a real fall leaves it in
(robot/qdd_biped/getup_states.npz from scripts/qdd_getup_states.py: falls with
the controller's fall check -> damping mode, simulated to rest; pushed while
standing, while walking, and odd drops) and has to stand up into the default
walking pose and stay there. 10% of resets start already standing.

On the robot (controller): walking -> fall detected -> damping until the robot
lies still -> this policy -> standing in the default pose -> walking policy.
Its own policy_io (robot/qdd_biped/policy_io_getup.json, kind "getup"): the
walking obs WITHOUT command and gait phase (36-D), action scale GETUP_ACTION_SCALE.

Recipe notes (AGENTS.md "Reward design"):
  - no reward is paid for a bad state: the get-up is driven by potential-based
    shaping (getup_progress: Delta of uprightness + torso height, unfarmable)
    plus a multiplicative standing term (upright x height x feet down), and
    once standing, still-torso and default-pose terms,
  - the path is free (no keyframes); violence is priced by a torso angular-
    velocity cap, body-on-floor impact forces, torque and action-rate costs,
  - the knee_max(hip_pitch) cost of the walking task stays (hardware stop),
  - collision model with friction for every part (robot/qdd_biped_constants.py
    get_qdd_biped_getup_robot_cfg): motor housings and the rabbit top added.
No arms: whether this robot CAN get up from every pose (on its back above all)
is what training finds out; the per-kind success is logged
(Metrics/getup_stood_frac, and scripts/eval_qdd_getup.py).
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.robot import qdd_v2
from mjlab_microduck.robot.qdd_biped_constants import (
    QDD_GETUP_STATES_NPZ,
    STAND_BASE_Z,
    TORSO_BODY,
    get_qdd_biped_getup_robot_cfg,
    getup_scene_spec_fn,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.qdd_biped_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    make_qdd_biped_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

TASK_ID = "Mjlab-Getup-QddBiped"

# getup4: 12 s (was 8). The found supine get-up (roll to the front, then the
# prone get-up) takes ~10 s at demo speed.
# getup9: 16 s. The robust demos (scripts/qdd_getup_search/robust*.py) start
# with a 1 s ramp of the joints to a prep pose; supine is ~12.6 s in all.
EPISODE_LENGTH_S = 16.0
# Action = offset from the default pose x scale. Getting up needs the whole
# joint range (hip pitch -100 deg, knee 120 deg vs default -22.5 / 45 deg):
# with the walking 0.25 rad that is an action of ~5; 0.5 halves it.
# getup1/2 (0.5) never got up from a real fall; the get-up found by the keyframe
# search (scripts/qdd_getup_search/) drives hip pitch to -100 deg (action
# ~2.7 at 0.5): 0.75 makes it reachable with the usual action magnitudes.
GETUP_ACTION_SCALE = 0.75
STANDING_START_PROB = 0.1
# Start mix (library kinds). getup2: crouch 31 % stood, real falls 0 %. "path"
# = states along the found get-up WITH velocities (reverse curriculum on a
# motion known to work), so it gets the largest share.
# getup3: path 35 % stood (from the late, nearly standing part of the motion),
# real falls 0 %: the path starts follow a reverse curriculum (below). The
# probabilities are per kind (getup1-3 weighed them per state, so kinds with
# more states got more).
# getup4: the path frontier passed the prone demo start (stood from there) and
# stalled 1.6 s before the end of the supine roll; real falls still 0 %. So
# getup5 adds "bridge" starts between each demo start and the real falls of the
# same face (alpha 0 = demo start .. 1 = real fall), each with its own frontier.
GETUP_KIND_PROBS = {
    "push": 0.1,
    "stride": 0.05,
    "drop": 0.05,
    "crouch": 0.1,
    "path": 0.35,
    "bridge_prone": 0.2,
    "bridge_supine": 0.15,
}
# Reverse curricula (getup_path_frontier). Path: start with the last
# PATH_FRONTIER_START_S of the demo, move PATH_FRONTIER_STEP_S back toward
# lying on the floor whenever PATH_PROMOTE_AT of the band starts (the last
# PATH_BAND_S before the frontier) end the episode standing. Bridges: alpha
# from BRIDGE_START toward 1 (the real fall) by BRIDGE_STEP.
PATH_FRONTIER_START_S = 1.0
PATH_FRONTIER_STEP_S = 0.5
PATH_BAND_S = 0.5
BRIDGE_START = 0.1
BRIDGE_STEP = 0.1
BRIDGE_BAND = 0.1
PATH_PROMOTE_AT = 0.5
PATH_PROMOTE_WINDOW = 256  # band episodes per decision

# Standing (getup_standing): torso height at the default pose = STAND_BASE_Z.
STAND_UP_SCALE = 0.05  # exp(-(1 - cos tilt) / s): 10 deg -> 0.74, 20 deg -> 0.30
STAND_Z_STD = 0.06  # m
JOINT_TORQUES_WEIGHT = -1.0e-4
LYING_Z = 0.05  # m, torso origin height lying flat (getup_progress zero)

# Weights. Progress pays at most ~2 x PROGRESS_WEIGHT over a whole get-up;
# standing pays STANDING_WEIGHT per step (~400 steps of an 8 s episode).
PROGRESS_WEIGHT = 20.0
STANDING_WEIGHT = 3.0
STAND_STILL_WEIGHT = 1.0
STAND_POSE_WEIGHT = 1.5
STAND_POSE_STD = 0.25  # rad, sqrt of the summed squared joint errors

# Following the found get-up in time (getup_demo_tracking). getup1-5: from
# lying still the policy never started the 0.6 s flip that begins the get-up
# (it raises neither height nor uprightness, so getup_progress pays nothing);
# getup4/5 stood only from states already moving along the demo. A guide, not
# the goal: per step at most DEMO_TRACK_WEIGHT (~0.5 x the standing pay),
# lowered once the get-up exists so the policy can improve on the demo.
# getup6/7 (std 1.0 / 0.5, weight 1.5): the score stayed at the do-nothing
# level (0.07). With the initial action noise the summed squared joint error is
# ~5 rad^2, so exp(-5 / 1.0) ~ 0: the current policy scored nothing and had no
# gradient. Wider kernels, a larger weight (AGENTS.md: pick stds wide enough
# that the current policy scores visibly).
DEMO_TRACK_WEIGHT = 3.0
DEMO_TRACK_LATE_WEIGHT = 1.0
DEMO_TRACK_LATE_ITER = 1500
DEMO_TRACK_STD_Q = 2.5  # rad, sqrt of the summed squared joint errors
DEMO_TRACK_STD_G = 1.0  # torso gravity direction (unit vector) error
# getup9: the demos are the robust get-ups (scripts/qdd_getup_search/robust.py,
# robust_supine.py, export_robust.py). Open loop in mjlab they stand from 49/64
# real falls (64/64 with one retry; train DR: 58/64 within three tries). They
# begin in a prep pose: a real fall first ramps its joints there for 1 s, so a
# lying start follows the demo after alpha x DEMO_PREP_S.
DEMO_PREP_S = 1.0
# Attempt taxes off while the get-up is discovered (AGENTS.md). Measured on the
# lying starts with the initial noise (CPU, getup7 cfg): torso_ang_vel -0.43,
# knee_limit -0.15, self_collisions -0.07 per episode against +0.03 from
# tracking: "lie still" won. These weights x the stage factor below.
PENALTY_RAMP = ((0, 0.0), (600, 0.25), (1000, 1.0))  # (iteration, factor)
RAMPED_PENALTIES = ("torso_ang_vel", "knee_limit", "self_collisions", "body_impact", "dof_pos_limits", "joint_torques")
INIT_ACTION_STD = 0.6  # getup1-7: 1.0 (white noise x 0.75 rad thrashes the lying robot)

# Violence / hardware.
TORSO_ANG_VEL_LIMIT = 7.0  # rad/s, cost above (the found get-up swings the torso at up to 6 rad/s)
TORSO_ANG_VEL_WEIGHT = -0.5
BODY_IMPACT_THRESHOLD = 150.0  # N per part; standing on two soles is ~65 N
BODY_IMPACT_WEIGHT = -0.5
BODY_FRICTION_RANGE = (0.3, 1.0)  # PA12 / TPU on tiles .. carpet
# Knee past knee_max(hip_pitch): the knee_limit COST (-10 / rad / step) keeps it
# near the stop; the episode ends only far beyond it. Run getup1 (0.3 rad) ended
# ~1/3 of the episodes here before any get-up was found (stood 15 %): a deep
# knee fold is what getting up needs, so the explorer must survive touching it.
KNEE_LIMIT_TERMINATION_TOL = 0.6  # rad
if qdd_v2.V2:  # mochi v2.0: lengths x1.665, weight x1.55, torques x2.58
    STAND_Z_STD, BODY_IMPACT_THRESHOLD = 0.10, 230.0
    JOINT_TORQUES_WEIGHT = JOINT_TORQUES_WEIGHT / qdd_v2.TORQUE**2

# Play / export video: these library states in this order, one per env.
PLAY_EPISODE_S = 14.0


def make_qdd_biped_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_qdd_biped_velocity_env_cfg(play=False)

    # --- Scene -------------------------------------------------------------------
    cfg.scene.entities = {"robot": get_qdd_biped_getup_robot_cfg()}
    cfg.scene.spec_fn = getup_scene_spec_fn
    feet_ground_cfg = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    self_collision_cfg = next(s for s in cfg.scene.sensors if s.name == "self_collision")
    body_floor_cfg = ContactSensorCfg(
        name="body_floor_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(?!(l|r)_foot_collision$).*_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=4,  # = decimation: peak over the substeps
    )
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, body_floor_cfg)
    cfg.episode_length_s = EPISODE_LENGTH_S
    # Lying robots: many simultaneous contacts (torso + motors + legs).
    cfg.sim.nconmax = 80
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30

    # --- Actions -------------------------------------------------------------------
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = GETUP_ACTION_SCALE

    # --- Commands: none (the gait clock and twist are walking-only) ----------------
    cfg.commands = {}

    # --- Observations: walking actor without command / gait phase (36-D) ------------
    actor = cfg.observations["actor"].terms
    critic = cfg.observations["critic"].terms
    for name in ("command", "gait_phase"):
        actor.pop(name, None)
        critic.pop(name, None)
    for name in ("foot_height", "foot_air_time"):  # need the foot height sensor / clock
        critic.pop(name, None)
    critic["root_height"] = ObservationTermCfg(func=microduck_mdp.qdd_root_height_obs)
    critic["body_contact"] = ObservationTermCfg(
        func=mdp.foot_contact, params={"sensor_name": body_floor_cfg.name}
    )

    # --- Rewards ---------------------------------------------------------------------
    keep = {"action_rate_l2", "joint_torques", "dof_pos_limits", "self_collisions", "knee_limit"}
    cfg.rewards = {k: v for k, v in cfg.rewards.items() if k in keep}
    cfg.rewards["action_rate_l2"].weight = -0.01  # ramped by the curriculum below
    cfg.rewards["joint_torques"].weight = JOINT_TORQUES_WEIGHT
    sense = {"stand_z": STAND_BASE_Z, "sensor_name": feet_ground_cfg.name}
    cfg.rewards["getup_progress"] = RewardTermCfg(
        func=microduck_mdp.getup_progress,
        weight=PROGRESS_WEIGHT,
        params={"stand_z": STAND_BASE_Z, "z_low": LYING_Z},
    )
    cfg.rewards["standing"] = RewardTermCfg(
        func=microduck_mdp.getup_standing,
        weight=STANDING_WEIGHT,
        params={**sense, "up_scale": STAND_UP_SCALE, "z_std": STAND_Z_STD},
    )
    cfg.rewards["stand_still"] = RewardTermCfg(
        func=microduck_mdp.getup_stand_still, weight=STAND_STILL_WEIGHT, params=dict(sense)
    )
    cfg.rewards["stand_pose"] = RewardTermCfg(
        func=microduck_mdp.getup_stand_pose,
        weight=STAND_POSE_WEIGHT,
        params={**sense, "std": STAND_POSE_STD},
    )
    cfg.rewards["demo_tracking"] = RewardTermCfg(
        func=microduck_mdp.getup_demo_tracking,
        weight=DEMO_TRACK_WEIGHT,
        params={"std_q": DEMO_TRACK_STD_Q, "std_g": DEMO_TRACK_STD_G, "prep_s": DEMO_PREP_S},
    )
    cfg.rewards["torso_ang_vel"] = RewardTermCfg(
        func=microduck_mdp.torso_ang_vel_excess,
        weight=TORSO_ANG_VEL_WEIGHT,
        params={"limit": TORSO_ANG_VEL_LIMIT},
    )
    cfg.rewards["body_impact"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost,
        weight=BODY_IMPACT_WEIGHT,
        params={"sensor_name": body_floor_cfg.name, "threshold": BODY_IMPACT_THRESHOLD},
    )

    # --- Terminations: only the time limit, NaN and the knee stop ---------------------
    cfg.terminations = {
        "time_out": cfg.terminations["time_out"],
        "nan_state": cfg.terminations["nan_state"],
        "knee_limit": TerminationTermCfg(
            func=microduck_mdp.qdd_knee_limit_exceeded,
            params={"tolerance": KNEE_LIMIT_TERMINATION_TOL},
        ),
    }

    # --- Events ----------------------------------------------------------------------
    for name in ("reset_base", "reset_robot_joints", "push_robot"):
        cfg.events.pop(name, None)
    cfg.events = {
        "reset_getup": EventTermCfg(
            func=microduck_mdp.reset_from_getup_states,
            mode="reset",
            params={
                "states_path": str(QDD_GETUP_STATES_NPZ),
                "standing_prob": STANDING_START_PROB,
                "kind_probs": GETUP_KIND_PROBS,
                "frontiers": {
                    "path": {"start": PATH_FRONTIER_START_S, "band": PATH_BAND_S},
                    "bridge_prone": {"start": BRIDGE_START, "band": BRIDGE_BAND},
                    "bridge_supine": {"start": BRIDGE_START, "band": BRIDGE_BAND},
                },
            },
        ),
        **cfg.events,
    }
    cfg.events["body_friction"] = EventTermCfg(
        mode="startup",
        func=deepcopy(cfg.events["foot_friction"].func),
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(r"^(?!(l|r)_foot_collision$).*_collision$",)),
            "operation": "abs",
            "ranges": BODY_FRICTION_RANGE,
            "shared_random": True,
        },
    )

    # --- Curricula -----------------------------------------------------------------
    penalty_base = {name: cfg.rewards[name].weight for name in RAMPED_PENALTIES}
    for name in RAMPED_PENALTIES:  # reward_weight applies a stage only after its step
        cfg.rewards[name].weight = penalty_base[name] * PENALTY_RAMP[0][1]
    cfg.curriculum = {
        "path_frontier": CurriculumTermCfg(
            func=microduck_mdp.getup_path_frontier,
            params={
                "stand_z": STAND_BASE_Z,
                "sensor_name": feet_ground_cfg.name,
                "step_s": PATH_FRONTIER_STEP_S,
                "steps": {"bridge_prone": BRIDGE_STEP, "bridge_supine": BRIDGE_STEP},
                "promote_at": PATH_PROMOTE_AT,
                "window": PATH_PROMOTE_WINDOW,
            },
        ),
        "demo_tracking_weight": CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "demo_tracking",
                "weight_stages": [
                    {"step": 0, "weight": DEMO_TRACK_WEIGHT},
                    {"step": DEMO_TRACK_LATE_ITER * NUM_STEPS_PER_ENV, "weight": DEMO_TRACK_LATE_WEIGHT},
                ],
            },
        ),
        **{
            f"{name}_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": name,
                    "weight_stages": [
                        {"step": it * NUM_STEPS_PER_ENV, "weight": penalty_base[name] * f}
                        for it, f in PENALTY_RAMP
                    ],
                },
            )
            for name in RAMPED_PENALTIES
        },
        # Smoothness only after the get-up exists (AGENTS.md: no attempt-tax
        # while a hard skill is being discovered).
        "action_rate_weight": CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": -0.01},
                    {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.03},
                    {"step": 2000 * NUM_STEPS_PER_ENV, "weight": -0.06},
                ],
            },
        ),
    }

    cfg.viewer.body_name = TORSO_BODY
    cfg.viewer.distance = 1.6

    if play:
        _make_play_nominal(cfg)
    return cfg


def _make_play_nominal(cfg: ManagerBasedRlEnvCfg) -> None:
    """Nominal robot, no DR / noise, a fixed library state per env, a reset every
    PLAY_EPISODE_S (the video shows one get-up per episode)."""
    from dataclasses import replace

    cfg.episode_length_s = PLAY_EPISODE_S
    cfg.curriculum = {}
    for name in (
        "base_com",
        "encoder_bias",
        "foot_friction",
        "foot_solref",
        "body_friction",
        "randomize_mass_inertia",
        "randomize_pd_gains",
        "randomize_effort_limits",
        "randomize_armature",
        "randomize_joint_friction",
    ):
        cfg.events.pop(name, None)
    cfg.events["reset_getup"].params["fixed_order"] = True
    actor = cfg.observations["actor"]
    actor.enable_corruption = False
    for term in actor.terms.values():
        term.delay_min_lag = term.delay_max_lag = 0
    for name in ("base_ang_vel", "projected_gravity"):
        if "max_angle_deg" in actor.terms[name].params:
            actor.terms[name].params["max_angle_deg"] = 0.0
    actor.terms["joint_pos"].params["biased"] = False
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    robot.articulation = replace(
        art, actuators=tuple(replace(a, delay_min_lag=1, delay_max_lag=1) for a in art.actuators)
    )


QddBipedGetupRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": INIT_ACTION_STD, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # No mirror loss (getup1-6 had it): it makes the policy left/right
        # symmetric, pi(mirror s) = mirror pi(s), so from a symmetric lying pose
        # it can only push both legs alike, and every get-up found starts with
        # one leg kicking (getup4-6 stood only from states already moving
        # asymmetrically). AGENTS.md: never for asymmetric tasks.
        symmetry_cfg=None,
    ),
    wandb_project="mjlab_qdd_biped",
    experiment_name="qdd_biped_getup",
    run_name="qdd_biped_getup",
    save_interval=250,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=3_000,
)


# =============================================================================
# Policy I/O contract for the controller (robot/qdd_biped/policy_io_getup.json).
# Regenerate after an obs / action / gain change with
#   uv run python -m mjlab_microduck.tasks.qdd_biped_getup_env_cfg
# tests/test_qdd_getup.py checks the file against this function and the env.
# =============================================================================
GETUP_DONE = {
    # The controller hands over to standing / walking once ALL of these hold
    # for hold_s (the get-up reward's "standing" in numbers).
    "max_tilt_deg": 12.0,
    "max_joint_err_rad": 0.25,
    "max_gyro_rad_s": 0.5,
    "hold_s": 0.5,
}
GETUP_START = {
    # Start only when the robot lies still (the fallen-state library is
    # robots at rest), in damping mode.
    "max_gyro_rad_s": 0.3,
    "still_s": 1.0,
    "min_tilt_deg": 30.0,
}


def build_getup_policy_io() -> dict:
    from mjlab_microduck.tasks.qdd_biped_velocity_env_cfg import _ACTOR_OBS_SPEC, build_policy_io

    io = build_policy_io()
    cfg = make_qdd_biped_getup_env_cfg(play=True)
    terms, start = [], 0
    for name in cfg.observations["actor"].terms:
        spec = _ACTOR_OBS_SPEC[name]
        terms.append({"name": name, "start": start, **spec})
        start += spec["size"]
    io["task"] = TASK_ID
    io["kind"] = "getup"
    io["onnx"]["input"]["shape"] = [1, start]
    io["action"]["scale"] = float(GETUP_ACTION_SCALE)
    io["observation"]["dim"] = start
    io["observation"]["terms"] = terms
    io.pop("gait_clock", None)
    io.pop("commands", None)
    io["getup"] = {
        "episode_length_s": EPISODE_LENGTH_S,
        "start": dict(GETUP_START),
        "done": dict(GETUP_DONE),
        "note": "trained from resting poses after falls (fall check -> damping), flat floor only; "
        "last action = zeros at the start; hand over to the walking policy in the default pose",
    }
    return io


def getup_policy_io_json() -> str:
    import json

    return json.dumps(build_getup_policy_io(), indent=2) + "\n"


def write_getup_policy_io(path=None) -> str:
    from pathlib import Path

    from mjlab_microduck.robot.qdd_biped_constants import QDD_GETUP_POLICY_IO_JSON

    path = Path(path) if path is not None else QDD_GETUP_POLICY_IO_JSON
    path.write_text(getup_policy_io_json(), encoding="utf-8", newline="\n")
    return str(path)


def getup_policy_io_onnx_metadata() -> dict[str, str]:
    import hashlib

    from mjlab_microduck.robot.qdd_biped_constants import QDD_GETUP_POLICY_IO_JSON

    text = QDD_GETUP_POLICY_IO_JSON.read_text(encoding="utf-8")
    return {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


if __name__ == "__main__":
    print("written", write_getup_policy_io())
