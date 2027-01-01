"""mochi v2.0 walking on stairs and high rough ground with a map of the floor in front of it:
Mjlab-Velocity-Stairs-QddBipedArmsRealImu-MochiV2 (2026-12-31, OTL: "look at the floor while walking, so
that it can handle stairs and rougher ground").

The blind rough policies stop at 4 cm blocks. Here:
  - the actor sees the floor map (qdd_floor_map.py) after its 53 walking inputs, the critic one without errors;
  - it resumes a finished v2.0 walking policy (the quiet one, model_4997): the runner widens the first
    layer with zeros, so iteration 0 walks as before and only the map has to be learned;
  - terrain: stairs up and down (treads 25 and 30 cm, up to 20 cm high: Japanese houses allow 23, public
    stairs 16-18), blocks up to 10 cm, boards up to 8 cm, ramps, flat; from run 11 on long slopes up and down
    (24 deg) and across (16 deg);
  - on higher stairs only forward commands: the camera looks forward;
  - the foot clearance is measured from the highest ground under the whole sole, a sole that hangs over an
    edge costs, so does kicking a riser;
  - wider pose terms: a 20 cm step needs the knee at 95 deg.
Not in here: the neck joint (the camera angle is fixed at 50 deg down in the controller's sim)."""

from __future__ import annotations

import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ObjRef, TerrainHeightSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.robot.qdd_biped_constants import FOOT_SITES, TORSO_BODY
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import qdd_biped_real as R
from mjlab_microduck.tasks import qdd_floor_map as fm
from mjlab_microduck.tasks.qdd_box_terrains import BoxRampsTerrainCfg, BoxSlopeTerrainCfg

TASK_ID = "Mjlab-Velocity-Stairs-QddBipedArmsRealImu"
RUN_NAME = "stairs"
ITERATIONS = 3_000
MIN_STD = 0.3  # exploration noise after the resume (the quiet policy ended at 0.17)
ENTROPY = 0.008

STEP_MAX = 0.20  # m
BLOCK_MAX = 0.10
BOARD_MAX = 0.08
TREADS = (0.25, 0.30)
PLATFORM, BORDER = 1.2, 0.3
# Long slopes (from the eleventh run on, OTL: "slopes too"): run 10 walked 15 deg up and down, 20 deg 5 times out of 8,
# 25 deg never, and slid down a cross slope of 15 deg (robo stairs_check.py --slope / --side)
RAMP_MAX, SLOPE_MAX, SIDE_MAX = 15.0, 24.0, 16.0  # deg
SLOPES = {"slope_down": ("top", 0.07), "slope_up": ("pit", 0.09), "slope_side": ("side", 0.08)}  # share of the robots
STAIR_TYPES = tuple(f"{d}_{round(100 * t)}" for d in ("down", "up") for t in TREADS)
FORWARD_ONLY_LEVEL = 0  # on stairs: forward commands only (3 in the first run, which found ways around the steps)
HOLD_TYPES = (*STAIR_TYPES, *SLOPES, "grid", "boards")  # forward commands keep their direction in the world here

# Errors of the robot's map (assumed; the controller's own map in the robo repo's simulation is the check)
MAP_NOISE = dict(
    shift_m=0.05,  # 0.03 until the fourth run
    yaw_rad=0.05,
    raise_m=0.02,
    tilt_rad=0.03,
    cell_m=0.01,
    spike_share=0.01,
    spike_m=0.10,
    redraw_s=3.0,
    blind_share=0.08,
    # from the fifth run on. In the robot's simulation a fifth of the cells was more than 5 cm off on the way down,
    # mostly with the edge too far ahead; the same policy with the true map got down 15 cm steps 6 times out of 9
    # instead of 1 (2027-01-01).
    late_edge=(0.4, 0.3, 0.2, 0.1),  # share of the time that edges down are 0, 1, 2, 3 cells (5 cm) late
    late_flicker=0.3,
    mixed_edge=0.15,
)

SOLE_X = (-0.085, -0.04, 0.0, 0.045, 0.09)  # m, under the sole (it is 187 x 86 mm)
SOLE_Y = (-0.033, 0.0, 0.033)
SOLE_LIFT = 0.4  # m
AROUND_X = tuple(round(-0.30 + 0.05 * i, 2) for i in range(13))  # m before / behind the foot: the next steps
EDGE_DROP = 0.025  # m: ground this far below the sole does not carry it
TORSO_LOW = 0.33  # m above the LOWER sole

EDGE_WEIGHT = -1.5
STUMBLE_WEIGHT = -1.0
TOO_FAST_WEIGHT, TOO_FAST = -8.0, dict(factor=1.15, margin=0.02)  # from the ninth run on: 0.55 m/s at 0.4 costs 0.56
HEADING_WEIGHT = -4.0  # 0.5 points a step at 30 deg off, 2 at 60 (from the fourth run on)
POSE_STD = {r".*hip_pitch.*": 0.8, r".*knee.*": 0.8, r".*ankle.*": 0.45}
# From the seventh run on: standing still with a command ends the episode after 3.2 s, like a fall
STALL = dict(share=0.2, tau_s=2.0)
# the quiet terms stay at a third: learn the steps first, make it quiet again afterwards
QUIET_SHARE = 0.33
# from the eighth run on: the braking curve counts in full on even ground and hardly next to a step (before: a third
# everywhere, so that the policy was three times as loud as the quiet one and going down cost more than waiting)
QUIET_STEP_SHARE = 0.05
QUIET_CAP = 0.25  # (m/s)^2: a sole that comes down 0.5 m/s too fast
# and the foot left on the upper step may lift its heel and roll over the edge once the other one is this much lower
FREE_ABOVE_M = 0.04
# 3 in the quiet task. Standing in front of the stairs never falls: with 3 it got 10.1 points a step and walking
# 12.5 (scripts/reward_breakdown.py)
SIDEWAYS_WEIGHT, SIDEWAYS = -5.0, dict(tau_s=1.0, margin=0.02)  # from the eleventh run on: 0.3 a step at 0.08 m/s
FOLLOW_WEIGHT = 6.0  # 4.5 until run 7: on 15 cm steps down, walking got 9.5 a step and waiting 10.1
# The controller's tilt was up to 13 deg off on stairs (hard landings; robo L256): it now counts every accelerometer
# reading while walking, with robot.toml [imu] walk_kp = 0.5. The same filter here.
GRAVITY_KP, GRAVITY_KP_PLAY = (0.3, 0.7), (0.5, 0.5)
# Each run starts its robots on rows 0 .. this one (the rows reached are not in the checkpoint)
START_LEVEL = 6
AXIS = dict(
    rel_axis_forward=0.45,
    rel_axis_backward=0.05,
    rel_axis_lateral=0.08,
    rel_axis_turn=0.12,
    axis_forward=(0.2, 0.6),
)
# The play env is what yatai's videos show: one robot, 15 s (--snap-s 15). An episode of 3.75 s in each of PLAY_PLACES,
# the same in every video, 0.4 m in front of the first step, walking from the start (with the terrains of the
# training, one robot stands on "flat", the first type).
PLAY_SCHEDULE = ((0.0, 0.0, 0.0, 0.0), (0.3, 0.5, 0.0, 0.0), (18.0, 0.0, 0.0, 0.0))
PLAY_STEP, PLAY_TREAD, PLAY_PLATFORM, PLAY_BLOCK = 0.10, 0.30, 0.8, 0.08  # m
PLAY_SLOPE = 15.0  # deg
PLAY_PLACES, PLAY_PLACE_S = ("up", "down", "grid", "slope"), 3.75


def stairs_terrains_cfg(size: float, rows: int) -> TerrainGeneratorCfg:
    sub = {
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.06),
        "boards": terrain_gen.BoxRandomSpreadTerrainCfg(
            proportion=0.07,
            num_boxes=60,
            box_width_range=(0.1, 0.5),
            box_length_range=(0.1, 0.5),
            box_height_range=(0.01, BOARD_MAX),
            platform_width=0.8,
            border_width=0.25,
        ),
        "ramps": BoxRampsTerrainCfg(proportion=0.06, slope_deg_range=(0.0, RAMP_MAX)),
        "grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.13, grid_width=0.35, grid_height_range=(0.01, BLOCK_MAX), platform_width=1.0
        ),
    }
    kinds = dict(down=terrain_gen.BoxPyramidStairsTerrainCfg, up=terrain_gen.BoxInvertedPyramidStairsTerrainCfg)
    for name in STAIR_TYPES:
        d, tread = name.split("_")
        sub[name] = kinds[d](
            proportion=0.10 if d == "up" else 0.12,  # down is the weak side (runs 1-7: 0.16 / 0.12, 8-10: 0.14 / 0.16)
            step_height_range=(0.02, STEP_MAX),
            step_width=int(tread) / 100,
            platform_width=PLATFORM,
            border_width=BORDER,
        )
    for name, (kind, share) in SLOPES.items():
        top = SIDE_MAX if kind == "side" else SLOPE_MAX
        sub[name] = BoxSlopeTerrainCfg(proportion=share, kind=kind, slope_deg_range=(2.0, top), platform=PLATFORM)
    return TerrainGeneratorCfg(
        size=(size, size),
        border_width=10.0,
        num_rows=rows,
        num_cols=len(sub),
        curriculum=True,
        sub_terrains=sub,
        add_lights=False,
    )


def make_qdd_biped_stairs_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = R.make_qdd_biped_quiet_env_cfg("rough", play=play, imu=True)

    # --- terrain
    old = cfg.scene.terrain.terrain_generator
    terrain = cfg.scene.terrain.terrain_generator = stairs_terrains_cfg(old.size[0], old.num_rows)
    terrain.difficulty_range = old.difficulty_range
    cfg.scene.terrain.max_init_terrain_level = START_LEVEL
    if play:
        step = dict(
            proportion=1.0,
            step_height_range=(PLAY_STEP, PLAY_STEP),
            step_width=PLAY_TREAD,
            platform_width=PLAY_PLATFORM,
            border_width=BORDER,
        )
        places = {
            "up": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(**step),
            "down": terrain_gen.BoxPyramidStairsTerrainCfg(**step),
            "grid": terrain_gen.BoxRandomGridTerrainCfg(
                proportion=1.0,
                grid_width=0.35,
                grid_height_range=(PLAY_BLOCK, PLAY_BLOCK),
                platform_width=PLAY_PLATFORM,
            ),
            "slope": BoxSlopeTerrainCfg(
                proportion=1.0, kind="pit", slope_deg_range=(PLAY_SLOPE, PLAY_SLOPE), platform=PLAY_PLATFORM
            ),
        }
        terrain.sub_terrains = {n: places[n] for n in PLAY_PLACES}
        terrain.num_rows, terrain.num_cols = 1, len(PLAY_PLACES)
        cfg.episode_length_s = PLAY_PLACE_S
        cfg.events = {"next_place": EventTermCfg(func=microduck_mdp.play_next_terrain, mode="reset"), **cfg.events}
        cfg.events["reset_base"].params["pose_range"] = {"z": (0.01, 0.01)}  # facing the steps (+x)
        cfg.viewer.azimuth, cfg.viewer.elevation, cfg.viewer.distance = 60.0, -15.0, 2.0

    # --- sensors: the map; the ground under the whole sole, cast from 40 cm above it (the scans of the rough
    # task start at or 5 cm above the sole: inside the next step)
    sensors = {s.name: s for s in cfg.scene.sensors}
    under = fm.PointsPatternCfg(points=tuple((x, y) for x in SOLE_X for y in SOLE_Y), lift=SOLE_LIFT)
    around = fm.PointsPatternCfg(points=tuple((x, 0.0) for x in AROUND_X), lift=SOLE_LIFT)
    for name, pattern in (("foot_height_scan", under), ("sole_clearance_scan", under), ("step_scan", around)):
        sensors[name] = TerrainHeightSensorCfg(
            name=name,
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES),
            pattern=pattern,
            ray_alignment="yaw",
            max_distance=3.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
        )
    sensors["floor_map"] = fm.FloorMapSensorCfg(
        name="floor_map",
        frame=ObjRef(type="body", name=TORSO_BODY, entity="robot"),
        pattern=fm.PointsPatternCfg(points=fm.grid_points(), lift=fm.LIFT),
        ray_alignment="yaw",
        max_distance=4.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
    )
    cfg.scene.sensors = tuple(sensors.values())

    # --- the map after the walking inputs
    cfg.observations["actor"].terms["floor_map"] = ObservationTermCfg(
        func=fm.FloorMapObs,
        params={
            "sensor_name": "floor_map",
            "sole_sites": tuple(FOOT_SITES),
            **(dict.fromkeys(MAP_NOISE, 0.0) if play else MAP_NOISE),
        },
    )
    cfg.observations["critic"].terms["floor_map"] = ObservationTermCfg(
        func=fm.true_floor_map, params={"sensor_name": "floor_map"}
    )

    act = cfg.actions["joint_pos"]
    act.gravity_every_reading, act.gravity_filter_kp = True, GRAVITY_KP_PLAY if play else GRAVITY_KP

    # --- rewards
    r = cfg.rewards
    for t in r.values():  # heights are measured from the sole itself now
        if t.params.get("height_offset"):
            t.params["height_offset"] = 0.0
    r["track_linear_velocity"] = RewardTermCfg(  # without the vertical speed: a flight of stairs has one
        func=microduck_mdp.track_lin_vel_xy_exp,
        weight=r["track_linear_velocity"].weight,
        params={"command_name": "twist", "std": r["track_linear_velocity"].params["std"]},
    )
    r.pop("foot_swing_height")  # pays for ONE peak height over any ground
    swing = r["gait_swing_height"].params
    r["gait_swing_height"] = RewardTermCfg(
        func=microduck_mdp.qdd_swing_height_over_steps,
        weight=r["gait_swing_height"].weight,
        params={"around_sensor_name": "step_scan", "command_name": "gait"}
        | {k: swing[k] for k in ("swing_height", "std", "height_sensor_name", "soft_peak")},
    )
    for key in ("std_walking", "std_running"):
        r["pose"].params[key] = {**r["pose"].params[key], **POSE_STD}
    r["upright"].params["std"] = 0.35
    contact = r["gait_contact"].params["sensor_name"]
    r["foothold_edge"] = RewardTermCfg(
        func=microduck_mdp.qdd_foothold_edge,
        weight=EDGE_WEIGHT,
        params={
            "sensor_name": contact,
            "height_sensor_name": "sole_clearance_scan",
            "drop": EDGE_DROP,
            "free_above_m": FREE_ABOVE_M,
        },
    )
    assert r["feet_flat"].params["height_sensor_name"] == "sole_clearance_scan"
    r["feet_flat"].params["free_above_m"] = FREE_ABOVE_M
    r["stumble"] = RewardTermCfg(
        func=microduck_mdp.qdd_feet_stumble, weight=STUMBLE_WEIGHT, params={"sensor_name": contact}
    )
    r["quiet_descent"].params |= {"step_sensor_name": "step_scan", "step_share": QUIET_STEP_SHARE, "cap": QUIET_CAP}
    if not play:
        r["heading_off"] = RewardTermCfg(func=microduck_mdp.qdd_heading_off, weight=HEADING_WEIGHT)
        r["too_fast"] = RewardTermCfg(func=microduck_mdp.qdd_too_fast, weight=TOO_FAST_WEIGHT, params=TOO_FAST)
        r["sideways"] = RewardTermCfg(func=microduck_mdp.qdd_sideways, weight=SIDEWAYS_WEIGHT, params=SIDEWAYS)
        # yatai keeps the first 40 numbers of a log, and run 11 lost "sideways" and "too_fast" to these two
        r["stand_square"].params["log"] = False
        r["bus_current"].params["log_max"] = False
        cfg.events["face_along_x"] = EventTermCfg(
            func=microduck_mdp.qdd_face_along_x, mode="reset", params={"types": tuple(SLOPES), "spread": 0.3}
        )
    if play:
        twist = {**vars(cfg.commands["twist"]), "schedule": PLAY_SCHEDULE, "schedule_period_s": 20.0}
        cfg.commands["twist"] = microduck_mdp.SteeredScheduleCommandCfg(**twist)
    else:
        for name, w in R.QUIET_WEIGHTS.items():
            if name in ("touchdown_velocity", "foot_slip", "joint_speed"):
                w = QUIET_SHARE * w
            if name == "follow_lin":
                w = FOLLOW_WEIGHT
            cfg.curriculum["quiet_weights"].params["weights"][name] = (w, w)
        twist = dict(vars(cfg.commands["twist"]))
        twist.update(AXIS, forward_only_types=(*STAIR_TYPES, *SLOPES), forward_only_level=FORWARD_ONLY_LEVEL)
        twist.update(hold_types=HOLD_TYPES, along_x_types=tuple(SLOPES))
        cfg.commands["twist"] = microduck_mdp.StairsVelocityCommandCfg(**twist)

    # --- a fall: the height above the lower sole, not above z = 0 (the pits of "up" are 1.4 m deep)
    cfg.terminations["torso_low"] = TerminationTermCfg(
        func=microduck_mdp.qdd_torso_low_over_soles,
        params={"minimum": TORSO_LOW, "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
    )
    if not play:
        cfg.terminations["stalled"] = TerminationTermCfg(func=microduck_mdp.qdd_stalled, params=STALL)
    return cfg


def build_stairs_policy_io() -> dict:
    io = R.build_real_policy_io(TASK_ID)
    obs = io["observation"]
    obs["terms"].append(fm.policy_io_term(obs["dim"]))
    obs["dim"] += fm.SIZE
    io["onnx"]["input"]["shape"] = [1, obs["dim"]]
    return io


def stairs_policy_io_onnx_metadata() -> dict[str, str]:
    import hashlib
    import json

    text = json.dumps(build_stairs_policy_io(), indent=2) + "\n"
    return {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
