"""The stairs task of mochi v2.0 with a floor map (tasks/qdd_biped_stairs.py, tasks/qdd_floor_map.py)."""

import json
import os
import subprocess
import sys

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks import qdd_floor_map as fm

CODE = """
import json, torch, mjlab_microduck.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import qdd_biped_stairs as S
from mjlab_microduck.tasks.symmetry import qdd_biped_floor_map_symmetry
torch.manual_seed(0)
cfg = load_env_cfg(S.TASK_ID + "-MochiV2")
cfg.scene.num_envs = 16
cfg.scene.terrain.max_init_terrain_level = 5
cfg.observations["actor"].terms["floor_map"].params.update(dict.fromkeys(S.MAP_NOISE, 0.0))
env = ManagerBasedRlEnv(cfg, device="cpu")
obs, _ = env.reset()
names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
m = obs["actor"][:, 53:].view(16, S.fm.NY, S.fm.NX)
kind = [names[i] for i in env.scene.terrain.terrain_types]
out = {"dim": obs["actor"].shape[1], "io": S.build_stairs_policy_io()["observation"], "worst": {}}
out["flat"] = max(float(m[i].abs().max()) for i in range(16) if kind[i] == "flat")
hi = [i for i in range(16) if kind[i].startswith("up") and env.scene.terrain.terrain_levels[i] >= 2]
lo = [i for i in range(16) if kind[i].startswith("down") and env.scene.terrain.terrain_levels[i] >= 2]
out["up"], out["down"] = [float(m[i].max()) for i in hi], [float(m[i].min()) for i in lo]
from tensordict import TensorDict
td = TensorDict({k: v for k, v in obs.items()}, batch_size=[16])
twice, _ = qdd_biped_floor_map_symmetry(env, qdd_biped_floor_map_symmetry(env, td, None)[0][16:], None)
out["mirror"] = max(float((twice[k][16:] - td[k]).abs().max()) for k in ("actor", "critic"))
slope = torch.tensor([k.startswith("slope") for k in kind])
head, tw = env.scene["robot"].data.heading_w[slope], env.command_manager.get_term("twist")
off = (env.scene["robot"].data.root_link_pos_w - env.scene.env_origins)[slope]
out["slopes"] = [int(slope.sum()), float(torch.sin(head).abs().max()), float(off[:, :2].abs().max()), float(off[:, 2].max())]
logged = set()
for k in range(6):
    env.episode_length_buf[:] = 10**6 if k == 0 else 1  # one reset: the numbers of the curriculum and the endings
    env.step(torch.zeros(16, env.action_manager.total_action_dim))
    logged |= {n for n in env.extras["log"] if n.startswith(("Metrics/", "Episode_Termination/", "Curriculum/"))}
    for n, v in zip(env.reward_manager.active_terms, env.reward_manager._step_reward.unbind(1)):
        w = env.reward_manager.get_term_cfg(n).weight
        bad = float((v if w < 0 else -v).max())
        out["worst"][n] = max(out["worst"].get(n, -1e9), bad)
t = env.command_manager.get_term("twist")
j = [i for i in range(16) if t.held[i] and not t.is_standing_env[i] and float(t.asked[i, 1]) == 0.0][0]
out["along_x"] = [float(torch.sin(tw.direction[i]).abs()) for i in range(16) if slope[i] and tw.held[i] and float(tw.asked[i, 1]) == 0.0]
t.direction[j] = t.robot.data.heading_w[j] + 1.5708  # the robot has turned 90 deg away from the steps
t.new[:] = False
t._update_command()
follow = env.reward_manager.get_term_cfg("follow_lin").func
follow.v[j] = torch.tensor([float(t.asked[j, 0]), 0.0, 0.0])  # and walks on as fast as it was asked to
turned = env.reward_manager.get_term_cfg("heading_off")
out["turned"] = float(turned.func(env)[j]) * turned.weight
fast = env.reward_manager.get_term_cfg("too_fast")
ask = t.vel_command_b[j, :2].clone()
out["fast"] = []
for k in (1.0, 1.15, 2.0):
    follow.v[j, :2] = k * ask
    out["fast"].append(float(fast.func(env, **fast.params)[j]))
out["ask"] = float(ask.norm())
follow.v[j] = torch.tensor([float(t.asked[j, 0]), 0.0, 0.0])
out["dodge"] = [float(follow(env, axis="lin")[j]), float(t.vel_command_b[j, 2])]
out["held"] = [kind[i] for i in range(16) if not bool(t.held[i]) and not bool(t.is_standing_env[i])]
# standing still with a held forward command ends the episode after 3.2 s, half the asked speed does not
out["stalled"] = []
stall = env.termination_manager.get_term_cfg("stalled")
for speed in (0.0, 0.5):
    w = torch.zeros(16, 6)
    w[:, 0], w[:, 1] = [speed * t.asked[:, 0] * f(t.direction) for f in (torch.cos, torch.sin)]
    env.scene["robot"].write_root_link_velocity_to_sim(w)
    env.sim.forward()
    stall.func.reset()
    ends = [bool(stall.func(env, **stall.params)[j]) for _ in range(int(6.0 / env.step_dt))]
    out["stalled"].append(ends.index(True) * env.step_dt if any(ends) else None)
stall.func.reset()
# sliding across the held direction at 0.12 m/s
slide = env.reward_manager.get_term_cfg("sideways")
w = torch.zeros(16, 6)
w[:, 0], w[:, 1] = -0.12 * torch.sin(t.direction), 0.12 * torch.cos(t.direction)
env.scene["robot"].write_root_link_velocity_to_sim(w)
env.sim.forward()
out["slide"] = [float(slide.func(env, **slide.params)[j]) for _ in range(300)][-1]
# hard landings: 24 ms of 3 g pushing back, then 96 ms of 0.5 g pushing forward; 1 g upward on average
act, data = env.action_manager.get_term("joint_pos"), env.scene["robot"].data
env.scene["robot"].write_root_link_velocity_to_sim(torch.zeros(16, 6))
env.sim.forward()
out["tilt"] = []
for every in (True, False):
    act.cfg.gravity_every_reading = every
    act._mahony_kp[:], act._fresh[:] = 0.5, False
    act._up[:] = -data.projected_gravity_b
    x = torch.tensor([[1.0, 0.0, 0.0]] * 16)
    n = int(1.2 / env.physics_dt)
    k = int(0.12 / env.physics_dt)
    for i in range(n):
        hit = i % k < k // 5
        up, ahead = (2.0 * 9.81, -8.0) if hit else (-0.5 * 9.81, 2.0)
        a = ahead * x + torch.tensor([0.0, 0.0, up])
        act._v_prev = data.root_link_lin_vel_w - a * env.physics_dt
        act._filter_gravity()
    out["tilt"].append(float((act._up + data.projected_gravity_b).norm(dim=1).median()))
# the map with its errors, as in training: nobody, one or all robots draw new ones
cfg.observations["actor"].terms["floor_map"].params.update(S.MAP_NOISE)
noisy = S.fm.FloorMapObs(cfg.observations["actor"].terms["floor_map"], env)
for n in (0, 1, 16):
    noisy._draw(torch.arange(n))
seen = torch.stack([noisy(env, **cfg.observations["actor"].terms["floor_map"].params) for _ in range(300)])
out["noisy"] = [bool(torch.isfinite(seen).all()), float((seen[0] - seen[-1]).abs().max())]
# the soles on a step: a little tilted, 4 mm deep, the whole foot on the box
import mujoco, mujoco_warp as mjw, numpy as np
m = env.sim.mj_model
out["soles"] = {}
for body in ("l_foot", "r_foot"):
    geoms = [i for i in range(m.ngeom) if m.geom(i).name.startswith(f"robot/{body}") and m.geom_contype[i]]
    xml = "".join(
        f'<geom type="box" size="{" ".join(map(str, m.geom_size[i]))}" pos="{" ".join(map(str, m.geom_pos[i]))}" mass="1"/>'
        for i in geoms
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
    )
    if not xml:
        break
    step = '<geom type="box" size=".15 1.6 .25" pos="0 0 -.25"/>'
    foot = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{step}<body><freejoint/>{xml}</body></worldbody></mujoco>")
    cfg.sim.mujoco.apply(foot)
    rng, poses = np.random.default_rng(0), []
    for _ in range(100):
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.radians([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-30, 30)]), "XYZ")
        poses.append([rng.uniform(-0.02, 0.02), rng.uniform(-0.5, 0.5), 0.046, *quat])
    d = mjw.make_data(foot, nworld=100, nconmax=40, njmax=200)
    d.qpos.assign(np.array(poses, dtype=np.float32))
    mjw.forward(mjw.put_model(foot), d)
    n = int(d.nacon.numpy()[0])
    w, p = d.contact.worldid.numpy()[:n], d.contact.pos.numpy()[:n]
    out["soles"][body] = float(min(np.ptp(p[w == i][:, 0]) for i in range(100) if (w == i).any())), int(min(np.bincount(w, minlength=100)))
s = env.scene["feet_ground_contact"].data.found
out["feet"] = list(s.shape)
out["logged"] = sorted(logged)
print("OUT" + json.dumps(out))
"""


def test_edges_down_are_late_and_steps_up_are_not():
    x = torch.arange(fm.NX)
    down = torch.where(x < 8, 0.0, -0.15).repeat(fm.NY)
    h = torch.stack([down, -down])
    out = fm.late_edges(h, torch.tensor([2, 2]), 0.0, 0.0).view(2, fm.NY, fm.NX)
    assert torch.equal(out[0, 3], torch.where(x < 10, 0.0, -0.15)) and torch.equal(out[1].flatten(), h[1])
    assert torch.equal(fm.late_edges(h, torch.zeros(2, dtype=torch.long), 0.5, 0.0), h)
    mixed = fm.late_edges(h, torch.zeros(2, dtype=torch.long), 0.0, 1.0).view(2, fm.NY, fm.NX)
    assert ((mixed[0, :, 8] < 0.0) & (mixed[0, :, 8] > -0.15)).all() and torch.equal(mixed[0, :, :8], h[0].view(fm.NY, -1)[:, :8])


def test_only_the_foot_left_on_the_upper_step_is_free():
    from types import SimpleNamespace as NS

    from mjlab_microduck.tasks.mdp import _qdd_foot_left_above

    feet = [  # left, right (x, y, z), heading 0
        [[0.0, 0.1, 0.0], [0.3, -0.1, -0.15]],  # going down: the right foot is below and ahead
        [[0.0, 0.1, 0.0], [0.3, -0.1, 0.15]],  # going up
        [[0.0, 0.1, 0.0], [0.3, -0.1, 0.0]],
    ]
    env = NS(scene={"scan": NS(data=NS(frame_pos_w=torch.tensor(feet))), "robot": NS(data=NS(heading_w=torch.zeros(3)))})
    assert _qdd_foot_left_above(env, "scan", 0.04).tolist() == [[True, False], [False, False], [False, False]]
    env.scene["robot"].data.heading_w += 3.1416  # facing the other way, the first one goes up backwards
    assert _qdd_foot_left_above(env, "scan", 0.04).tolist() == [[False, False], [False, True], [False, False]]


def test_widened_policy_is_the_same_policy():
    torch.manual_seed(0)
    w = torch.randn(4, 53)
    v = torch.randn(4, 122)

    def net(w, **more):
        ones = {f"obs_normalizer.{k}": torch.ones(1, w.shape[1]) for k in ("_mean", "_var", "_std")}
        return {"mlp.0.weight": w.clone(), **ones, **more}

    ckpt = {
        "actor_state_dict": net(w, **{"distribution.std_param": torch.tensor([0.1, 0.5])}),
        "critic_state_dict": net(v),
        "optimizer_state_dict": {"state": {0: {"exp_avg": w.clone(), "exp_avg_sq": w.clone()}}},
    }
    sd = fm.widen_checkpoint(ckpt, 0.3)["actor_state_dict"]
    assert sd["mlp.0.weight"].shape == (4, 53 + fm.SIZE)
    assert torch.equal(sd["mlp.0.weight"][:, :53], w) and not sd["mlp.0.weight"][:, 53:].any()
    assert sd["obs_normalizer._std"].shape == (1, 53 + fm.SIZE) and float(sd["obs_normalizer._std"].min()) > 0
    assert sd["distribution.std_param"].tolist() == pytest.approx([0.3, 0.5])
    assert ckpt["critic_state_dict"]["mlp.0.weight"].shape == (4, 122 + fm.SIZE)
    assert ckpt["optimizer_state_dict"]["state"][0]["exp_avg"].shape == (4, 53 + fm.SIZE)


def test_task():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "QDD_ROBOT": "v2"}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE], env=env, capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("OUT")]
    assert lines, r.stderr[-3000:]
    got = json.loads(lines[0][3:])
    assert got["dim"] == got["io"]["dim"] == 53 + fm.SIZE
    last = got["io"]["terms"][-1]
    assert (last["source"], last["start"], last["size"]) == ("floor_map", 53, fm.SIZE)
    assert got["flat"] < 0.08  # the robot is dropped from a little above the floor
    assert got["up"] and got["down"] and max(got["up"]) > 0.05 and min(got["down"]) < -0.05
    assert got["noisy"][0] and got["noisy"][1] > 0.0
    assert got["mirror"] < 1e-6
    assert all(v <= 1e-6 for v in got["worst"].values()), got["worst"]
    # turning away in front of a step and walking along it pays nothing and asks for the way back
    assert abs(got["turned"] + 4.0) < 0.1
    assert got["dodge"][0] < 0.01 and got["dodge"][1] == 0.5
    assert all(not k.startswith(("up", "down")) for k in got["held"])
    # on the long slopes: facing along them, near the middle of the platform, told to go along x
    n, yaw, xy, z = got["slopes"]
    assert n >= 3 and yaw < 0.31 and xy < 0.62 and 0.3 < z < 1.0, got["slopes"]
    assert all(v < 1e-5 for v in got["along_x"]), got["along_x"]
    assert got["slide"] == pytest.approx(0.10, abs=5e-3)
    assert len(got["logged"]) <= 40, got["logged"]  # yatai keeps no more
    assert {"Metrics/sideways", "Metrics/too_fast", "Curriculum/terrain_levels/slope_side"} <= set(got["logged"])
    assert got["fast"][:2] == [0.0, 0.0]
    assert got["fast"][2] == pytest.approx(min(0.3, max(0.0, 0.85 * got["ask"] - 0.02)), abs=1e-4)
    # the controller's gravity filter with every reading stays level over hard landings, the old one does not
    assert got["tilt"][0] < 0.03 and got["tilt"][1] > 0.08, got["tilt"]
    assert abs(got["stalled"][0] - 3.2) < 0.1 and got["stalled"][1] is None, got["stalled"]
    # every foot stands on a step with the length of its sole (a mesh sole gave 1-2 points and sank)
    assert set(got["soles"]) == {"l_foot", "r_foot"} and got["feet"] == [16, 2]
    assert all(span > 0.1 and n >= 4 for span, n in got["soles"].values()), got["soles"]


def test_yatai_video_shows_stairs():
    """yatai's videos run the play env with ONE robot: it must stand in front of stairs, not on the flat type."""
    from mjlab_microduck.tasks import qdd_biped_stairs as S

    cfg = S.make_qdd_biped_stairs_env_cfg(play=True)
    gen = cfg.scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == ["up", "down", "grid", "slope"] and gen.num_cols == 4
    assert next(iter(cfg.events)) == "next_place"  # before reset_base
    to_step = gen.sub_terrains["up"].platform_width / 2
    start, speed = S.PLAY_SCHEDULE[1][:2]
    assert (cfg.episode_length_s - start) * speed > to_step + 3 * S.PLAY_TREAD  # three steps within its part of the video
    assert type(cfg.commands["twist"]).__name__ == "SteeredScheduleCommandCfg"  # steers back to the stairs


def test_slopes():
    """Heights along x and across y; no step between the platform and the slope, and at the border of the patch."""
    import math

    import mujoco
    import numpy as np
    from mjlab_microduck.tasks.qdd_box_terrains import BoxSlopeTerrainCfg

    for kind in ("top", "pit", "side"):
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name="terrain")
        cfg = BoxSlopeTerrainCfg(kind=kind, slope_deg_range=(2.0, 20.0), size=(5.0, 5.0))
        out = cfg.function(1.0, spec, np.random.default_rng(0))
        m = spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)

        def height(x, y, m=m, d=d):
            hit = np.zeros(1, dtype=np.int32)
            return 3.0 - mujoco.mj_ray(m, d, np.array([x, y, 3.0]), np.array([0.0, 0, -1]), None, 1, -1, hit, None)

        mid = np.array([height(x, 2.5) for x in np.arange(0.005, 5.0, 0.01)])
        assert height(2.5, 2.5) == pytest.approx(out.origin[2], abs=1e-6)
        if kind == "side":
            assert np.abs(mid).max() < 2e-3
            for x in (0.1, 4.9):
                assert height(x, 3.5) == pytest.approx(math.tan(math.radians(20)), abs=2e-3)
                assert height(x, 1.5) == pytest.approx(-math.tan(math.radians(20)), abs=2e-3)
        else:
            rise = 1.9 * math.tan(math.radians(20)) * (1 if kind == "top" else -1)
            assert out.origin[2] == pytest.approx(rise) and np.abs(np.diff(mid)).max() < 5e-3
            assert abs(mid[0]) < 5e-3 and abs(mid[-1]) < 5e-3
            assert height(1.0, 0.3) == pytest.approx(height(1.0, 4.7), abs=1e-6)
