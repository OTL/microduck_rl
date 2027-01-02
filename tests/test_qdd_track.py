"""The dances after a person's: v2.0 Mjlab-Track-Bling-QddBipedArmsReal-MochiV2, v1.1 Mjlab-Track-Shuffle-QddBipedArmsReal.
In a subprocess: v2.0 is a switch of the package."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

CODE = """
import json, torch, mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.tasks import qdd_biped_track as K
T = K.TASK_ID + ("-MochiV2" if rc.V2 else "")
cfg = load_env_cfg(T)
cfg.scene.num_envs = 32
cfg.observations["actor"].enable_corruption = False
env = ManagerBasedRlEnv(cfg, device="cpu")
obs, _ = env.reset()
sk, act, rob = env.command_manager.get_term("skill"), env.action_manager.get_term("joint_pos"), env.scene["robot"]
inside = sk.k0 > 0
out = {"obs": obs["actor"].shape[1], "act": env.action_manager.total_action_dim, "inside": int(inside.sum()), "n": sk.n}
out["start_err"] = float((rob.data.joint_pos[:, sk.all_ids] - sk.all_q[sk.k0])[inside].abs().max())
out["ref_err"] = float((obs["actor"][:, 53:] - sk.obs_ref[sk.step_index]).abs().max())
e, _ = sk.local_error()
out["body_err"] = float(e[inside].norm(dim=-1).max())
t, r = sk.target(), sk.robot()
out["place_err"] = float((t["pos"][:, 0] - r["pos"][:, 0])[inside].norm(dim=-1).max())
for _ in range(3):
    k = sk.step_index.clone()
    obs, rew, *_ = env.step(torch.zeros(32, 14))
step = env.reward_manager._step_reward.mean(0)
out["rew"] = dict(zip(env.reward_manager.active_terms, step.tolist()))
out["weights"] = {k: v.weight for k, v in cfg.rewards.items()}
side = act.side_ids
out["side"] = 0.0 if not len(side) else float((rob.data.joint_pos_target[:, side] + rob.data.encoder_bias[:, side] - act.side_q[(k + 1) * act._dec - 1]).abs().median())
io = K.build_track_policy_io()
a = io["actuators"]
out["kp"] = dict(zip(a["joint_order"], a["kp_nm_per_rad"]))
out["train_kp"] = {n: float(x.cfg.stiffness) for x in rob.actuators for n in x.target_names}
out["io_obs"], out["steps"] = io["observation"]["dim"], io["skill"]["n_steps"]
out["table"] = io["skill"]["reference"]["joint_order"]
out["last"] = io["observation"]["terms"][-1]
out["down"] = [float(x) for x in sk.ref_down.float().mean(0)]
print("OUT" + json.dumps(out))
"""


@pytest.mark.parametrize("robot, steps", [("v2", 810), ("v1", 800)])
def test_track_task(robot, steps):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "QDD_ROBOT": robot}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE], env=env, capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("OUT")]
    assert lines, r.stderr[-2000:]
    got = json.loads(lines[0][3:])
    assert got["obs"] == got["io_obs"] == 81 and got["act"] == 14
    assert got["n"] == got["steps"] == steps
    assert got["inside"] > 15 and got["start_err"] < 0.1  # rad (reset noise)
    assert got["ref_err"] < 1e-5  # the policy sees the row of the table of now
    assert got["body_err"] < 0.12 and got["place_err"] < 0.02  # m: a start inside the dance is on the motion
    assert got["side"] < 0.02  # the sideways joints follow the table
    assert all(0.6 < x < 0.95 for x in got["down"])  # steps with both feet
    assert {k: v for k, v in got["train_kp"].items() if "roll" not in k or "hip" in k} == got["kp"]
    side = ["l_shoulder_roll", "r_shoulder_roll"]
    assert got["table"][-2:] == side if robot == "v2" else len(got["table"]) == 14
    assert got["last"]["source"] == "skill_reference" and got["last"]["start"] == 53 and got["last"]["size"] == 28
    good = ("body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "root_pos", "root_ori")
    good += ("joint_tracking", "arm_tracking", "feet_contact", "final_stand")
    for name, w in got["weights"].items():
        assert (w > 0) == (name in good), name
        assert got["rew"][name] * w >= 0, name
    if robot == "v1":
        assert got["rew"]["toes_out"] > -0.1 and "toes_out" in got["weights"]


def test_the_toes_of_v11_do_not_turn_out_too_far():
    """behind the hips the brackets of the two roll motors meet when both hip yaws together turn out by 18 deg"""
    d = os.path.join(os.path.dirname(__file__), "../src/mjlab_microduck/robot/qdd_biped/skills/shuffle.npz")
    f = np.load(d)
    q = {str(n): f["q"][:, j] for j, n in enumerate(f["joint_names"])}
    assert np.degrees(q["l_hip_yaw"] - q["r_hip_yaw"]).max() < 15.0


def test_the_skill_files_are_in_git():
    """*.npz is ignored here: a motion that only exists on this disk passes every other check (robo L305)"""
    d = os.path.join(os.path.dirname(__file__), "../src/mjlab_microduck/robot/qdd_biped/skills")
    r = subprocess.run(["git", "ls-files"], cwd=d, capture_output=True, text=True)
    if r.returncode or not r.stdout:
        pytest.skip("no git here")
    assert {f for f in os.listdir(d) if f.endswith((".json", ".npz"))} <= set(r.stdout.split())


ANKLE = """
import itertools, torch, types
import mjlab.tasks
from mjlab_microduck.actuator.qdd_motor import RotorOnFlex
from mjlab_microduck.robot import qdd_v2
from mjlab_microduck.tasks import qdd_biped_real as R, qdd_biped_track as K
DT, (own, hi, lo) = 0.0025, K.ANKLE_ROTOR
rotor = [max(qdd_v2.ARMATURE["ankle_pitch"][0] - own, own), 1.15 * qdd_v2.ARMATURE["ankle_pitch"][1] - own]
# free foot ... standing on it
c = itertools.product([x + own for x in (0.0006, 0.0026, 0.05, 0.5, 3.0)], rotor, (45.0, 55.0), R.ROTOR_KD_RANGE, (lo, hi), R.ROTOR_FLEX_DAMPING, R.ROTOR_DELAY_S)
load, rotor, kp, kd, k, damp, delay = torch.tensor(list(c)).T[..., None]
n = len(load)
r = RotorOnFlex(n, torch.tensor([0]), DT)
r.set(torch.arange(n), rotor, kp, kd, k, damp, delay)
act = types.SimpleNamespace(available=lambda e, v: (torch.full_like(v, -1e9), torch.full_like(v, 1e9)))
q, v, o, most = torch.zeros(n, 1), torch.zeros(n, 1), torch.zeros(n, 1), 0.0
for i in range(1200):
    v = (v + DT * r.step(act, types.SimpleNamespace(pos=q, vel=v, position_target=o + 0.05, velocity_target=o, effort_target=o)) / load) / (1 + DT * 0.05 / load)
    q = q + DT * v
    if i > 1100:
        most = max(most, float((r.pos - q).abs().max()))
print("OUT" + str(most))
"""


def test_the_ankle_rotor_does_not_hum():
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "QDD_ROBOT": "v2"}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", ANKLE], env=env, capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("OUT")]
    assert lines, r.stderr[-2000:]
    assert float(lines[0][3:]) < 0.03  # rad between rotor and foot 3 s later
