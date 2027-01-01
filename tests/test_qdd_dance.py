"""The dance of v2.0 (Mjlab-Skill-Dance-QddBipedArmsReal-MochiV2). In a subprocess: v2.0 is a switch of the package."""

import json
import os
import subprocess
import sys

CODE = """
import json, torch, mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import qdd_biped_real_skills as S
T = S.DANCE_REAL_TASK_ID + "-MochiV2"
cfg = load_env_cfg(T)
cfg.scene.num_envs = 32
cfg.observations["actor"].enable_corruption = False
env = ManagerBasedRlEnv(cfg, device="cpu")
obs, _ = env.reset()
sk, act = env.command_manager.get_term("skill"), env.action_manager.get_term("joint_pos")
rob = env.scene["robot"]
inside = sk.k0 > 0
i = sk.k0 * act._dec
out = {"obs": obs["actor"].shape[1], "inside": int(inside.sum()), "n": sk.n, "flight": sk.has_flight}
q = rob.data.joint_pos[:, act._target_ids]
out["start_err"] = float((q - act.ref_q[i])[inside].abs().max())  # the arms too, not only the table's joints
out["arm_range"] = [float(act.ref_q[:, 10].min()), float(act.ref_q[:, 10].max())]
out["yaw_rate"] = float(sk.ref_yaw_rate.abs().max())
env.step(torch.zeros(32, 14))
out["rotors"] = [n for a in rob.actuators if a.rotor for n in a.target_names]
out["weights"] = {k: v.weight for k, v in cfg.rewards.items()}
io = S.build_dance_real_policy_io()
a = io["actuators"]
out["kp"] = dict(zip(a["joint_order"], a["kp_nm_per_rad"]))
out["train_kp"] = {n: float(x.cfg.stiffness) for x in rob.actuators for n in x.target_names}
out["keys"] = {k: len(v) for k, v in io["arm_swing"]["keys"].items()}
out["steps"] = io["skill"]["n_steps"]
print("OUT" + json.dumps(out))
"""

ROTOR = """
import torch
from mjlab.actuator.actuator import ActuatorCmd
from types import SimpleNamespace as N
from mjlab_microduck.actuator.qdd_motor import RotorOnFlex
r = RotorOnFlex(1, torch.tensor([0]), 0.0025)
one = torch.ones(1, 1)
r.set(torch.tensor([0]), 0.01 * one, 50.0 * one, 0.5 * one, 300.0 * one, 0.1 * one, 0.002 * one)
act = N(available=lambda e, v: (-99 * one, 99 * one))
# at the target and at the target's speed the driver has nothing to do
cmd = N(pos=one, vel=2 * one, position_target=one, velocity_target=2 * one, effort_target=0 * one)
print("OUT" + str(float(r.step(act, cmd).abs())))
"""


def _run(code: str) -> str:
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "QDD_ROBOT": "v2"}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env, capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("OUT")]
    assert lines, r.stderr[-2000:]
    return lines[0][3:]


def test_dance_task():
    got = json.loads(_run(CODE))
    assert got["obs"] == 53 and got["n"] == got["steps"] == 750 and not got["flight"]
    assert got["inside"] > 5 and got["start_err"] < 0.1  # rad (reset noise)
    assert got["arm_range"][0] < -2.5 and got["arm_range"][1] > 0.3
    assert 1.0 < got["yaw_rate"] < 2.5
    assert {"l_hip_roll", "r_knee"} <= set(got["rotors"]) and "l_ankle_pitch" not in got["rotors"]
    assert got["kp"] == got["train_kp"]  # the controller drives with the gains of the training
    assert set(got["keys"]) == {f"{s}_{j}" for s in "lr" for j in ("shoulder_pitch", "elbow")}
    for name, w in got["weights"].items():
        good = name in ("joint_tracking", "torso_orientation", "torso_height", "balance", "feet_contact", "final_stand", "arm_swing")
        assert (w > 0) == good, name


def test_rotor_follows_the_velocity_target():
    assert float(_run(ROTOR)) < 0.5  # Nm; with the speed braked to zero it was kd x 2 rad/s = 1 Nm
