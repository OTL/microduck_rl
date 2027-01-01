"""How fast and how far do the joints follow their targets in a "Real" task? The training's half of
the robo repo's sim_bridge/tools/response_check.py.

    uv run scripts/joint_response.py TASK_ID OUT.json [--num-envs 128]

The torso is clamped in the air, the targets of hip pitch, knee and ankle (v2.0: all joints) are sines with the
task's own target path; per joint and frequency: gain and delay from the target to the encoder reading the
controller has when it makes that target, over the task's range of delays, gains and flex
(2 / 50 / 98 %), and the same for the joint speed the policy sees (gain over 2 pi f). Jump run 2
got the speed without the winding of the flex and shook at 25 Hz on the controller (robo L202).
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot import qdd_v2
from mjlab_microduck.tasks.mdp import qdd_encoder_joint_pos

FREQS = (3.125, 7.8125, 12.5, 18.75)  # Hz: whole periods in the 0.64 s gait clock of the robo half
if qdd_v2.V2:  # v2.0: a 0.82 s clock
    FREQS = tuple(round(k / 0.82, 4) for k in (3, 7, 10, 15))
JOINTS: tuple[str, ...] = ("hip_pitch", "knee", "ankle_pitch")
if qdd_v2.V2:  # every kind of joint: the hip roll shook on the controller, and nobody had looked at it
    JOINTS += ("hip_roll", "hip_yaw", "shoulder_pitch", "elbow")
AMPLITUDE = 0.05  # rad
POLICY_DT = 0.02  # the robo half ramps between 50 Hz points
T_FIT, T_END = 0.6, 1.9


def fit(t: np.ndarray, x: np.ndarray, f: float) -> np.ndarray:
    """Complex amplitude at f of the columns of x, next to a cubic drift."""
    u = (t - t.mean()) / np.ptp(t)
    b = np.stack([u**0, u, u**2, u**3, np.cos(2 * math.pi * f * t), np.sin(2 * math.pi * f * t)], axis=1)
    c = np.linalg.lstsq(b, x, rcond=None)[0]
    return c[4] - 1j * c[5]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("out", type=Path)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--delay-ms", type=float, nargs=2, help="another command delay range than the task's (what if)")
    a = p.parse_args()
    torch.manual_seed(1)
    cfg = load_env_cfg(a.task, play=False)
    cfg.scene.num_envs = a.num_envs
    cfg.terminations = {}
    cfg.events.pop("push_robot", None)
    if a.delay_ms:
        for act in cfg.scene.entities["robot"].articulation.actuators:
            act.delay_min_lag, act.delay_max_lag = (round(x * 1e-3 / cfg.sim.mujoco.timestep) for x in a.delay_ms)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    term = env.action_manager.get_term("joint_pos")
    robot, ids, h = term._entity, term._target_ids, env.physics_dt
    order = list(term._target_names)
    default = robot.data.default_joint_pos[:, ids].clone()
    for j, name in enumerate(order):
        if name.endswith("elbow"):  # off its lower limit (0), where the get-up stands
            default[:, j] = default[:, j].clamp(min=0.3)
    # The robo half hangs in the walking pose. A skill's own pose may have the knees more bent: less inertia around the hip
    # roll, and its swing at 3.7 Hz came out 1.3x smaller than the controller's (dance, 2027-01-01).
    for pattern, off in (getattr(cfg.commands.get("skill"), "start_pose_offset", None) or {}).items():
        for j, name in enumerate(order):
            if re.fullmatch(pattern, name):
                default[:, j] += off
    root = torch.zeros(a.num_envs, 13)
    root[:, :3] = env.scene.env_origins + torch.tensor([0.0, 0.0, 0.8])
    root[:, 3] = 1.0
    state: dict = {}

    def apply_actions() -> None:  # instead of the task's: only the targets differ, the rest is the task's
        robot.write_root_state_to_sim(root)
        k = state["k"]
        s = k * h / POLICY_DT
        i, w = int(s + 1e-9), s % 1.0 if s % 1.0 < 1 - 1e-9 else 0.0
        target = default + state["table"][i] + (state["table"][i + 1] - state["table"][i]) * w
        robot.set_joint_position_target(target - robot.data.encoder_bias[:, ids], joint_ids=ids)
        robot.set_joint_velocity_target(torch.zeros_like(target), joint_ids=ids)
        robot.set_joint_effort_target(torch.zeros_like(target), joint_ids=ids)
        term._record_encoder()  # the task's own readings
        term._sub = getattr(term, "_sub", 0) + 1
        if hasattr(term, "_fresh"):
            term._fresh[:] = False
        state["dq"].append(term.measured_vel()[:, ids].numpy().copy())
        state["q"].append(qdd_encoder_joint_pos(robot)[:, ids].numpy().copy())
        state["target"].append(target.numpy().copy())
        state["k"] = k + 1

    term.apply_actions = apply_actions
    out = {"task": a.task, "freqs_hz": FREQS, "joints": JOINTS, "response": {}, "speed": {}}
    n_steps = round(T_END / env.step_dt)
    q0 = robot.data.default_joint_pos.clone()
    q0[:, ids] = default
    for shift in range(len(FREQS)):
        f_of = {j: FREQS[(i + shift) % len(FREQS)] for i, j in enumerate(JOINTS)}
        n = round(T_END / POLICY_DT) + 3
        table = torch.zeros(n, len(order))
        for j, name in enumerate(order):
            for joint, f in f_of.items():
                if name.endswith(joint):
                    table[:, j] = AMPLITUDE * torch.sin(2 * math.pi * f * POLICY_DT * torch.arange(n))
        state.update(k=0, table=table, q=[], dq=[], target=[])
        env.reset()
        robot.write_joint_state_to_sim(q0, torch.zeros_like(robot.data.joint_vel))
        for _ in range(n_steps):
            env.step(torch.zeros(a.num_envs, len(order)))
        # the controller has the reading of the physics step before
        target = np.stack(state["target"][1:])
        t = np.arange(1, len(state["q"])) * h
        m = t >= T_FIT
        pct = lambda v: [round(float(x), 3) for x in np.percentile(v, (2, 50, 98))]
        for joint, f in f_of.items():
            cols = [j for j, name in enumerate(order) if name.endswith(joint)]
            for key, sig, unit in (("response", "q", 1.0), ("speed", "dq", 2j * math.pi * f)):
                x = np.stack(state[sig][:-1])
                r = np.concatenate([fit(t[m], x[m][:, :, j], f) / fit(t[m], target[m][:, :, j], f) for j in cols])
                r = r / unit
                lag = (-np.angle(r) % (2 * math.pi)) / (2 * math.pi * f) * 1e3
                out[key][f"{joint} {f:g} Hz"] = {"gain": pct(np.abs(r)), "lag_ms": pct(lag)}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for key in ("response", "speed"):
        for k, v in sorted(out[key].items()):
            print(f"{key:9s}{k:20s} gain {v['gain']}  delay {v['lag_ms']} ms")


if __name__ == "__main__":
    main()
