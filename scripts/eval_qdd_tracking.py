"""Does a QDD biped (with arms) walking policy follow the command in every direction? CPU.

    uv run python scripts/eval_qdd_tracking.py flat  policy.onnx
    uv run python scripts/eval_qdd_tracking.py rough policy.onnx --levels 2 5

2026-12-27: every rough policy (arms7 .. rough_p) only walked forward and nobody had
noticed, because eval_qdd_constraints.py only commands vx. Here each env holds one command
of COMMANDS for the whole run (domain randomisation on, no pushes); per command it reports
the mean body-frame velocity after SKIP_S, the share of the command that was followed
(1 = exact, 0 = ignored), the cross-axis drift, falls and the swing apex of the lower foot.

``rough`` puts each env on a terrain row / column of the training terrain (--levels: rows,
0 = easiest). ``--task`` evaluates in another registered task (default: the arms tasks).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import qdd_biped_arms as A

SKIP_S = 1.5
COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "fwd 0.1": (0.1, 0.0, 0.0),
    "fwd 0.2": (0.2, 0.0, 0.0),
    "fwd 0.4": (0.4, 0.0, 0.0),
    "back 0.2": (-0.2, 0.0, 0.0),
    "left 0.1": (0.0, 0.1, 0.0),
    "left 0.2": (0.0, 0.2, 0.0),
    "right 0.2": (0.0, -0.2, 0.0),
    "turn 0.4": (0.0, 0.0, 0.4),
    "turn 0.8": (0.0, 0.0, 0.8),
    "turn -0.8": (0.0, 0.0, -0.8),
    "mix": (0.2, 0.1, -0.5),
}


def make_cfg(a):
    default = A.ROUGH_ARMS_TASK_ID if a.kind == "rough" else A.VELOCITY_ARMS_TASK_ID
    cfg = load_env_cfg(a.task or default, play=False)
    cfg.scene.num_envs = a.per * len(COMMANDS)
    cfg.curriculum = {}
    tw = cfg.commands["twist"]
    for f in ("rel_standing_envs", "rel_turn_in_place_envs", "rel_forward_envs", "rel_heading_envs"):
        setattr(tw, f, 0.0)
    for f in ("rel_axis_forward", "rel_axis_backward", "rel_axis_lateral", "rel_axis_turn"):
        if hasattr(tw, f):
            setattr(tw, f, 0.0)
    tw.resampling_time_range = (1.0e9, 1.0e9)
    cfg.episode_length_s = 1.0e6
    if not a.push:
        cfg.events.pop("push_robot", None)
    return cfg


def run(a) -> dict:
    import onnxruntime as ort

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = make_cfg(a)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(a.onnx, so)
    iname = sess.get_inputs()[0].name
    robot = env.scene["robot"]
    B = env.num_envs
    cmd = torch.tensor([c for c in COMMANDS.values() for _ in range(a.per)], dtype=torch.float)
    if a.kind == "rough":
        t = env.scene.terrain
        rows = torch.tensor(a.levels)[torch.arange(B) % len(a.levels)]
        cols = (torch.arange(B) // len(a.levels)) % t.terrain_origins.shape[1]
        t.terrain_levels[:], t.terrain_types[:] = rows, cols
        t.env_origins[:] = t.terrain_origins[rows, cols]
    term = env.command_manager.get_term("twist")
    env.reset()

    def force_command():
        term.vel_command_b[:] = cmd
        if hasattr(term, "vel_command_w"):
            term.vel_command_w[:] = cmd
        term.is_standing_env[:] = False

    force_command()
    act = torch.zeros(B, env.action_manager.total_action_dim)
    obs = env.step(act)[0]
    sites = [robot.find_sites(n)[0][0] for n in ("l_foot_site", "r_foot_site")]
    alive = torch.ones(B, dtype=torch.bool)
    vel, n_vel, fz = torch.zeros(B, 3), torch.zeros(B), []
    skip = round(SKIP_S / env.step_dt)
    for k in range(round(a.seconds / env.step_dt)):
        force_command()
        x = obs["actor"].numpy().astype(np.float32)
        act = torch.tensor(np.concatenate([sess.run(None, {iname: x[i : i + 1]})[0] for i in range(B)]))
        obs, _, done, _, _ = env.step(act)
        alive &= ~done
        if k >= skip:
            v = torch.cat((robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]), 1)
            vel += v * alive[:, None]
            n_vel += alive
            fz.append(robot.data.site_pos_w[:, sites, 2].clone())
    vel = vel / n_vel.clamp(min=1)[:, None]
    z = torch.stack(fz, 1)
    apex = 100 * (torch.quantile(z, 0.97, 1) - torch.quantile(z, 0.03, 1)).amin(1)
    out = {}
    for j, (name, c) in enumerate(COMMANDS.items()):
        i = slice(j * a.per, (j + 1) * a.per)
        ok = n_vel[i] > 0
        v = vel[i][ok].mean(0)
        c = torch.tensor(c)
        # share of the command followed: projection, angular scaled to the 0.2 m/s <-> 0.8 rad/s range
        s = torch.tensor([1.0, 1.0, 0.25])
        follow = float(((v * s) @ (c * s)) / ((c * s) @ (c * s))) if c.abs().sum() > 0 else None
        out[name] = dict(
            vx=round(float(v[0]), 3), vy=round(float(v[1]), 3), wz=round(float(v[2]), 3),
            follow=None if follow is None else round(follow, 2),
            fell=round(float((~alive[i]).float().mean()), 2),
            apex_cm=round(float(apex[i][alive[i]].median()), 1) if alive[i].any() else None,
        )
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["flat", "rough"])
    ap.add_argument("onnx")
    ap.add_argument("--task")
    ap.add_argument("--per", type=int, default=6, help="envs per command")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--levels", type=int, nargs="*", default=[2, 5])
    ap.add_argument("--push", action="store_true", help="keep the training pushes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = run(a)
    print(f"{a.onnx}  {a.kind}{' level ' + str(a.levels) if a.kind == 'rough' else ''}")
    print(f"{'command':10s} {'vx':>6s} {'vy':>6s} {'wz':>6s} {'follow':>6s} {'fell':>5s} {'apex':>5s}")
    for k, r in out.items():
        print(f"{k:10s} {r['vx']:6.2f} {r['vy']:6.2f} {r['wz']:6.2f} {str(r['follow']):>6s} {r['fell']:5.2f} {str(r['apex_cm']):>5s}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
