"""Points a step on steps down, going on against waiting (CPU, about 1.5 min).

    QDD_ROBOT=v2 uv run scripts/stairs_go_or_wait.py policy.onnx [--row 7] [--seconds 6]

If waiting pays more, the policy will learn to wait at the edge (stairs run 7, robo docs/lessons.md): run it after every
change of a reward that touches the stairs task. ``stalled`` is off, so that waiting is seen. 24 robots on the "down"
stairs of one row (row r: about 3 + 1.8 r cm), or on other ground: --kinds slope_up."""

import argparse

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks import qdd_biped_stairs as S

ROBOTS = 24


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--row", type=int, default=7)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--kinds", nargs="*", default=["down_25", "down_30"])
    a = ap.parse_args()
    cfg = load_env_cfg(S.TASK_ID + "-MochiV2")
    cfg.scene.num_envs = ROBOTS
    for n in [n for n in cfg.curriculum if "terrain" in n]:
        cfg.curriculum.pop(n)
    cfg.terminations.pop("stalled")
    torch.manual_seed(1)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    net = ort.InferenceSession(a.policy)
    inp = net.get_inputs()[0].name
    t = env.scene.terrain
    kinds = list(t.cfg.terrain_generator.sub_terrains)
    t.terrain_types[:] = torch.tensor([kinds.index(a.kinds[i % len(a.kinds)]) for i in range(ROBOTS)])
    t.terrain_levels[:] = a.row
    t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
    obs, _ = env.reset()
    twist, rew, rob = env.command_manager.get_term("twist"), env.reward_manager, env.scene["robot"].data
    points = {k: torch.zeros(len(rew.active_terms)) for k in ("going", "waiting")}
    steps, ends, made = dict.fromkeys(points, 0), {}, torch.ones(ROBOTS)
    for _ in range(int(a.seconds / env.step_dt)):
        x = obs["actor"].cpu().numpy().astype(np.float32)
        act = torch.tensor(np.concatenate([net.run(None, {inp: r[None]})[0] for r in x]))
        obs, _, term, out, _ = env.step(act)
        v = rob.root_link_lin_vel_w
        ahead = v[:, 0] * torch.cos(twist.direction) + v[:, 1] * torch.sin(twist.direction)
        share = ahead / twist.asked[:, 0].clamp(min=0.1)
        made = torch.where(term | out, torch.ones(ROBOTS), made + env.step_dt * (share - made))  # 1 s average
        left = (rob.root_link_pos_w - t.env_origins)[:, :2].norm(dim=1) > S.PLATFORM / 2  # has left the platform
        told = twist.held & ~twist.is_standing_env
        for k, m in (("going", told & left & (made > 0.4)), ("waiting", told & (made < 0.2))):
            points[k] += rew._step_reward[m].sum(0)
            steps[k] += int(m.sum())
        for n in env.termination_manager.active_terms:
            ends[n] = ends.get(n, 0) + int(env.termination_manager.get_term(n).sum())
    p = {k: (x / max(steps[k], 1)).numpy() for k, x in points.items()}
    print(f"row {a.row}: steps {steps}, ends {({k: v for k, v in ends.items() if v})}")
    print(f"{'':28s} going waiting\n{'total':28s} {p['going'].sum():6.2f} {p['waiting'].sum():6.2f}")
    for i in np.argsort(p["going"] - p["waiting"]):
        if max(abs(p["going"][i]), abs(p["waiting"][i])) > 0.05:
            print(f"{rew.active_terms[i]:28s} {p['going'][i]:6.2f} {p['waiting'][i]:6.2f}")


if __name__ == "__main__":
    main()
