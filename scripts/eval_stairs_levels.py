"""How a stairs policy does in its own training, per kind of ground and terrain row (CPU).

    uv run scripts/eval_stairs_levels.py policy.onnx [--levels 1 3 5] [--envs 128] [--seconds 12]

Per kind of ground: share of the robots that fell, share of the command followed, and what ended the episode. The rows
of the training log mix all of this into one number; the robots go one row down per fall.
"""

import argparse
import os
from collections import Counter

os.environ["QDD_ROBOT"] = "v2"  # before mjlab, which loads the tasks
import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK = "Mjlab-Velocity-Stairs-QddBipedArmsRealImu-MochiV2"
import mjlab_microduck.tasks  # noqa: E402, F401  (registers the tasks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--levels", type=int, nargs="*", default=[1, 3, 5])
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--kinds", nargs="*", help="only these kinds of ground, in equal numbers")
    ap.add_argument("--no-stall", action="store_true", help="do not end episodes that stand still")
    a = ap.parse_args()

    cfg = load_env_cfg(TASK, play=False)
    cfg.scene.num_envs = a.envs
    for name in [n for n in cfg.curriculum if "terrain" in n]:
        cfg.curriculum.pop(name)
    if a.no_stall:
        cfg.terminations.pop("stalled")
    env = ManagerBasedRlEnv(cfg, device="cpu")
    net = ort.InferenceSession(a.policy)
    inp = net.get_inputs()[0].name
    terrain, tm = env.scene.terrain, env.termination_manager
    kinds = list(terrain.cfg.terrain_generator.sub_terrains)
    types = terrain.terrain_types
    if a.kinds:
        types[:] = torch.tensor([kinds.index(a.kinds[i % len(a.kinds)]) for i in range(a.envs)])
    for level in a.levels:
        terrain.terrain_levels[:] = level
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, types]
        env.reset()
        obs, _ = env.reset()
        alive = torch.ones(a.envs, dtype=torch.bool)
        follow, n = torch.zeros(a.envs), 0
        why = {k: Counter() for k in kinds}
        over, slow, peak = torch.zeros(a.envs), torch.zeros(a.envs), torch.zeros(a.envs)
        for _ in range(int(a.seconds / env.step_dt)):
            o = obs["actor"].cpu().numpy().astype(np.float32)
            act = torch.tensor(np.concatenate([net.run(None, {inp: row[None]})[0] for row in o]))
            obs, _, terminated, _, _ = env.step(act)
            for i in torch.nonzero(terminated & alive).flatten().tolist():
                for t in tm.active_terms:
                    if tm.get_term(t)[i]:
                        why[kinds[types[i]]][t] += 1
            alive &= ~terminated
            term = env.reward_manager.get_term_cfg("follow_lin").func
            follow += torch.where(alive, term.episode_mean(), torch.zeros(1))
            cmd = env.command_manager.get_command("twist")[:, :2]
            c = cmd.norm(dim=1)
            ahead = (term.v[:, :2] * cmd).sum(1) / c.clamp(min=1e-3) - c
            ahead = torch.where(alive & (c > 0.1), ahead, torch.zeros(1))
            over += ahead
            slow += (ahead - slow) * env.step_dt / 0.5  # the last half a second or so
            peak = torch.maximum(peak, slow)
            n += 1
        print(f"row {level}")
        for i, k in enumerate(kinds):
            m = types == i
            if not m.any():
                continue
            print(
                f"  {k:8s} fell {int((~alive[m]).sum()):2d}/{int(m.sum()):2d}  follow {follow[m & alive].mean() / n:.2f}"
                f"  faster than asked {over[m & alive].mean() / n:+.2f} m/s"
                f" (peak {peak[m & alive].mean():.2f}, before a fall {peak[m & ~alive].mean():.2f})  {dict(why[k])}",
                flush=True,
            )


if __name__ == "__main__":
    main()
