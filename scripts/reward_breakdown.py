"""Points per reward term while the robot is upright and told to move (CPU).

    uv run scripts/reward_breakdown.py <TASK_ID> policy.onnx|zero [--envs 32] [--seconds 8]

"zero" sends zero actions: a robot that only stands. Run it next to the walking policy before a
training whose penalties went up: if standing still scores close to walking, the policy will learn
to stand (robo docs/lessons.md L243). Only moving commands count, so the averages of the two compare.
Quiet tasks are scored with their final weights, not with the start of their ramp.
"""

import argparse

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab_microduck.tasks import qdd_biped_real as R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("policy", help="ONNX with the normalizer baked in, or 'zero'")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args()

    cfg = load_env_cfg(a.task, play=False)
    cfg.scene.num_envs = a.envs
    env = ManagerBasedRlEnv(cfg, device="cpu")
    rm = env.reward_manager
    net = None if a.policy == "zero" else ort.InferenceSession(a.policy)
    obs, _ = env.reset()
    sums, count, falls = dict.fromkeys(rm.active_terms, 0.0), 0, 0
    for _ in range(int(a.seconds / env.step_dt)):
        if "Quiet" in a.task:  # the curriculum writes the ramp's weights back on every reset
            for k, w in R.QUIET_WEIGHTS.items():
                rm.get_term_cfg(k).weight = w
        if net is None:
            act = torch.zeros(a.envs, env.action_manager.total_action_dim)
        else:
            o, name = obs["actor"].cpu().numpy().astype(np.float32), net.get_inputs()[0].name
            act = torch.tensor(np.concatenate([net.run(None, {name: row[None]})[0] for row in o]))
        cmd = env.command_manager.get_command("twist")
        moving = cmd[:, :2].norm(dim=1) + 0.3 * cmd[:, 2].abs() > 0.1
        upright = env.scene["robot"].data.projected_gravity_b[:, 2] < -0.94
        use = moving & upright & (env.episode_length_buf > 50)
        obs, _, terminated, _, _ = env.step(act)
        falls += int(terminated.sum())
        count += int(use.sum())
        for i, name in enumerate(rm.active_terms):
            sums[name] += float(rm._step_reward[use, i].sum())
    if not count:
        raise SystemExit("no upright step with a moving command: raise --envs or --seconds")
    print(f"{a.task} {a.policy}: {falls} terminations in {a.envs * a.seconds:.0f} robot-s")
    for name, v in sorted(sums.items(), key=lambda x: x[1]):
        print(f"  {name:28s} {v / count:8.3f}   (weight {rm.get_term_cfg(name).weight})")
    print(f"  {'total':28s} {sum(sums.values()) / count:8.3f}")


if __name__ == "__main__":
    main()
