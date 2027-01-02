"""Record one episode of a "Real" task for the robo repo's check that the robot's controller
(Rust, controller/crates/mochi_core/src/controller_check.rs) makes the same policy input and the
same joint targets as the training: every physics substep the readings the controller would get
(encoders, gyro, accelerometer) and the joint targets, every policy step the observation and
the action.

    uv run scripts/record_controller_check.py TASK_ID OUT.json [--onnx policy.onnx] [--steps N] [--seed 1]

Without --onnx the actions are smooth made-up signals. RUN IT, AND THE CHECK, BEFORE EVERY
TRAINING: jump run 1 (2026-12-28) was 16/16 here and 0/8 on the controller (robo L199).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot.qdd_biped_constants import QDD_ARM_SIDE_JOINTS
from mjlab_microduck.robot.qdd_v2 import TASK_SUFFIX
from mjlab_microduck.tasks import qdd_biped_real as R
from mjlab_microduck.tasks import qdd_biped_real_skills as S
from mjlab_microduck.tasks import qdd_biped_stairs as T
from mjlab_microduck.tasks import qdd_biped_track as K
from mjlab_microduck.tasks.mdp import qdd_feed_forward_gain


def policy_io(task: str) -> dict:
    task = task.removesuffix(TASK_SUFFIX)
    if task == S.GETUP_REAL_TASK_ID:
        return S.build_getup_real_policy_io()
    if task == S.JUMP_REAL_TASK_ID:
        return S.build_jump_real_policy_io()
    if task == S.DANCE_REAL_TASK_ID:
        return S.build_dance_real_policy_io()
    if task == K.TASK_ID:
        return K.build_track_policy_io()
    if task == T.TASK_ID:
        return T.build_stairs_policy_io()
    return R.build_real_policy_io(task)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("out", type=Path)
    p.add_argument("--onnx", default="")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--start", choices=("supine", "prone"), default="supine", help="get-up: lying on its back / front")
    p.add_argument("--twist", type=float, nargs=3, default=(0.2, 0.0, 0.3), help="walking command")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    base = a.task.removesuffix(TASK_SUFFIX)
    cfg = load_env_cfg(a.task, play=base != S.GETUP_REAL_TASK_ID)
    if base == S.GETUP_REAL_TASK_ID:  # play starts on one side only: take its noise off here
        cfg.observations["actor"].enable_corruption = False
        if not getattr(cfg.actions["joint_pos"], "gravity_every_reading", False):  # (that one has walk_kp already)
            cfg.actions["joint_pos"].gravity_filter_kp = (1.0, 1.0)  # robot.toml mahony_kp
        for t in cfg.observations["actor"].terms.values():
            t.delay_min_lag = t.delay_max_lag = 0
            if "max_angle_deg" in t.params:
                t.params["max_angle_deg"] = 0.0
    if "floor_map" in cfg.observations["actor"].terms:  # the replay has no camera: both sides feed the flat floor
        cfg.observations["actor"].terms["floor_map"].params["blind_share"] = 1.0
        ground = load_env_cfg(a.task).scene.terrain.terrain_generator.sub_terrains
        gen = cfg.scene.terrain.terrain_generator  # and walk on it, not on the stairs of the play env
        gen.sub_terrains = {k: v for k, v in ground.items() if "flat" in k}
        cfg.events.pop("next_place", None)
    cfg.scene.num_envs = 1
    if getattr(cfg.commands.get("twist"), "schedule", None):
        cfg.commands["twist"].schedule = ()
    cfg.seed = a.seed
    env = ManagerBasedRlEnv(cfg, device="cpu")
    term = env.action_manager.get_term("joint_pos")
    data = term._entity.data
    ids = term._target_ids
    order = list(term._target_names)
    if len(getattr(term, "side_ids", ())):  # joints of the table only: the controller drives them too
        ids = torch.cat([ids, term.side_ids])
        order += list(QDD_ARM_SIDE_JOINTS)
    from mjlab.utils.lab_api.math import quat_apply_inverse

    sub: list[dict] = []
    v_prev = [torch.zeros(3)]
    inner = term.apply_actions

    def row(x: torch.Tensor) -> list[float]:
        return [round(float(v), 5) for v in x.reshape(-1)]

    def apply_actions() -> None:
        v = data.root_link_lin_vel_w[0].clone()
        acc = (v - (v if not sub else v_prev[0])) / env.physics_dt
        acc[2] += 9.81
        v_prev[0] = v
        rec = {
            "gyro": row(data.root_link_ang_vel_b[0]),
            "acc": row(quat_apply_inverse(data.root_link_quat_w, acc[None])[0]),
            "quat": row(data.root_link_quat_w[0]),
        }
        inner()
        rec["q"] = row((term._enc_q if hasattr(term, "_enc_q") else term._q_hist[:, term._sub - 1])[0, ids])
        # the raw encoder speed of this substep (the controller averages it itself)
        dq = term._enc_dq[:, (term._enc_k - 1) % term._enc_dq.shape[1]] if hasattr(term, "_enc_dq") else None
        rec["dq"] = row((term._dq_hist[:, term._sub - 1] if dq is None else dq)[0, ids])
        tau = data.joint_effort_target[0, ids]
        flex = term._entity.__dict__.get("_qdd_flex")
        if flex is not None:
            tau = tau / qdd_feed_forward_gain(term._entity)[0, ids]
        rec["target"] = row(data.joint_pos_target[0, ids] + data.encoder_bias[0, ids])
        rec["dq_target"] = row(data.joint_vel_target[0, ids])
        rec["tau_ff"] = row(tau)
        if "floor_map" in cfg.observations["actor"].terms:  # which foot carries the robot: the floor map asks the legs
            rec["tau"] = row(data.qfrc_actuator[0, ids])
        sub.append(rec)

    term.apply_actions = apply_actions
    policy = None
    if a.onnx:
        import onnxruntime as ort

        sess = ort.InferenceSession(a.onnx)
        name = sess.get_inputs()[0].name
        policy = lambda x: sess.run(None, {name: x})[0]
    obs, _ = env.reset()
    walk = base not in (S.GETUP_REAL_TASK_ID, S.JUMP_REAL_TASK_ID, S.DANCE_REAL_TASK_ID, K.TASK_ID)
    if base == S.GETUP_REAL_TASK_ID:
        ev = env.event_manager.get_term_cfg("reset_getup").func

        def lying() -> bool:  # a plain start on that side, not one from the middle of the motion
            i = int(ev.index[0])
            return i >= 0 and not bool(ev.is_path[i]) and bool(ev.prone[i]) == (a.start == "prone")

        for _ in range(500):
            if lying():
                break
            obs, _ = env.reset()
        assert lying(), f"no {a.start} start found"
    sub.clear()
    if walk:  # the controller's clock starts at 0 and advances before its first observation
        gait = env.command_manager.get_term("gait")
        gait.phase[:] = env.step_dt / gait.cfg.period_s
    steps = []
    for k in range(a.steps):
        if walk:
            tw = env.command_manager.get_term("twist")
            for x in (tw.vel_command_b, tw.vel_command_w):
                x[:] = torch.tensor(a.twist)
            tw.is_standing_env[:] = tw.is_heading_env[:] = tw.is_world_env[:] = False
            tw.time_left[:] = 1e6
            if k == 0:
                env.observation_manager._obs_buffer = None
                obs = env.observation_manager.compute()
        x = obs["actor"].numpy().astype(np.float32)
        n = env.action_manager.total_action_dim
        act = policy(x) if policy else np.array([[0.3 * math.sin(0.25 * k + 0.7 * j) for j in range(n)]], np.float32)
        steps.append({"obs": row(torch.tensor(x)), "action": row(torch.tensor(act))})
        obs, _, dead, _, _ = env.step(torch.tensor(steps[-1]["action"])[None])
        if bool(dead[0]):
            print(f"the episode ended at step {k}")
            break
    d = int(cfg.decimation)
    out = {
        "task": a.task,
        "physics_dt": env.physics_dt,
        "decimation": d,
        "twist": list(a.twist) if walk else [0.0, 0.0, 0.0],
        "joint_order": order,
        "policy_io": policy_io(a.task),
        "steps": steps,
        "substeps": sub[: len(steps) * d],
    }
    a.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"{a.out}: {len(steps)} steps, {len(out['substeps'])} substeps, {a.out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
