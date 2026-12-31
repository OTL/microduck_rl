"""The quiet walking tasks: the swing that lands at zero speed, the cost of a fast descent, the weight ramp."""

import math
from types import SimpleNamespace as N

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import qdd_biped_real as R

ROUGH = "Mjlab-Velocity-Rough-QddBipedArmsRealImu"


def test_soft_swing_lands_at_zero_speed():
    p = torch.linspace(0, 1, 1001)
    assert torch.equal(mdp.qdd_swing_profile(p, None), torch.sin(math.pi * p))  # the other tasks: as before
    h = mdp.qdd_swing_profile(p, 0.4)
    assert abs(float(p[h.argmax()]) - 0.4) < 0.002 and float(h.max()) == pytest.approx(1.0, abs=1e-4)
    slope = torch.diff(h) / 0.001
    assert abs(float(slope[0])) < 0.4 and abs(float(slope[-1])) < 0.05
    assert abs(float(torch.diff(mdp.qdd_swing_profile(p, None))[-1] / 0.001)) > 3.0


def test_weights_ramp_from_where_the_run_starts():
    terms = {"a": N(weight=0.0)}
    env = N(common_step_counter=0, reward_manager=N(get_term_cfg=terms.get))
    ramp = mdp.qdd_ramp_weights(None, env)
    ramp(env, None, {"a": (-1.0, -3.0)}, 100)
    env.common_step_counter = 84_000  # the checkpoint of the walking task
    ramp(env, None, {"a": (-1.0, -3.0)}, 100)
    assert terms["a"].weight == -1.0
    env.common_step_counter += 50
    ramp(env, None, {"a": (-1.0, -3.0)}, 100)
    assert terms["a"].weight == pytest.approx(-2.0)
    env.common_step_counter += 500
    ramp(env, None, {"a": (-1.0, -3.0)}, 100)
    assert terms["a"].weight == -3.0


def test_quiet_task_resumes_the_walking_policy():
    walk, quiet = load_env_cfg(ROUGH), load_env_cfg(ROUGH + R.QUIET_SUFFIX)
    for group in ("actor", "critic"):
        assert list(walk.observations[group].terms) == list(quiet.observations[group].terms)
    # walk_rough_a1 was trained by the task without the controller's gravity filter
    assert load_rl_cfg(ROUGH + R.QUIET_SUFFIX).experiment_name == load_rl_cfg(R.ROUGH_REAL_TASK_ID).experiment_name
    assert "soft_peak" not in walk.rewards["gait_swing_height"].params
    for w in (R.QUIET_START, R.QUIET_WEIGHTS):
        assert all((v > 0) == k.startswith("follow_") for k, v in w.items())
    # its own copy of the settings: the walking tasks keep theirs
    assert load_rl_cfg(ROUGH + R.QUIET_SUFFIX).algorithm.entropy_coef == R.QUIET_ENTROPY
    assert load_rl_cfg(ROUGH).algorithm.entropy_coef == 0.01


def test_descent_cost():
    cfg = load_env_cfg("Mjlab-Velocity-Flat-QddBipedArmsRealImu" + R.QUIET_SUFFIX)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        term = env.reward_manager.get_term_cfg("quiet_descent")
        fn, params = term.func, term.params
        # the sole of v1.1: a box, corners on the floor side and around the foot site
        c = fn.corners
        assert c.shape == (2, 4, 3)
        assert (c[..., 2].abs() < 2e-3).all()
        assert (c[:, :2, 0] > 0.05).all() and (c[:, 2:, 0] < -0.03).all()
        robot = env.scene["robot"]
        for v, lo, hi in ((0.0, 0.0, 1e-6), (-1.0, 0.2, 2.0)):  # the robot comes down at v
            vel = torch.zeros(2, 6)
            vel[:, 2] = v
            robot.write_root_link_velocity_to_sim(vel)
            robot.write_joint_velocity_to_sim(torch.zeros_like(robot.data.joint_vel))
            env.sim.forward()
            cost = fn(env, **params)
            assert (cost >= lo).all() and (cost <= hi).all(), (v, cost)
    finally:
        env.close()
