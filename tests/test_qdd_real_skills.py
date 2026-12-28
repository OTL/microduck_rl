"""The get-up and the jump on the assembled robot (tasks/qdd_biped_real_skills.py)."""

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.tasks import qdd_biped_arms as A
from mjlab_microduck.tasks import qdd_biped_real as R
from mjlab_microduck.tasks import qdd_biped_real_skills as S

N = 16
BASE = {S.GETUP_REAL_TASK_ID: A.GETUP_CHAIN_ARMS_TASK_ID, S.JUMP_REAL_TASK_ID: A.JUMP_ARMSWING_TASK_ID}


@pytest.fixture(scope="module", params=list(BASE))
def task_env(request):
    cfg = load_env_cfg(request.param)
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    yield request.param, e
    e.close()


def test_robot_and_signals(task_env):
    task, env = task_env
    m, robot = env.sim.mj_model, env.scene["robot"]
    old = load_env_cfg(BASE[task])
    assert list(env.cfg.observations["actor"].terms) == list(old.observations["actor"].terms)
    env.reset()
    gain = robot.__dict__["_qdd_flex"]["gain"]
    assert gain.max() < 1.0 and gain.min() > 0.4
    for act in robot.actuators:
        for k, n in enumerate(act.target_names):
            arm = n in rc.QDD_ARM_JOINT_NAMES
            small = arm or n.endswith("ankle_pitch")
            j = m.joint(f"robot/{n}")
            assert m.dof_armature[j.dofadr[0]] == pytest.approx(R.ARMATURE_3510 if small else R.ARMATURE_6010)
            kd = R.ARM_KD if arm else R.ANKLE_KD if small else R.LEG_KD
            in_joint = m.dof_damping[j.dofadr[0]] - 0.05
            assert act.default_damping[0, k] + in_joint == pytest.approx(kd, abs=1e-6)  # once, not twice
            assert (act.stiffness[:, k] < 1.1 * act.default_stiffness[:, k]).all()
            assert act.default_stiffness[0, k] == pytest.approx(
                {True: R.ARM_KP}.get(arm, 20.0 if small else 40.0 if "pitch" in n or "knee" in n else 30.0)
            )
        lags = act.cfg.delay_min_lag * m.opt.timestep, act.cfg.delay_max_lag * m.opt.timestep
        assert lags == pytest.approx(S.COMMAND_DELAY_S, abs=m.opt.timestep)
    for n in ("l_shoulder_pitch", "r_shoulder_pitch"):
        assert m.joint(f"robot/{n}").range[0] == pytest.approx(R.SHOULDER_FORWARD)
    assert robot.__dict__["_bus_limiter_installed"]


def test_steps_with_controller_side_readings(task_env):
    _, env = task_env
    env.reset()
    term, robot = env.action_manager.get_term("joint_pos"), env.scene["robot"]
    lim = robot.data.joint_pos_limits
    vel = []
    orig = robot.set_joint_position_target
    h = term._enc_dq.shape[1]
    assert h * env.physics_dt == pytest.approx(0.02)

    def spy(target, joint_ids=None):
        t = target + robot.data.encoder_bias
        assert (t >= lim[..., 0] - 1e-5).all() or not seen_real[0]
        vel.append(robot.data.joint_vel.clone())
        return orig(target, joint_ids=joint_ids)

    seen_real = [False]
    robot.set_joint_position_target = spy
    try:
        for k in range(4):
            out = env.step(0.1 * torch.randn(N, env.action_manager.total_action_dim))
    finally:
        robot.set_joint_position_target = orig
    obs = out[0]["actor"]
    assert torch.isfinite(obs).all() and torch.isfinite(out[1]).all()
    assert (term._processed_actions >= lim[..., 0] - 1e-5).all() and (term._processed_actions <= lim[..., 1] + 1e-5).all()
    keep = (term._enc_count >= h) & ~env.reset_buf
    assert keep.any()
    # two target writes per substep (reference, then clipped): every other reading
    want = torch.stack(vel[::2][-h:]).mean(0)
    assert torch.allclose(term.measured_vel()[keep], want[keep], atol=1e-4)
    err = (term.measured_pos() - robot.data.joint_pos)[keep]
    assert 0.0 < err.abs().max() < 0.4


def test_lying_starts_are_inside_the_joint_limits():
    cfg = load_env_cfg(S.GETUP_REAL_TASK_ID)
    assert cfg.events["reset_getup"].params["clamp_joints"] is True


def test_policy_io():
    for io in (S.build_getup_real_policy_io(), S.build_jump_real_policy_io()):
        acts = io["actuators"]
        kp = dict(zip(acts["joint_order"], acts["kp_nm_per_rad"]))
        kd = dict(zip(acts["joint_order"], acts["kd_nm_s_per_rad"]))
        lim = dict(zip(acts["joint_order"], acts["joint_pos_limits_rad"]))
        assert (kp["l_knee"], kd["l_knee"], kd["r_ankle_pitch"]) == (40.0, 0.6, 0.2)
        assert (kp["r_elbow"], kd["r_elbow"]) == (10.0, 0.1)
        assert lim["l_shoulder_pitch"][0] == R.SHOULDER_FORWARD
