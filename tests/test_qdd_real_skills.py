"""The get-up and the jump on the assembled robot (tasks/qdd_biped_real_skills.py)."""

import numpy as np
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
        want = S.COMMAND_DELAY_S
        assert lags == pytest.approx(want, abs=m.opt.timestep)
    # the get-up leans on its hands: no simulated stop where the robot has none
    getup = task == S.GETUP_REAL_TASK_ID
    want = R.ARM_FREE_RANGE if getup else {"shoulder_pitch": R.SHOULDER_FORWARD, "elbow": 0.0}
    for n in rc.QDD_ARM_JOINT_NAMES:
        assert m.joint(f"robot/{n}").range[0] == pytest.approx(want[n[2:]])
    assert robot.__dict__["_bus_limiter_installed"]


def test_steps_with_controller_side_readings(task_env):
    _, env = task_env
    env.reset()
    term, robot = env.action_manager.get_term("joint_pos"), env.scene["robot"]
    vel, flex = [], []
    orig = robot.set_joint_position_target
    h = term._enc_dq.shape[1]
    assert h * env.physics_dt == pytest.approx(0.02)

    def spy(target, joint_ids=None):
        vel.append(robot.data.joint_vel.clone())
        flex.append(term._enc_flex.clone())
        return orig(target, joint_ids=joint_ids)

    robot.set_joint_position_target = spy
    try:
        for k in range(4):
            out = env.step(0.1 * torch.randn(N, env.action_manager.total_action_dim))
    finally:
        robot.set_joint_position_target = orig
    obs = out[0]["actor"]
    assert torch.isfinite(obs).all() and torch.isfinite(out[1]).all()
    lim = term._target_lim
    for k, n in enumerate(term.target_names):
        if n in rc.QDD_ARM_JOINT_NAMES:
            assert lim[0, k, 0] == pytest.approx(0.0 if n.endswith("elbow") else R.SHOULDER_FORWARD)
    assert (term._processed_actions >= lim[..., 0] - 1e-5).all() and (term._processed_actions <= lim[..., 1] + 1e-5).all()
    keep = (term._enc_count >= h + 2) & ~env.reset_buf
    assert keep.any()
    # two target writes per substep (reference, then clipped): every other reading
    want = torch.stack(vel[::2][-h:]).mean(0) + (flex[-1] - flex[::2][-h - 1]) / 0.02
    assert torch.allclose(term.measured_vel()[keep], want[keep], atol=1e-4)
    # with the link's speed alone jump run 2 shook at 25 Hz on the controller and not here
    assert (want - torch.stack(vel[::2][-h:]).mean(0))[keep].abs().max() > 0.3
    err = (term.measured_pos() - robot.data.joint_pos)[keep]
    assert 0.0 < err.abs().max() < 0.4


def test_getup_library_and_references():
    """Falls inside the controller's limits; the references too, the roll for starts on the back."""
    lib = np.load(rc.QDD_GETUP_REAL_STATES_NPZ)
    names = [str(n) for n in lib["joint_names"]]
    arms = [names.index(n) for n in rc.QDD_ARM_JOINT_NAMES]
    lo = np.array([0.0 if n.endswith("elbow") else R.SHOULDER_FORWARD for n in rc.QDD_ARM_JOINT_NAMES])
    falls = lib["demo_frame"] < 0
    assert (lib["joint_pos"][falls][:, arms] >= lo - 1e-6).all()
    assert lib["remain_s"][~falls].max() > 3.0
    for path in (rc.QDD_GETUP_REAL_DEMO_NPZ, rc.QDD_GETUP_REAL_ROLL_NPZ):
        f = np.load(path)
        order = [[str(n) for n in f["joint_names"]].index(n) for n in rc.QDD_ARM_JOINT_NAMES]
        assert (f["ref_keys"][:, order] >= lo - 1e-6).all()
    ref = S.build_getup_real_policy_io()["reference"]
    assert ref["roll"]["start_face"] == "supine"
    assert len(ref["keys_rad"]) == len(ref["durs_s"]) + 1


def test_the_roll_is_for_starts_on_the_back():
    cfg = load_env_cfg(S.GETUP_REAL_TASK_ID)
    cfg.scene.num_envs = 64
    cfg.events["reset_getup"].params["standing_prob"] = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    term = env.action_manager.get_term("joint_pos")
    ev = env.event_manager.get_term_cfg("reset_getup").func
    fall = ~ev.is_path[ev.index]
    prone = ev.prone[ev.index]
    assert (fall & prone).any() and (fall & ~prone).any()
    assert torch.allclose(term.t[fall & ~prone], torch.tensor(-term.t_roll))
    assert (term.t[fall & prone] == 0).all()
    env.close()


def test_arm_limit_fault():
    from types import SimpleNamespace

    from mjlab_microduck.tasks import mdp

    q = torch.tensor([[-1.3, 0.1], [-1.5, 0.0], [-1.65, 0.0], [0.0, -0.25]])
    asset = SimpleNamespace(data=SimpleNamespace(joint_pos=q), joint_names=["l_shoulder_pitch", "l_elbow"])
    env = SimpleNamespace(scene={"robot": asset}, common_step_counter=10)
    cost = mdp.joints_past_lower_cost(env, S.ARM_LOWER)
    assert torch.allclose(cost, torch.tensor([0.0, 0.1, 0.25, 0.25]))
    assert mdp.joints_past_lower(env, S.ARM_LOWER, 0.2, from_step=10).tolist() == [False, False, True, True]
    assert not mdp.joints_past_lower(env, S.ARM_LOWER, 0.2, from_step=11).any()


def test_policy_io():
    for io in (S.build_getup_real_policy_io(), S.build_jump_real_policy_io()):
        acts = io["actuators"]
        kp = dict(zip(acts["joint_order"], acts["kp_nm_per_rad"]))
        kd = dict(zip(acts["joint_order"], acts["kd_nm_s_per_rad"]))
        lim = dict(zip(acts["joint_order"], acts["joint_pos_limits_rad"]))
        assert (kp["l_knee"], kd["l_knee"], kd["r_ankle_pitch"]) == (40.0, 0.6, 0.2)
        assert (kp["r_elbow"], kd["r_elbow"]) == (10.0, 0.1)
        assert lim["l_shoulder_pitch"][0] == R.SHOULDER_FORWARD


def test_legs_are_the_remade_ones():
    """Masses and inertias of robo PR #389 in the compiled model, mirrored left / right."""
    m = R._real_spec(rc.get_qdd_biped_getup_arms_spec).compile()
    for link, (mass, com, inertia) in R.LEG_INERTIALS.items():
        left, right = m.body(f"l_{link}"), m.body(f"r_{link}")
        for b, y in ((left, 1.0), (right, -1.0)):
            assert abs(b.mass[0] - mass) < 1e-6
            assert np.allclose(b.ipos, [com[0], y * com[1], com[2]], atol=1e-6)
            assert abs(b.inertia.sum() - sum(inertia[:3])) < 1e-7
        assert np.allclose(left.inertia, right.inertia, atol=1e-8)
    for side, y in (("l", 1.0), ("r", -1.0)):  # the knee motor sits 15 mm further in
        ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"{side}_thigh").id and m.geom_pos[g][1] != 0]
        assert len(ids) == 3 and np.allclose(m.geom_pos[ids, 1], y * 0.023, atol=1e-6)
        assert abs(m.joint(f"{side}_hip_pitch").range[1] - np.radians(35)) < 1e-6


def test_jump_starts_in_the_walking_pose_with_the_controllers_signals():
    """Run 1 (2026-12-28) jumped in mjlab only: robo lessons L198 / L199."""
    cfg = S.make_qdd_biped_jump_real_env_cfg()
    dt = cfg.sim.mujoco.timestep
    legs = cfg.scene.entities["robot"].articulation.actuators[0]
    # measured against the controller (robo response_check.py), not guessed: run 2's 10-22 ms was too slow
    assert abs(legs.delay_min_lag * dt - 0.005) < 1e-9 and abs(legs.delay_max_lag * dt - 0.015) < 1e-9
    cfg.scene.num_envs = 32
    cfg.commands["skill"].start_pose_scale = (1.0, 1.0)
    cfg.commands["skill"].start_pose_noise = 0.0
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        sk = env.command_manager.get_term("skill")
        first, knee = sk.k0 == 0, env.scene["robot"].joint_names.index("l_knee")
        assert first.any() and (~first).any()
        assert torch.allclose(sk.entry_offset[first, knee], torch.tensor(S.JUMP_START_OFFSET[r".*_knee"]))
        assert (sk.entry_offset[~first] == 0).all()
        act = env.action_manager.get_term("joint_pos")
        a = torch.ones(32, 14)
        env.step(a)
        j = list(act._target_names).index("l_knee")
        early = act._processed_actions[first, j]
        assert (early < 0.7854 - 0.2).all()  # still near the walking pose
        g = env.observation_manager.compute()["actor"][:, 3:6]
        assert (g[first, 2] < -0.96).all()  # noise: 0.02
        # 0.4 s on, the walking pose is gone from the targets
        for _ in range(45):
            env.step(torch.zeros(32, 14))
        k = sk.step_index
        same = first & (k >= 45)
        assert same.any()
        ref = act.ref_q[act._index() - 1 - act._dec][:, j]  # (the skill clock is a step on already)
        assert torch.allclose(act._processed_actions[same, j], ref[same], atol=1e-3)
    finally:
        env.close()


def test_getup_targets_are_the_controllers():
    """One target per policy step, reached by a line over the step; readings with their own errors."""
    cfg = load_env_cfg(S.GETUP_REAL_TASK_ID)
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        act = env.action_manager.get_term("joint_pos")
        d = env.scene["robot"].data
        assert torch.allclose(act.measured_pos(), d.joint_pos_biased)  # not the last episode's torque
        env.step(torch.zeros(8, 14))
        seen, inner = [], act.apply_actions

        def apply_actions():
            inner()
            seen.append(act._processed_actions.clone())

        act.apply_actions, act._clamp_target = apply_actions, lambda: None
        a = torch.zeros(8, 14)
        j = list(act._target_names).index("l_hip_yaw")
        a[:, j] = 0.2
        env.step(a)
        x = torch.stack(seen)[:, :, j]
        assert x.shape[0] == act._dec
        step = x[1:] - x[:-1]
        assert torch.allclose(step, step[:1].expand_as(step), atol=1e-5) and (step.abs() > 1e-4).any()
        g = act.measured_gravity()
        assert torch.allclose(g.norm(dim=-1), torch.ones(8), atol=1e-3)
    finally:
        env.close()
