"""The "Real" walking tasks (tasks/qdd_biped_real.py): robot, signals, commands, reward."""

import json

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply

from mjlab_microduck.robot import qdd_biped_constants as rc
from mjlab_microduck.tasks import qdd_biped_arms as A
from mjlab_microduck.tasks import qdd_biped_real as R

ARMS = list(rc.QDD_ARMS_JOINT_NAMES)


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(R.FLAT_REAL_TASK_ID)
    cfg.scene.num_envs = 32
    cfg.events.pop("push_robot")
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    yield e
    e.close()


def test_rough_can_resume_flat(env):
    """Same logs directory, actor and critic inputs; the actor's are arms14_flat's 53."""
    assert load_rl_cfg(R.FLAT_REAL_TASK_ID).experiment_name == load_rl_cfg(R.ROUGH_REAL_TASK_ID).experiment_name
    flat, rough = load_env_cfg(R.FLAT_REAL_TASK_ID), load_env_cfg(R.ROUGH_REAL_TASK_ID)
    for group in ("actor", "critic"):
        assert list(flat.observations[group].terms) == list(rough.observations[group].terms)
    old = load_env_cfg(A.VELOCITY_ARMS_TASK_ID)
    assert list(flat.observations["actor"].terms) == list(old.observations["actor"].terms)
    assert env.observation_manager.group_obs_dim["actor"] == (53,)
    for c in (flat, rough):
        stages = c.curriculum["ankle_torque_weight"].params["weight_stages"]
        assert [s["step"] for s in stages] == [it * 24 for it, _ in R.ANKLE_STAGES_IT]


def test_robot_values(env):
    m, robot = env.sim.mj_model, env.scene["robot"]
    for n in ARMS:
        j = m.joint(f"robot/{n}")
        small = n.endswith(("ankle_pitch", "shoulder_pitch", "elbow"))
        assert m.dof_armature[j.dofadr[0]] == pytest.approx(R.ARMATURE_3510 if small else R.ARMATURE_6010)
        kd = R.ARM_KD if n in rc.QDD_ARM_JOINT_NAMES else R.ANKLE_KD if small else R.LEG_KD
        assert m.dof_damping[j.dofadr[0]] == pytest.approx(kd + 0.05)
    assert m.joint("robot/l_hip_roll").range[1] == pytest.approx(R.HIP_ROLL_OUT)
    assert m.joint("robot/r_hip_roll").range[0] == pytest.approx(-R.HIP_ROLL_OUT)
    # the flex only ever softens the driver's kp (0.9-1.1 of it)
    for act in robot.actuators:
        assert (act.stiffness < 1.1 * act.default_stiffness).all()
        assert (act.stiffness > 0.35 * act.default_stiffness).all()
    assert robot.__dict__["_bus_limiter_installed"]


def test_target_ramp_and_measured_state(env):
    env.reset()
    term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    env.step(torch.zeros(32, 14))
    seen, vel, flex = [], [], [term._enc_flex.clone()]
    orig = robot.set_joint_position_target

    def spy(target, joint_ids=None):
        seen.append(target.clone())
        vel.append(robot.data.joint_vel.clone())
        flex.append(term._enc_flex.clone())
        return orig(target, joint_ids=joint_ids)

    robot.set_joint_position_target = spy
    try:
        prev = term._processed_actions.clone()
        env.step(torch.full((32, 14), 0.2))
        goal = term._processed_actions
    finally:
        robot.set_joint_position_target = orig
    bias = robot.data.encoder_bias
    keep = ~env.reset_buf
    for i, t in enumerate(seen):
        want = prev + (goal - prev) * (i + 1) / 4 - bias
        assert torch.allclose(t[keep], want[keep], atol=1e-5)
    want = torch.stack(vel).mean(0) + (flex[-1] - flex[0]) / 0.02  # the motor side of the flex
    assert torch.allclose(term.measured_vel()[keep], want[keep], atol=1e-4)
    # encoder error: joint zero + flex + play, a few degrees at most
    err = (term.measured_pos() - robot.data.joint_pos)[keep]
    assert err.abs().max() < 0.3


def test_commands_have_every_direction(env):
    term = env.command_manager.get_term("twist")
    ids = torch.arange(32)
    c = []
    for _ in range(200):
        term._resample_command(ids)
        term._update_command()
        c.append(term.command.clone())
    c = torch.cat(c)
    vx, vy, wz = c.T
    n = len(c)
    axis = {
        "forward": (vx > 0) & (vy == 0) & (wz == 0),
        "backward": (vx < 0) & (vy == 0) & (wz == 0),
        "lateral": (vx == 0) & (vy != 0) & (wz == 0),
        "turn": (vx == 0) & (vy == 0) & (wz != 0),
    }
    for name, mask in axis.items():
        want = 0.95 * R.AXIS_SHARES[f"rel_axis_{name}"]
        assert mask.sum().item() / n == pytest.approx(want, abs=0.03), name


def test_follow_pays_only_for_going_the_right_way(env):
    env.reset()
    cfg = env.reward_manager.get_term_cfg("follow_lin")
    term, robot = cfg.func, env.scene["robot"]
    cmd = env.command_manager.get_term("twist").vel_command_b
    cmd[:] = torch.tensor([0.0, 0.2, 0.0])
    v = torch.zeros(32, 6)
    share = {}
    for name, vy in (("still", 0.0), ("half", 0.1), ("full", 0.2), ("wrong", -0.2)):
        term.reset()
        pose = robot.data.root_link_pose_w.clone()
        pose[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        v[:, 1] = vy
        robot.write_root_state_to_sim(torch.cat((pose, v), 1))
        env.sim.forward()
        for _ in range(200):
            share[name] = term(env, **cfg.params).mean().item()
    assert share["still"] == pytest.approx(0.0, abs=1e-3)
    assert share["half"] == pytest.approx(0.5, abs=0.05)
    assert share["full"] == pytest.approx(1.0, abs=0.05)
    assert share["wrong"] == 0.0


def test_policy_io_gains():
    io = R.build_real_policy_io(R.FLAT_REAL_TASK_ID)
    acts = io["actuators"]
    kd = dict(zip(acts["joint_order"], acts["kd_nm_s_per_rad"]))
    kp = dict(zip(acts["joint_order"], acts["kp_nm_per_rad"]))
    assert (kp["l_knee"], kd["l_knee"]) == (40.0, 0.6)
    assert (kp["r_ankle_pitch"], kd["r_ankle_pitch"]) == (20.0, 0.2)
    assert (kp["l_elbow"], kd["l_elbow"]) == (10.0, 0.1)
    assert io["observation"]["dim"] == 53
    json.dumps(io)


def test_imu_variant_estimates_gravity_like_the_controller():
    """RealImu: own checkpoints, same actor inputs; the filter starts at the truth and a
    steady forward acceleration pulls its gravity backward (Mahony, robot.toml mahony_kp)."""
    assert load_rl_cfg(R.FLAT_REAL_IMU_TASK_ID).experiment_name == R.IMU_EXPERIMENT_NAME != R.EXPERIMENT_NAME
    assert load_rl_cfg(R.ROUGH_REAL_IMU_TASK_ID).experiment_name == R.IMU_EXPERIMENT_NAME
    base, cfg = load_env_cfg(R.FLAT_REAL_TASK_ID), load_env_cfg(R.FLAT_REAL_IMU_TASK_ID)
    for group in ("actor", "critic"):
        assert list(cfg.observations[group].terms) == list(base.observations[group].terms)
    assert base.actions["joint_pos"].gravity_filter_kp is None
    cfg.scene.num_envs = 4
    cfg.events.pop("push_robot")
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        term, data = env.action_manager.get_term("joint_pos"), env.scene["robot"].data
        assert torch.allclose(term.measured_gravity(), data.projected_gravity_b)
        obs, *_ = env.step(torch.zeros(4, 14))
        assert obs["actor"].shape == (4, 53)
        assert torch.linalg.norm(term.measured_gravity() - data.projected_gravity_b, dim=1).max() < 0.05
        # the filter alone: upright, still, but gaining 2 m/s^2 forward for 1 s
        term._up[:] = -data.projected_gravity_b
        before = term.measured_gravity()[:, 0].clone()
        ahead = torch.nn.functional.normalize(quat_apply(data.root_link_quat_w, torch.tensor([[1.0, 0, 0]] * 4)), dim=1)
        spin = data.root_link_ang_vel_b.abs().max().item()
        for _ in range(int(1.0 / env.physics_dt)):
            term._v_prev = data.root_link_lin_vel_w - 2.0 * env.physics_dt * ahead
            term._filter_gravity()
        assert (term.measured_gravity()[:, 0] - before).max() < -0.03 + spin
    finally:
        env.close()


def test_box_ground_gives_the_contacts_of_the_plane():
    """mujoco_warp loses corners of a tilted foot on a box unless nativeccd is disabled; with
    that every rough policy learned to stand still (2026-12-28)."""
    import mujoco
    import mujoco_warp as mjw
    import numpy as np

    cfg = load_env_cfg(R.ROUGH_REAL_TASK_ID)
    assert "nativeccd" in cfg.sim.mujoco.disableflags
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains) == {"flat", "boards", "ramps", "stairs", "grid"}
    grounds = {
        "plane": '<geom type="plane" size="0 0 1"/>',
        "box": '<geom type="box" size="2.5 2.5 .5" pos="0 0 -.5"/>',
    }
    rng = np.random.default_rng(1)
    poses = []
    for _ in range(100):
        quat, rot = np.zeros(4), np.zeros(9)
        mujoco.mju_euler2Quat(quat, np.radians([rng.normal(0, 2), rng.normal(0, 3), rng.uniform(-180, 180)]), "XYZ")
        mujoco.mju_quat2Mat(rot, quat)
        corners = np.array([[x, y, z] for x in (-0.075, 0.075) for y in (-0.035, 0.035) for z in (-0.01, 0.01)])
        low = (corners @ rot.reshape(3, 3).T)[:, 2].min()
        poses.append([*rng.uniform(-1, 1, 2), -low - rng.uniform(1e-4, 2e-3), *quat])
    acc, counts = {}, {}
    for name, ground in grounds.items():
        m = mujoco.MjModel.from_xml_string(
            f"<mujoco><worldbody>{ground}<body><freejoint/>"
            '<geom type="box" size=".075 .035 .01" mass="8"/></body></worldbody></mujoco>'
        )
        cfg.sim.mujoco.apply(m)
        d = mjw.make_data(m, nworld=len(poses), nconmax=30, njmax=120)
        d.qpos.assign(np.array(poses, dtype=np.float32))
        mjw.forward(mjw.put_model(m), d)
        n = int(d.nacon.numpy()[0])
        counts[name] = np.bincount(d.contact.worldid.numpy()[:n], minlength=len(poses))
        acc[name] = d.qacc.numpy()
    assert (counts["box"] == counts["plane"]).all()
    assert np.abs(acc["box"] - acc["plane"]).max() < 0.01 * np.abs(acc["plane"]).max()


def test_ramps_have_no_steps():
    """The ramps meet at their ends: scanned along x, the ground never jumps."""
    import mujoco
    import numpy as np

    from mjlab_microduck.tasks.qdd_box_terrains import BoxRampsTerrainCfg

    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = BoxRampsTerrainCfg(size=(5.0, 5.0), slope_deg_range=(0.0, 10.0)).function(1.0, spec, None)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geom = np.zeros(1, dtype=np.int32)
    z = [
        2.0 - mujoco.mj_ray(m, d, np.array([x, 2.5, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, geom)
        for x in np.arange(0.01, 4.99, 0.01)
    ]
    assert np.abs(np.diff(z)).max() < 0.003  # 1 cm at 10 deg rises 1.8 mm
    assert max(z) == pytest.approx(out.origin[2], abs=2e-3) == pytest.approx(0.6 * np.tan(np.radians(10)), abs=2e-3)
    assert min(z) == pytest.approx(0.0, abs=2e-3)
