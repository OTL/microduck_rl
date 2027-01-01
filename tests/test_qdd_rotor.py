"""The rotor as a body of its own behind the flex of the leg (actuator/qdd_motor.py RotorOnFlex)."""

import itertools
import os
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from mjlab_microduck.actuator.qdd_motor import RotorOnFlex
from mjlab_microduck.tasks import qdd_biped_real as R

GAINS = {"hip_roll": (50.0, 0.5, 0.0022, 0.0203), "hip_pitch": (100.0, 1.0, 0.0042, 0.012), "knee": (120.0, 3.0, 0.012, 0.0203)}
LOADS = (0.05, 0.2, 1.0, 3.0)  # kg m2 that the link feels
# the hip yaw turns little more than the foot: 0.0026 (knee straight) - 0.007 is free, and a part of its rotor stays on the link
OWN, YAW_FLEX = R.ROTOR_LIGHT_LINKS["hip_yaw"]
DT = 0.005


def swing(load, rotor, kp, kd, k, c, delay, seconds, push=0.0):
    """Joint held at 0.05 rad from 0, the cases in one batch: link and rotor angles over the time."""
    n = len(load)
    r = RotorOnFlex(n, torch.tensor([0]), DT)
    r.set(torch.arange(n), *(x.reshape(n, 1) for x in (rotor, kp, kd, k, c, delay)))
    act = types.SimpleNamespace(available=lambda e, v: (torch.full_like(v, -1e9), torch.full_like(v, 1e9)))
    q, v, goal, zero = torch.zeros(n, 1), torch.zeros(n, 1), torch.full((n, 1), 0.05), torch.zeros(n, 1)
    link, motor = [], []
    for _ in range(round(seconds / DT)):
        tau = r.step(act, types.SimpleNamespace(pos=q, vel=v, position_target=goal, velocity_target=zero, effort_target=zero)) + push
        v = (v + DT * tau / load[:, None]) / (1 + DT * 0.05 / load[:, None])
        q = q + DT * v
        link.append(q[:, 0])
        motor.append(r.pos[:, 0])
    return torch.stack(link), torch.stack(motor)


def quiet(loads, rotors, kp, kd, flex):
    cases = itertools.product(loads, rotors, (0.9 * kp, 1.1 * kp), [kd * x for x in R.ROTOR_KD_RANGE], flex, R.ROTOR_FLEX_DAMPING, R.ROTOR_DELAY_S)
    link, motor = swing(*torch.tensor(list(cases)).T, seconds=3.0)
    return motor[-60:].abs().max() < 0.15 and (motor - link)[-60:].abs().max() < 0.03


@pytest.mark.parametrize("joint", GAINS)
def test_no_joint_hums_by_itself(joint):
    kp, kd, lo, hi = GAINS[joint]
    assert quiet(LOADS, (lo, 1.15 * hi), kp, kd, R.ROTOR_FLEX)


def test_the_light_hip_yaw_does_not_blow_up():
    loads = [x + OWN for x in (0.0026, 0.007, 0.03, 1.0)]
    assert quiet(loads, (OWN, 1.15 * 0.0203 - OWN), 50.0, 0.5, (R.ROTOR_FLEX[0], YAW_FLEX))


def test_the_heavy_rotor_swings_against_the_flex_at_16_hz():
    x = [torch.tensor([v]) for v in (3.0, 0.0203, 50.0, 0.5, 210.0, 0.05, 0.00225)]
    link, motor = swing(*x, seconds=1.0)
    y = (motor - link)[:, 0].numpy()
    f = np.fft.rfftfreq(len(y), DT)
    a = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y))))
    assert 14.0 < f[f > 8][a[f > 8].argmax()] < 20.0


def test_at_rest_the_flex_carries_the_load():
    x = [torch.tensor([v]) for v in (0.2, 0.005, 100.0, 1.0, 300.0, 0.06, 0.002)]
    link, motor = swing(*x, seconds=5.0, push=-3.0)
    assert abs(float(motor[-1, 0]) - (0.05 - 3.0 / 100.0)) < 1e-3  # the encoder: kp alone
    assert abs(float(motor[-1, 0] - link[-1, 0]) - 3.0 / 300.0) < 1e-3


RESETS = """
import torch
from mjlab.envs import ManagerBasedRlEnv
import mjlab_microduck.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import qdd_biped_real as R

cfg = load_env_cfg("Mjlab-Velocity-Flat-QddBipedArmsRealImuQuiet-MochiV2")
cfg.scene.num_envs = 4
env = ManagerBasedRlEnv(cfg, device="cpu")
seen = []
for _ in range(3):
    env.reset()
    for act in (a for a in env.scene["robot"].actuators if getattr(a, "rotor", None)):
        name = act.target_names[0].split("_", 1)[1]
        dof = env.scene["robot"].indexing.joint_v_adr[act.target_ids]
        left = env.sim.model.dof_armature[:, dof]
        assert torch.allclose(left, torch.tensor(R.ROTOR_LIGHT_LINKS.get(name, (1e-4,))[0])), (name, left)
        assert act.rotor.inertia.min() > 0.002
        if name == "hip_roll":
            seen.append(act.rotor.inertia.clone())
assert len(seen) == 3 and not torch.allclose(seen[1], seen[2])
print("PASSED")
"""


def test_every_reset_draws_one_rotor_and_takes_it_off_the_link():
    """The armature event writes the joint's inertia at every reset: left there, the rotor counted twice from the second on."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "QDD_ROBOT": "v2"}
    out = subprocess.run([sys.executable, "-c", RESETS], env=env, capture_output=True, text=True)
    assert "PASSED" in out.stdout, out.stderr[-2000:]
