"""QDD biped motor model with a torque-speed envelope (driver-side PD, MIT mode).

The plain QDD actuators (robot/qdd_biped_constants.py) only clamp the torque to
the motor peak. That lets a policy learn dynamic motions (jumps) the motors
cannot do: the GIM6010-8 runs out of voltage as it speeds up. This actuator is an
explicit PD (the drivers' MIT loop) whose output is clipped to the envelope of the
robot repo's analysis/hop.py ``tmax()`` (docs/jump-feasibility.md):

  GIM6010-8 (hip_yaw / hip_roll / hip_pitch / knee), output side:
    |tau| <= t_lim (GDK468 MIT range, 11 Nm widened); while MOTORING (tau * w > 0)
    the FOC voltage limit without field weakening
        (R Iq + Ke w)^2 + (w_e L Iq)^2 <= (V_bus / sqrt3)^2,  tau = Kt Iq
    Kt 0.47 Nm/A, R 0.48 ohm (data sheet value taken as per phase: conservative),
    Ke = Kt / 1.5, L 368 uH, 14 pole pairs, gear 8 (w_e = 8 * 14 * w).
    22 V: 11 Nm at 0, 7.6 at 10 rad/s, 5.6 at 15, 4.1 at 20, 2.0 at 30.
  GIM3510-8 (ankle_pitch): 6.28 Nm stall, linear to 0 at 42.4 rad/s x V / 24.
  Braking (tau * w <= 0): the full t_lim (the motor is back-driven).

Per-env randomisation (``randomize_qdd_motor_envelope``): bus voltage (battery
state of charge and sag) and a strength factor (Kt / magnet / driver current
calibration, +-10 %) that scales the envelope (not the driver's clamp t_lim).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg

from mjlab_microduck.robot import qdd_v2

if TYPE_CHECKING:
    from mjlab.entity import Entity

# GIM6010-8 (robot repo analysis/hop.py)
KT_6010 = 0.47  # Nm/A, output side
R_PH_6010 = 0.48  # ohm
KE_6010 = KT_6010 / 1.5  # V s/rad (24 V / sqrt3 / 44 rad/s = 0.315)
L_PH_6010 = 368e-6  # H
POLES_6010 = 14
GEAR_6010 = 8
# GIM3510-8
STALL_3510 = 6.28  # Nm
W0_3510_AT_24V = 42.4  # rad/s no-load at 24 V

V_BUS_NOMINAL = qdd_v2.V_NOMINAL if qdd_v2.V2 else 22.0


def gim6010_motoring_limit(w: torch.Tensor, v_bus: torch.Tensor) -> torch.Tensor:
    """Largest motoring torque [Nm] of a GIM6010-8 at output speed w [rad/s] and bus
    voltage v_bus [V] (FOC voltage limit, no field weakening; before the t_lim clamp)."""
    aw = torch.abs(w)
    vm = v_bus / math.sqrt(3.0)
    e = KE_6010 * aw
    x = aw * (GEAR_6010 * POLES_6010 * L_PH_6010)
    a = R_PH_6010**2 + x * x
    b = 2.0 * R_PH_6010 * e
    c = e * e - vm * vm
    disc = torch.clamp(b * b - 4.0 * a * c, min=0.0)
    iq = (-b + torch.sqrt(disc)) / (2.0 * a)
    return torch.where(e < vm, KT_6010 * torch.clamp(iq, min=0.0), torch.zeros_like(iq))


def gim3510_motoring_limit(w: torch.Tensor, v_bus: torch.Tensor) -> torch.Tensor:
    w0 = W0_3510_AT_24V * v_bus / 24.0
    return torch.clamp(STALL_3510 * (1.0 - torch.abs(w) / w0), min=0.0)


_CURVES: dict = {}


def curve_motoring_limit(motor: str, w: torch.Tensor, v_bus: torch.Tensor) -> torch.Tensor:
    """RobStride motors (robot/qdd_v2.py MOTORS): the maker's torque-speed curve at 48 V, moved along the
    speed axis by the no-load speed lost at v_bus. "rs00@1.47": w and the result are at the joint, behind a
    1.47 : 1 linkage."""
    name, _, g = motor.partition("@")
    gear = float(g) if g else 1.0
    key = (name, w.device)
    if key not in _CURVES:
        c = qdd_v2.MOTORS[name]
        _CURVES[key] = tuple(torch.tensor(c[k], dtype=torch.float32, device=w.device) for k in ("rpm", "nm"))
    x, y = _CURVES[key]
    rpm = torch.abs(w) * gear * (30.0 / math.pi) + x[-1] * (1.0 - v_bus / 48.0)
    rpm = torch.clamp(rpm, min=x[0], max=x[-1])
    k = torch.clamp(torch.searchsorted(x, rpm.contiguous()), 1, len(x) - 1)
    f = (rpm - x[k - 1]) / (x[k] - x[k - 1])
    return gear * (y[k - 1] + f * (y[k] - y[k - 1]))


def motoring_limit(motor: str, w: torch.Tensor, v_bus: torch.Tensor) -> torch.Tensor:
    if motor == "6010":
        return gim6010_motoring_limit(w, v_bus)
    if motor == "3510":
        return gim3510_motoring_limit(w, v_bus)
    if motor.partition("@")[0] in qdd_v2.MOTORS:
        return curve_motoring_limit(motor, w, v_bus)
    raise ValueError(f"unknown motor {motor!r}")


class RotorOnFlex:
    """Some joints of an actuator with the rotor as a body of its own, which drives the link through the flex of the gear
    and the leg (robo sim_bridge/bridge.py --flex does the same with a second hinge).

    The softer gain of ``randomize_qdd_flex_gains`` leaves out that the rotor swings against the flex. With a heavy rotor
    the hip roll of v2.0 does so at 16 Hz, and the walking policies of stairs run 9 fed that swing on the controller, up
    to 9 rad/s, while nothing was seen here (robo docs/lessons.md L288, 2027-01-01).

    Integrated in ``H`` s steps inside the physics step: flex and its damping exactly, the driver's torque held over the
    step and ``delay`` s old. The link moves on at its speed and gets the mean torque of the flex, so the joint must not
    carry the rotor's inertia or the driver's kd any more (tasks/mdp.randomize_qdd_rotor). Not for links that are light
    next to the flex (feet, hip yaw): the torque on the link is explicit."""

    H = 1e-3
    OLD = 4  # steps of the driver's torque kept

    def __init__(self, n: int, cols: torch.Tensor, dt: float):
        dev = cols.device
        self.cols, self.dt, self.n_sub = cols, dt, max(1, round(dt / self.H))
        shape = (n, len(cols))
        self.inertia, self.kp, self.kd, self.k = (torch.ones(shape, device=dev) for _ in range(4))
        self.pos, self.vel = torch.zeros(shape, device=dev), torch.zeros(shape, device=dev)
        self.a = torch.zeros(*shape, 2, 2, device=dev)
        self.old = torch.zeros(self.OLD, *shape, device=dev)  # the driver's torques, the last one first
        self.delay = torch.zeros(n, 1, device=dev)  # in steps
        self.fresh = torch.ones(n, 1, dtype=torch.bool, device=dev)

    def set(self, ids, inertia, kp, kd, k, c, delay_s) -> None:
        self.inertia[ids], self.kp[ids], self.kd[ids], self.k[ids] = inertia, kp, kd, k
        m = torch.zeros(*inertia.shape, 2, 2, device=inertia.device)
        m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = 1.0, -k / inertia, -c / inertia
        self.a[ids] = torch.linalg.matrix_exp(m * (self.dt / self.n_sub))
        # holding a torque over a step is half a step of delay
        self.delay[ids] = (delay_s / (self.dt / self.n_sub) - 0.5).clamp(0.0, self.OLD - 1.0)
        self.fresh[ids] = True

    def step(self, act: "QddMotorActuator", cmd: ActuatorCmd) -> torch.Tensor:
        """Torque on the link, mean over the coming physics step."""
        c, h = self.cols, self.dt / self.n_sub
        q, v, goal, ff = cmd.pos[:, c], cmd.vel[:, c], cmd.position_target[:, c], cmd.effort_target[:, c]
        ff = ff + self.kd * cmd.velocity_target[:, c]  # 0 for the walking policies
        self.pos = torch.where(self.fresh, q, self.pos)
        self.vel = torch.where(self.fresh, v, self.vel)
        full = cmd.vel.clone()
        full[:, c] = self.vel
        lo, hi = (x[:, c] for x in act.available(full, full))
        k0 = self.delay.long().clamp(max=self.OLD - 2)
        frac, k0 = self.delay - k0, k0.expand(-1, len(c))[None]
        total = torch.zeros_like(q)
        for _ in range(self.n_sub):
            new = torch.clamp(self.kp * (goal - self.pos) - self.kd * self.vel + ff, min=lo, max=hi)
            self.old = torch.where(self.fresh, new, torch.cat((new[None], self.old[:-1])))
            tau = (1.0 - frac) * self.old.gather(0, k0)[0] + frac * self.old.gather(0, k0 + 1)[0]
            y, dy, rest = self.pos - q, self.vel - v, tau / self.k
            y1 = rest + self.a[..., 0, 0] * (y - rest) + self.a[..., 0, 1] * dy
            dy1 = self.a[..., 1, 0] * (y - rest) + self.a[..., 1, 1] * dy
            total = total + tau * h - self.inertia * (dy1 - dy)
            q = q + v * h
            self.pos, self.vel = y1 + q, dy1 + v
            self.fresh[:] = False
        return total / self.dt


@dataclass(kw_only=True)
class QddMotorActuatorCfg(IdealPdActuatorCfg):
    """Explicit PD + torque-speed envelope. ``effort_limit`` = driver clamp t_lim."""

    motor: str = "6010"  # "6010" (GIM6010-8), "3510" (GIM3510-8) or a curve of robot/qdd_v2.py
    v_bus: float = V_BUS_NOMINAL

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> "QddMotorActuator":
        return QddMotorActuator(self, entity, target_ids, target_names)


class QddMotorActuator(IdealPdActuator[QddMotorActuatorCfg]):
    def __init__(self, cfg: QddMotorActuatorCfg, entity: Entity, target_ids: list[int], target_names: list[str]):
        super().__init__(cfg, entity, target_ids, target_names)
        self.v_bus: torch.Tensor | None = None  # [B, 1]
        self.strength: torch.Tensor | None = None  # [B, 1]
        self._vel: torch.Tensor | None = None
        self.rotor: RotorOnFlex | None = None

    def initialize(self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        n = data.nworld
        self.v_bus = torch.full((n, 1), float(self.cfg.v_bus), device=device)
        self.strength = torch.ones((n, 1), device=device)
        self._vel = torch.zeros((n, len(self._target_names)), device=device)

    def apply_delay(self, cmd: ActuatorCmd) -> ActuatorCmd:
        """Delay the whole MIT command (position target, velocity target, torque
        feed-forward) by the same lag: they travel in one CAN frame on the robot.
        (mjlab's default delays only the position target.)"""
        if self._delay_buffer is None:
            return cmd
        n = cmd.position_target.shape[-1]
        self._delay_buffer.append(torch.cat((cmd.position_target, cmd.velocity_target, cmd.effort_target), dim=-1))
        out = self._delay_buffer.compute()
        return dataclasses.replace(
            cmd, position_target=out[..., :n], velocity_target=out[..., n : 2 * n], effort_target=out[..., 2 * n :]
        )

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        assert self._vel is not None
        self._vel[:] = cmd.vel
        tau = super().compute(cmd)
        if self.rotor is not None:
            tau[:, self.rotor.cols] = self.rotor.step(self, cmd)
        return tau

    def available(self, effort: torch.Tensor, vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(lo, hi) torque bounds at joint speed vel (per env / joint)."""
        assert self.force_limit is not None and self.v_bus is not None and self.strength is not None
        t_lim = self.force_limit
        mot = torch.minimum(t_lim, self.strength * motoring_limit(self.cfg.motor, vel, self.v_bus))
        hi = torch.where(vel > 0.0, mot, t_lim)  # positive torque motors when w > 0
        lo = -torch.where(vel < 0.0, mot, t_lim)
        return lo, hi

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        assert self._vel is not None
        lo, hi = self.available(effort, self._vel)
        return torch.clamp(effort, min=lo, max=hi)

    def set_envelope(self, env_ids, v_bus: torch.Tensor | None = None, strength: torch.Tensor | None = None) -> None:
        assert self.v_bus is not None and self.strength is not None
        if v_bus is not None:
            self.v_bus[env_ids] = v_bus.reshape(-1, 1)
        if strength is not None:
            self.strength[env_ids] = strength.reshape(-1, 1)


def qdd_v2_copper(entity: Entity, device) -> torch.Tensor:
    """[J] winding heat per joint torque squared, in the entity's joint order"""
    c = entity.__dict__.get("_qdd_v2_copper")
    if c is None:
        c = torch.tensor([qdd_v2.copper_per_nm2(n) for n in entity.joint_names], device=device)
        entity.__dict__["_qdd_v2_copper"] = c
    return c


def _bus_power_terms(entity: Entity, tau: torch.Tensor, w: torch.Tensor, small: torch.Tensor):
    """(A, Bq, P_small, V) per env for the bus current model of tasks/mdp.qdd_bus_current:
    GIM6010-8 power = tau w + 1.5 R (tau / Kt)^2 (A = sum tau w, Bq = sum of the copper
    term, both over the 6010 joints), GIM3510-8 = tau w / 0.7 motoring, x 0.7 braking."""
    act = next((a for a in entity.actuators if isinstance(a, QddMotorActuator) and a.v_bus is not None), None)
    v = act.v_bus[:, 0] if act is not None else torch.full((tau.shape[0],), V_BUS_NOMINAL, device=tau.device)
    kt = KT_6010 * act.strength if act is not None else KT_6010
    big = ~small
    pw = tau * w
    if qdd_v2.V2:  # every motor: tau w + copper tau^2, a weaker motor needs more current for the same torque
        heat = qdd_v2_copper(entity, tau.device) * torch.square(tau / (act.strength if act is not None else 1.0))
        zero = torch.zeros_like(pw)
        return (
            torch.where(big, pw, zero).sum(1), torch.where(big, heat, zero).sum(1),
            torch.where(small, pw + heat, zero).sum(1), v,
        )
    a = torch.where(big, pw, 0.0).sum(1)
    bq = torch.where(big, 1.5 * R_PH_6010 * torch.square(tau / kt), 0.0).sum(1)
    psm = torch.where(small, torch.where(pw > 0, pw / 0.7, pw * 0.7), 0.0).sum(1)
    return a, bq, psm, v


def install_bus_current_limiter(entity: Entity, limit_a: float) -> None:
    """Software bus current limiter (robot side: the controller scales the GIM6010-8 torque
    commands so the predicted bus current stays below the LM5069 trip, 48.5 A min).
    Every physics substep, after all actuators computed their torques, the hip / knee
    (GIM6010-8) torques are scaled by one factor s in [0, 1] per env so that the predicted
    bus current (same model as tasks/mdp.qdd_bus_current) is <= limit_a. The ankles and
    arms (GIM3510-8, ~1 A) are not scaled. Patches the entity's _apply_actuator_controls;
    the last factor is kept in entity.bus_limiter_scale."""
    if getattr(entity, "_bus_limiter_installed", False):
        return
    names = list(entity.joint_names)
    orig = entity._apply_actuator_controls
    st: dict = {}

    def apply() -> None:
        orig()
        data = entity._data
        acts = [a for a in entity._custom_actuators if isinstance(a, QddMotorActuator)]
        if not acts:
            return
        w = data.joint_vel
        dev = w.device
        if not st:
            small = ("shoulder_pitch", "elbow") if qdd_v2.V2 else ("ankle_pitch", "shoulder_pitch", "elbow")
            st["small"] = torch.tensor([n.endswith(small) for n in names], device=dev)
            st["idx"] = [(a.ctrl_ids, a.target_ids, data.indexing.ctrl_ids[a.ctrl_ids]) for a in acts]
        tau = torch.zeros_like(w)
        for _, jids, gids in st["idx"]:
            tau[:, jids] = data.data.ctrl[:, gids]
        a, bq, psm, v = _bus_power_terms(entity, tau, w, st["small"])
        plim = limit_a * v
        c = psm - plim
        disc = torch.clamp(a * a - 4 * bq * c, min=0.0)
        s_quad = (-a + torch.sqrt(disc)) / torch.clamp(2 * bq, min=1e-9)
        s_lin = torch.where(a > 1e-9, -c / torch.clamp(a, min=1e-9), torch.ones_like(a))
        s = torch.where(bq > 1e-6, s_quad, s_lin).clamp(0.0, 1.0)
        s = torch.where(a + bq + psm > plim, s, torch.ones_like(s))
        entity.__dict__["bus_limiter_scale"] = s
        scale = torch.where(st["small"], torch.ones_like(tau), s[:, None])
        for cids, jids, _ in st["idx"]:
            data.write_ctrl(tau[:, jids] * scale[:, jids], cids)

    entity._apply_actuator_controls = apply
    entity.__dict__["_bus_limiter_installed"] = True
