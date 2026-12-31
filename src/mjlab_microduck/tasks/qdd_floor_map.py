"""The floor map of the QDD biped: the policy input that lets it see steps before it reaches them
(Mjlab-Velocity-Stairs-QddBipedArmsRealImu, tasks/qdd_biped_stairs.py).

On the robot (v2.0) a depth camera in the head looks 50 deg down. The controller (robo repo,
controller/crates/mochi_core/src/floor_map.rs) keeps the heights it measured in a map that moves with
the leg odometry, and samples it on this grid: NX x NY points around the torso origin (the hip axis),
turned with the heading, not with the tilt. The floor in front of the toes is seen; the floor under and
behind the robot is remembered.

    value = clip(z_floor - z_torso + H0, -CLIP, CLIP)   [m]; index = iy * NX + ix

Here the grid is cast onto the terrain, with the errors the robot's map will have (FloorMapObs): the
whole map shifted, raised, tilted, single cells wrong. In a share of the episodes there is no map: flat at
the height of the lower sole, which is what the controller feeds when the camera is dead."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp
from mjlab.sensor.raycast_sensor import RayCastSensor, RayCastSensorCfg

X0, DX, NX = -0.20, 0.05, 19  # m: -0.20 .. 0.70, + = forward
Y0, DY, NY = -0.24, 0.08, 7  # m: -0.24 .. 0.24, + = left
SIZE = NX * NY
H0 = 0.507  # m, torso origin above the soles when standing (v2.0)
CLIP = 0.7  # m
LIFT = 1.0  # m: the rays start this far above the torso origin (a flight of stairs ahead is higher than the hips)


@dataclass
class PointsPatternCfg:
    """Vertical rays down from given x, y (frame-local), all starting ``lift`` above the frame."""

    points: tuple[tuple[float, float], ...] = ((0.0, 0.0),)
    lift: float = 0.0

    def generate_rays(self, mj_model, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        o = torch.tensor([[x, y, self.lift] for x, y in self.points], device=device, dtype=torch.float32)
        d = torch.zeros_like(o)
        d[:, 2] = -1.0
        return o, d


def grid_points() -> tuple[tuple[float, float], ...]:
    return tuple((X0 + ix * DX, Y0 + iy * DY) for iy in range(NY) for ix in range(NX))


def mirror_index() -> list[int]:
    """The grid seen in the sagittal mirror (symmetry.py)."""
    return [(NY - 1 - iy) * NX + ix for iy in range(NY) for ix in range(NX)]


@dataclass
class FloorMapSensorCfg(RayCastSensorCfg):
    def build(self) -> "FloorMapSensor":
        return FloorMapSensor(self)


class FloorMapSensor(RayCastSensor):
    """RayCastSensor whose grid sits ``shift`` [B, 2] (m, world frame) and ``yaw`` [B] (rad) beside the frame:
    the error of the odometry that carries the map."""

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        self.shift = torch.zeros(data.nworld, 2, device=device)
        self.yaw = torch.zeros(data.nworld, device=device)

    def prepare_rays(self) -> None:
        super().prepare_rays()
        o, c = self._cached_world_origins, self._cached_frame_pos[:, :1, :2]
        r = o[..., :2] - c
        s, k = torch.sin(self.yaw)[:, None], torch.cos(self.yaw)[:, None]
        o[..., 0] = c[..., 0] + k * r[..., 0] - s * r[..., 1] + self.shift[:, None, 0]
        o[..., 1] = c[..., 1] + s * r[..., 0] + k * r[..., 1] + self.shift[:, None, 1]
        wp.to_torch(self._ray_pnt).view(o.shape).copy_(o)


class FloorMapObs:
    """OBS [B, SIZE]: the floor map with the errors of the robot's (see the module text)."""

    def __init__(self, cfg, env):
        n, dev = env.num_envs, env.device
        self.env, self.p = env, cfg.params
        self.sensor = env.scene[cfg.params["sensor_name"]]
        self.xy = torch.tensor(grid_points(), device=dev, dtype=torch.float32)
        self.raise_ = torch.zeros(n, 1, device=dev)
        self.tilt = torch.zeros(n, 2, device=dev)
        self.blind = torch.zeros(n, 1, dtype=torch.bool, device=dev)
        self.late = torch.zeros(n, dtype=torch.long, device=dev)
        self.reset(None)

    def _draw(self, ids: torch.Tensor) -> None:
        p, m, dev = self.p, len(ids), self.env.device
        if m == 0:  # multinomial refuses to draw nothing
            return

        def u(k, w):
            return (2.0 * torch.rand(m, k, device=dev) - 1.0) * w

        self.sensor.shift[ids] = u(2, p["shift_m"])
        self.sensor.yaw[ids] = u(1, p["yaw_rad"])[:, 0]
        self.raise_[ids] = u(1, p["raise_m"])
        self.tilt[ids] = u(2, p["tilt_rad"])
        share = torch.tensor(p.get("late_edge") or (1.0,), device=dev)
        self.late[ids] = torch.multinomial(share, m, replacement=True)

    def reset(self, env_ids=None) -> None:
        ids = torch.arange(self.env.num_envs, device=self.env.device)
        if env_ids is not None:
            ids = ids[env_ids]
        if len(ids):
            self._draw(ids)
            self.blind[ids, 0] = torch.rand(len(ids), device=self.env.device) < self.p["blind_share"]

    def __call__(
        self,
        env,
        sensor_name: str,
        sole_sites: tuple[str, ...],
        shift_m: float = 0.0,
        yaw_rad: float = 0.0,
        raise_m: float = 0.0,
        tilt_rad: float = 0.0,
        cell_m: float = 0.0,
        spike_share: float = 0.0,
        spike_m: float = 0.0,
        redraw_s: float = 0.0,
        blind_share: float = 0.0,
        late_edge: tuple[float, ...] = (),
        late_flicker: float = 0.0,
        mixed_edge: float = 0.0,
    ) -> torch.Tensor:
        d = self.sensor.data
        torso_z = d.frame_pos_w[:, 0, 2:3]
        if not hasattr(self, "sites"):
            self.sites = env.scene["robot"].find_sites(list(sole_sites), preserve_order=True)[0]
        flat = env.scene["robot"].data.site_pos_w[:, self.sites, 2].amin(dim=1, keepdim=True) - torso_z + H0
        h = torch.where(d.distances >= 0, d.hit_pos_w[..., 2] - torso_z + H0, flat)
        if late_edge:
            h = late_edges(h, self.late, late_flicker, mixed_edge)
        h = h + self.raise_ + self.tilt[:, :1] * self.xy[:, 0] + self.tilt[:, 1:] * self.xy[:, 1]
        h = torch.where(self.blind, flat.expand_as(h), h)
        if cell_m > 0.0:
            h = h + (2.0 * torch.rand_like(h) - 1.0) * cell_m
        if spike_share > 0.0:
            spike = (2.0 * torch.rand_like(h) - 1.0) * spike_m
            h = torch.where(torch.rand_like(h) < spike_share, h + spike, h)
        if redraw_s > 0.0:  # new errors now and then: the map is measured again while it walks
            self._draw(torch.nonzero(torch.rand(env.num_envs, device=env.device) < env.step_dt / redraw_s).flatten())
        return torch.nan_to_num(h, nan=0.0).clamp(-CLIP, CLIP)


def late_edges(h: torch.Tensor, late: torch.Tensor, flicker: float, mixed: float) -> torch.Tensor:
    """What the camera's map gets wrong next to an edge down [B, SIZE]: it hides the floor behind it, so the map has
    the upper floor go on for ``late`` [B] cells more (with ``flicker``: a share of the rows one more). Steps up are
    where they are. ``mixed``: share of the cells at any edge with a height between the two sides."""
    g = h.view(-1, NY, NX)
    n = late[:, None] + (torch.rand(g.shape[:2], device=h.device) < flicker) * (late > 0)[:, None]
    out = g
    for k in range(1, int(n.max()) + 1):
        back = torch.cat([g[..., :1].expand(-1, -1, k), g[..., :-k]], dim=-1)  # the height k cells nearer
        out = torch.where((n >= k)[..., None], torch.maximum(out, back), out)
    near = torch.cat([out[..., :1], out[..., :-1]], dim=-1)
    mix = ((out - near).abs() > 0.04) & (torch.rand_like(out) < mixed)
    return torch.where(mix, near + torch.rand_like(out) * (out - near), out).view_as(h)


def policy_io_term(start: int) -> dict:
    return {
        "name": "floor_map",
        "start": start,
        "size": SIZE,
        "source": "floor_map",
        "units": "m",
        "description": "floor height on a grid around the torso origin, heading frame: "
        "clip(z_floor - z_torso + h0, -clip, clip), index = iy * nx + ix; without a map: flat at the lower sole",
        "grid": {"x0": X0, "dx": DX, "nx": NX, "y0": Y0, "dy": DY, "ny": NY, "h0": H0, "clip": CLIP},
    }


def true_floor_map(env, sensor_name: str) -> torch.Tensor:
    """OBS [B, SIZE] for the critic: the floor map without the errors that FloorMapObs adds to the heights."""
    d = env.scene[sensor_name].data
    h = torch.where(d.distances >= 0, d.hit_pos_w[..., 2] - d.frame_pos_w[:, 0, 2:3] + H0, torch.zeros_like(d.distances))
    return torch.nan_to_num(h, nan=0.0).clamp(-CLIP, CLIP)


def widen_checkpoint(ckpt: dict, min_std: float) -> dict:
    """A walking policy (and its critic) without the map -> the same with it: the new inputs get weight 0, so it
    starts by walking as before. ``min_std``: exploration noise at least this large again (a finished policy has
    little)."""

    def pad(t: torch.Tensor, value: float) -> torch.Tensor:
        return torch.cat([t, torch.full((*t.shape[:-1], SIZE), value, dtype=t.dtype, device=t.device)], dim=-1)

    old = []
    for net in ("actor", "critic"):
        sd = ckpt[f"{net}_state_dict"]
        old.append(tuple(sd["mlp.0.weight"].shape))
        sd["mlp.0.weight"] = pad(sd["mlp.0.weight"], 0.0)
        # fixed scale: the normaliser has counted 1e8 samples and would hardly learn these
        spread = 0.1
        for key, v in (("_mean", 0.0), ("_var", spread**2), ("_std", spread)):
            sd[f"obs_normalizer.{key}"] = pad(sd[f"obs_normalizer.{key}"], v)
    sd = ckpt["actor_state_dict"]
    sd["distribution.std_param"] = sd["distribution.std_param"].clamp(min=min_std)
    for s in ckpt["optimizer_state_dict"]["state"].values():
        for key in ("exp_avg", "exp_avg_sq"):
            if tuple(s[key].shape) in old:
                s[key] = pad(s[key], 0.0)
    return ckpt
