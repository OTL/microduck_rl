"""Rough terrain for the QDD biped made of boxes only (Mjlab-Velocity-Rough-QddBipedArmsReal*).

The height-field columns of qdd_biped_rough_env_cfg (bumps, slope, waves: 55 % of the robots)
get wrong foot contacts in mujoco_warp 3.8.1 (at most 3 per foot, normals off), and a policy
that walks on the plane falls on height fields of zero height. bumps also ignores the
difficulty: 0-4 cm on every row. Box ground is exact, but only with the "nativeccd" disable
flag (qdd_biped_real._make): tests/test_qdd_real.py compares it with the plane.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput

from mjlab_microduck.robot import qdd_v2

STEP_HEIGHT_MAX = 0.05  # m, stairs up and down (as before)
GRID_MAX = 0.03  # m, 35 cm paving (as before)
BOARD_MAX = 0.03  # m, scattered boards, mats, door sills
if qdd_v2.V2:  # longer legs
    STEP_HEIGHT_MAX, GRID_MAX, BOARD_MAX = 0.075, 0.045, 0.045
RAMP_MAX_DEG = 10.0
RAMP_RUN = 0.6  # m along x per ramp: at most 11 cm high, so walking off the side is a small step


@dataclass(kw_only=True)
class BoxRampsTerrainCfg(SubTerrainCfg):
    """A flat platform at the origin, then ramps down, up and down along x (full width in y)."""

    slope_deg_range: tuple[float, float]
    run: float = RAMP_RUN
    num_runs: int = 3  # per side; odd, so the patch ends at z = 0

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del rng
        body = spec.body("terrain")
        lo, hi = self.slope_deg_range
        a = math.radians(lo + difficulty * (hi - lo))
        sx, sy = self.size
        top = self.run * math.tan(a)
        platform = sx - 2 * self.num_runs * self.run
        assert platform > 0.5 and self.num_runs % 2 == 1
        t = 0.1  # half thickness of the slabs
        geoms = [
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx / 2, sy / 2, t), pos=(sx / 2, sy / 2, -t)),
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=(platform / 2, sy / 2, t), pos=(sx / 2, sy / 2, top - t)
            ),
        ]
        for side in (-1, 1):
            for k in range(self.num_runs):
                mid = platform / 2 + (k + 0.5) * self.run  # from the centre
                pitch = side * a * (1 if k % 2 == 0 else -1)  # about y: + = down towards +x
                # centre of the slab: half a thickness below the middle of its top face
                x = sx / 2 + side * mid - math.sin(pitch) * t
                z = top / 2 - math.cos(pitch) * t
                g = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX, size=(self.run / 2 / math.cos(a), sy / 2, t), pos=(x, sy / 2, z)
                )
                g.quat = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
                geoms.append(g)
        shades = [0.4 + 0.05 * (i % 4) for i in range(len(geoms))]
        return TerrainOutput(
            origin=np.array([sx / 2, sy / 2, top]),
            geometries=[TerrainGeometry(geom=g, color=(s, s, s + 0.05, 1.0)) for g, s in zip(geoms, shades)],
        )


@dataclass(kw_only=True)
class BoxSlopeTerrainCfg(SubTerrainCfg):
    """One long slope on each side (in x) of a flat platform at the origin, the full width in y.

    kind "top": down from it, back at z = 0 at the patch border; "pit": up from it; "side": the ground leans about x
    within ``lean_over`` m (+y is the higher side) and stays so up to the border, where the next row goes on."""

    kind: str
    slope_deg_range: tuple[float, float]
    platform: float = 1.2
    lean_over: float = 0.6
    strips: int = 12

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del rng
        body = spec.body("terrain")
        lo, hi = self.slope_deg_range
        a = math.radians(lo + difficulty * (hi - lo))
        sx, sy = self.size
        run, t = (sx - self.platform) / 2, 0.1  # m, half thickness of the slabs
        geoms = []

        def slab(x: float, z: float, length: float, roll: float = 0.0, pitch: float = 0.0):
            """(x, sy / 2, z): the middle of its top face"""
            assert roll == 0.0 or pitch == 0.0
            n = np.array([math.sin(pitch), -math.sin(roll), math.cos(roll) * math.cos(pitch)])
            half_y = sy / 2 / math.cos(roll)
            g = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=(length / 2, half_y, t), pos=np.array([x, sy / 2, z]) - t * n
            )
            angle = roll + pitch
            g.quat = np.array([math.cos(angle / 2), *(math.sin(angle / 2) * np.array([roll != 0.0, pitch != 0.0, 0.0]))])
            geoms.append(g)

        if self.kind == "side":
            top, low = 0.0, -sy / 2 * math.tan(a)
        else:
            top = run * math.tan(a) * (1 if self.kind == "top" else -1)
            low = min(0.0, top)
        slab(sx / 2, low - 0.05, sx)  # the floor below everything (at the same height every contact would be there twice)
        slab(sx / 2, top, self.platform)
        for side in (-1, 1):
            if self.kind == "side":
                d = self.lean_over / self.strips
                for i in range(self.strips):
                    x = self.platform / 2 + (i + 0.5) * d
                    slab(sx / 2 + side * x, 0.0, d, roll=a * (i + 1) / self.strips)
                rest = run - self.lean_over
                slab(sx / 2 + side * (sx / 2 - rest / 2), 0.0, rest, roll=a)
            else:
                pitch = side * math.copysign(a, top)  # about y: + = down towards +x
                slab(sx / 2 + side * (self.platform + run) / 2, top / 2, run / math.cos(a), pitch=pitch)
        shades = [0.4 + 0.05 * (i % 4) for i in range(len(geoms))]
        return TerrainOutput(
            origin=np.array([sx / 2, sy / 2, top]),
            geometries=[TerrainGeometry(geom=g, color=(s, s, s + 0.05, 1.0)) for g, s in zip(geoms, shades)],
        )


def qdd_box_terrains_cfg(size: float, rows: int) -> TerrainGeneratorCfg:
    return TerrainGeneratorCfg(
        size=(size, size),
        border_width=10.0,
        num_rows=rows,
        num_cols=5,
        curriculum=True,
        sub_terrains={
            "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.15),
            "boards": terrain_gen.BoxRandomSpreadTerrainCfg(
                proportion=0.25,
                num_boxes=60,
                box_width_range=(0.1, 0.5),
                box_length_range=(0.1, 0.5),
                box_height_range=(0.01, BOARD_MAX),  # x (0.2 .. 1) with the difficulty
                platform_width=0.8,
                border_width=0.25,
            ),
            "ramps": BoxRampsTerrainCfg(proportion=0.20, slope_deg_range=(0.0, RAMP_MAX_DEG)),
            "stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
                proportion=0.20,
                step_height_range=(0.0, STEP_HEIGHT_MAX),
                step_width=0.30,
                platform_width=1.5,
                border_width=0.5,
            ),
            "grid": terrain_gen.BoxRandomGridTerrainCfg(
                proportion=0.20,
                grid_width=0.35,  # must not divide the 5 m evenly (generator requirement)
                grid_height_range=(0.0, GRID_MAX),
                platform_width=1.5,
            ),
        },
        add_lights=False,
    )
