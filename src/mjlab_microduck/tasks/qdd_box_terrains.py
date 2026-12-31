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
