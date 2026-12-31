"""The v2.0 robot (robot/qdd_v2.py) as one MuJoCo scene for the robo repo's sim_bridge (mochi2/robot/scene_v2.xml):
torque actuators clamped at the motors' peaks, the sensors bridge.py reads, a floor.

    QDD_ROBOT=v2 uv run scripts/export_v2_scene.py ~/robo/mochi2/robot/scene_v2.xml
"""

import sys

import mjlab.tasks  # noqa: F401  (loads the task package first)
import mujoco

from mjlab_microduck.robot import qdd_biped_constants as rc


def build() -> mujoco.MjSpec:
    assert rc.V2, "run with QDD_ROBOT=v2"
    spec = rc.get_qdd_biped_getup_arms_spec()
    spec.modelname = "mochi_v2_scene"
    for j in spec.joints:
        if j.name in rc.QDD_ARMS_JOINT_NAMES:
            pk = rc.qdd_v2.joint(j.name)[4]
            a = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.gainprm[0], a.ctrlrange, a.ctrllimited = 1.0, [-pk, pk], 1
    for name, kind in (("imu_gyro", mujoco.mjtSensor.mjSENS_GYRO),):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    for g in spec.geoms:  # as the training's collision cfg (GETUP_COLLISION)
        if g.name.endswith("_foot_collision"):
            g.condim, g.priority, g.friction = 3, 1, [0.8, 0.02, 0.01]
        elif g.name.endswith("_collision"):
            g.condim, g.priority, g.friction = 3, 1, [rc.BODY_FRICTION, 0.02, 0.01]
    w = spec.worldbody
    w.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    t = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         width=512, height=512, rgb1=[0.55, 0.58, 0.62], rgb2=[0.62, 0.65, 0.69])
    m = spec.add_material(name="grid", texrepeat=[8, 8])
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t.name
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], material="grid", contype=0,
               conaffinity=1 | rc.GETUP_FLOOR_BIT, friction=[0.8, 0.02, 0.01])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    return spec


if __name__ == "__main__":
    s = build()
    print("mass", s.compile().body_mass.sum())
    open(sys.argv[1], "w").write(s.to_xml())
