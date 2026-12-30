"""The v2.0 switch (robot/qdd_v2.py). In subprocesses: the package reads it once, at import."""

import json
import os
import subprocess
import sys

CODE = """
import json, mjlab.tasks
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab_microduck.robot import qdd_v2
out = {"v2": qdd_v2.V2, "ids": [t for t in list_tasks() if "Mochi" in t or "QddBipedArmsReal" in t]}
if qdd_v2.V2:
    cfg = load_env_cfg("Mjlab-Velocity-Flat-QddBipedArmsRealImu-MochiV2")
    e = cfg.scene.entities["robot"].build().spec.compile()
    out["mass"] = float(sum(e.body_mass))
    out["joints"] = [e.joint(i).name for i in range(1, e.njnt)]
    out["knee"] = [float(x) for x in e.joint("l_knee").range]
    out["legs"] = [a.stiffness for a in cfg.scene.entities["robot"].articulation.actuators]
print("OUT" + json.dumps(out))
"""


def _run(v2: bool) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "QDD_ROBOT"} | {"CUDA_VISIBLE_DEVICES": ""}
    if v2:
        env["QDD_ROBOT"] = "v2"
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE], env=env, capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("OUT")]
    assert lines, r.stderr[-2000:]
    return json.loads(lines[0][3:])


def test_off_by_default():
    got = _run(False)
    assert not got["v2"]
    assert not [t for t in got["ids"] if t.endswith("-MochiV2")]


def test_v2_robot():
    got = _run(True)
    assert got["v2"]
    assert "Mjlab-Velocity-Flat-QddBipedArmsRealImu-MochiV2" in got["ids"]
    assert 13.0 < got["mass"] < 14.0
    leg = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch"]
    want = [f"{s}_{j}" for s in "lr" for j in leg]
    assert [j for j in got["joints"] if j in want] == want  # the policy's order
    assert abs(got["knee"][1] - 1.92) < 0.02  # 110 deg
    assert {25.0, 50.0, 60.0, 80.0, 100.0, 120.0} <= set(got["legs"])
