"""Export the get-up and the roll found by real_cem.py as the references of
Mjlab-Getup-Chain-QddBipedArmsReal, with the start library of that task.

  uv run python scripts/qdd_getup_search/export_real_ref.py STAND.npz ROLL.npz

Writes into src/mjlab_microduck/robot/qdd_biped/:
  getup_demo_traj_arms_real.npz  from the front: qpos / qvel every 20 ms of one get-up, ref_*
  getup_roll_ref_arms_real.npz   from the back onto the front: ref_*
  getup_states_arms_real.npz     the falls and crouches of getup_states_arms.npz + --n-path states
                                 along get-ups that stood (random falls, frictions, flex ..)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mjlab_microduck.tasks  # noqa: F401  (first: registers the tasks once)
import mujoco
import numpy as np
import real_cem as C

from mjlab_microduck.robot import qdd_biped_constants as rc

FRAME_DT = 0.02
SIM_KINDS = ("push", "stride", "drop", "crouch")


def ref_arrays(r: C.Robot, path: Path, goal: str) -> dict:
    f = np.load(path)
    keys, durs = C.unpack(r, f["best"], int(f["nk"]), goal)
    return dict(
        joint_names=np.array(r.names),
        ref_keys=keys.astype(np.float32),
        ref_durs_s=durs.astype(np.float32),
        ref_prep_s=np.float32(C.PREP_S),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stand", type=Path)
    ap.add_argument("roll", type=Path)
    ap.add_argument("--n-path", type=int, default=1500)
    ap.add_argument("--runs", type=int, default=24)
    a = ap.parse_args()
    C._init("")
    r: C.Robot = C.G["r"]
    m = r.m
    assert [m.joint(i + 1).name for i in range(14)] == r.names  # qpos[7:] in the reference's order
    f = np.load(a.stand)
    x, nk = f["best"], int(f["nk"])
    goal = str(f["goal"]) if "goal" in f.files else "stand"  # "lunge": left and right on their own
    rng = np.random.default_rng(0)
    starts, par = C.fall_starts(r, prone=True), C.params(rng, a.runs)
    par[0] = (0.9, 400.0, 0.0, 1.0, 45.0, 5, 1.0, 0.7, None) if rc.V2 else (0.9, 160.0, 0.0, 1.0, 22.0, C.COMMAND_DELAY_STEPS, 1.0, 1.0, None)
    runs = []
    for p in par:
        _, ok, fr = C.rollout((x, nk, goal, starts[rng.integers(len(starts))], p), record=True)
        if ok:
            runs.append(([q for q, _ in fr], [v for _, v in fr]))
    print(f"get-up: {len(runs)} of {a.runs} stood")
    stand = ref_arrays(r, a.stand, goal)
    keep = int(round((C.PREP_S + float(stand["ref_durs_s"].sum()) + 0.5) / FRAME_DT))
    runs = [(np.array(q)[:keep], np.array(v)[:keep]) for q, v in runs]
    np.savez_compressed(
        rc.QDD_GETUP_REAL_DEMO_NPZ,
        qpos=runs[0][0].astype(np.float32),
        qvel=runs[0][1].astype(np.float32),
        demo=np.zeros(keep, np.int8),
        names=np.array([f"arms_prone_real:{a.stand.name}"]),
        **stand,
    )
    np.savez_compressed(rc.QDD_GETUP_REAL_ROLL_NPZ, source=np.array(a.roll.name), **ref_arrays(r, a.roll, "roll"))

    lib = np.load(rc.QDD_GETUP_ARMS_STATES_NPZ)
    kinds = [str(k) for k in lib["kinds"]]
    order = [[str(n) for n in lib["joint_names"]].index(n) for n in r.names]
    sel = np.isin(lib["kind"], [kinds.index(k) for k in SIM_KINDS])
    n0 = int(sel.sum())
    d = mujoco.MjData(m)
    rows = dict(z=[], quat=[], q=[], rv=[], v=[], frame=[], tilt=[])
    for _ in range(a.n_path):
        Q, V = runs[rng.integers(len(runs))]
        i = int(rng.integers(keep))
        q, v = Q[i].copy(), V[i] * rng.uniform(0.8, 1.2)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        q[7:] = np.clip(q[7:] + rng.normal(0, 0.03, 14), r.lo, r.hi)
        rows["z"].append(q[2])
        rows["quat"].append(q[3:7])
        rows["q"].append(q[7:])
        rows["rv"].append(np.r_[v[:3], d.xmat[r.torso].reshape(3, 3) @ v[3:6]])  # world frame
        rows["v"].append(v[6:])
        rows["frame"].append(i)
        rows["tilt"].append(np.degrees(np.arccos(np.clip(d.xmat[r.torso, 8], -1, 1))))
    frame = np.array(rows["frame"], np.int32)
    n = a.n_path
    none = np.full(n0, -1.0, np.float32)
    names = [*SIM_KINDS, "path"]

    def cat(old, new, dtype=np.float32):
        return np.concatenate([np.asarray(old, dtype), np.asarray(new, dtype)])

    np.savez_compressed(
        rc.QDD_GETUP_REAL_STATES_NPZ,
        root_z=cat(lib["root_z"][sel], rows["z"]),
        root_quat=cat(lib["root_quat"][sel], rows["quat"]),
        joint_pos=cat(np.clip(lib["joint_pos"][sel][:, order], r.lo, r.hi), rows["q"]),
        tilt_deg=cat(lib["tilt_deg"][sel], rows["tilt"]),
        root_vel=cat(np.zeros((n0, 6)), rows["rv"]),
        joint_vel=cat(np.zeros((n0, 14)), rows["v"]),
        kind=np.r_[[names.index(kinds[k]) for k in lib["kind"][sel]], np.full(n, names.index("path"))].astype(np.int64),
        kinds=np.array(names),
        joint_names=np.array(r.names),
        remain_s=np.r_[none, (keep - 1 - frame) * FRAME_DT].astype(np.float32),
        alpha=np.full(n0 + n, -1.0, np.float32),
        demo_frame=np.r_[np.full(n0, -1, np.int32), frame],
    )
    print(f"states: {n0} falls and crouches + {n} along the get-up ({keep * FRAME_DT:.1f} s)")


if __name__ == "__main__":
    main()
