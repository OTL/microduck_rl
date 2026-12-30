"""The feed-forward of the v2.0 jump: a search (CEM) over sagittal joint keys in MuJoCo, then the played
motion as skills/hop_v2_ref.json + skills/hop_v2.json (mochi-skill-reference-1, tasks/qdd_skill.py).

The keys drive PD targets; every candidate is played on the nominal robot and on 3 changed ones (delay,
flex, mass, friction, weaker motors). The table holds the angles, speeds and torques of the nominal play,
so the residual policy starts from a motion the simulated robot can do.

  QDD_ROBOT=v2 python scripts/qdd_v2_jump_search.py search --out /tmp/w/jump.npz --budget-s 500
  QDD_ROBOT=v2 python scripts/qdd_v2_jump_search.py export --out /tmp/w/jump.npz
"""

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "qdd_getup_search"))
import real_cem as C  # noqa: E402

DT = 0.002
T_CROUCH, T_PUSH0, T_TOTAL = 1.2, 1.4, 3.6
RISE_GOAL, CLEAR_GOAL = 0.07, 0.11  # m
L_IDX, R_IDX = [0, 3, 4], [5, 8, 9]  # hip pitch, knee, ankle
TAU_FRACTION = 0.78  # of the peaks: the table may hold 0.8
# name, start, spread, low, high
P = [
    ("crouch_knee", 1.65, 0.1, 1.2, 1.83),
    ("crouch_pitch", 0.45, 0.08, 0.0, 0.6),
    ("crouch_x", 0.0, 0.01, -0.03, 0.03),
    ("t_push", 0.16, 0.03, 0.08, 0.35),
    ("push_hip", -0.35, 0.15, -1.2, 0.5),
    ("push_knee", 0.45, 0.15, 0.1, 1.2),
    ("push_ankle", -0.05, 0.15, -0.8, 0.48),
    ("t_hold", 0.04, 0.02, 0.0, 0.12),
    ("t_tuck", 0.08, 0.02, 0.05, 0.16),
    ("tuck_hip", -0.9, 0.15, -1.75, 0.0),
    ("tuck_knee", 1.5, 0.15, 0.6, 1.83),
    ("tuck_ankle", -0.5, 0.15, -0.82, 0.3),
    ("t_ext", 0.08, 0.02, 0.05, 0.16),
    ("land_hip", -0.7, 0.12, -1.4, 0.0),
    ("land_knee", 1.1, 0.12, 0.5, 1.6),
    ("land_ankle", -0.25, 0.12, -0.8, 0.45),
    ("t_abs", 0.2, 0.05, 0.08, 0.4),
    ("abs_hip", -0.9, 0.12, -1.6, -0.2),
    ("abs_knee", 1.4, 0.12, 0.7, 1.8),
    ("abs_ankle", -0.55, 0.12, -0.82, 0.1),
    ("arm_up", -0.9, 0.25, -2.0, 0.0),
    ("arm_t", 0.05, 0.04, -0.1, 0.2),
]
NAMES = [p[0] for p in P]
G: dict = {}


def crouch(r, knee, pitch, x_off):
    """hip, ankle with flat soles, the torso leaning ``pitch`` forward and the CoM over the soles + x_off."""
    m = r.m
    d = mujoco.MjData(m)
    lo, hi = -0.85, 0.3
    q = np.zeros(3)
    for _ in range(24):
        ank = (lo + hi) / 2
        hip = -pitch - knee - ank
        d.qpos[:7] = [0, 0, 1, math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
        d.qpos[r.qa] = r.stand
        for ids in (L_IDX, R_IDX):
            d.qpos[r.qa[ids]] = [hip, knee, ank]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        e = d.subtree_com[0, 0] - d.xpos[r.feet, 0].mean() - x_off
        q = np.array([hip, knee, ank])
        if e > 0:  # too far forward: ankle more to the back (plantar), i.e. larger angle
            lo = ank
        else:
            hi = ank
    return q


def keys_of(r, x):
    p = dict(zip(NAMES, x))
    c = crouch(r, p["crouch_knee"], p["crouch_pitch"], p["crouch_x"])
    s = r.stand[L_IDX]
    t = T_PUSH0
    ks = [(0.0, s), (0.1, s), (T_CROUCH, c), (t, c)]
    for dt, name in (("t_push", "push"), ("t_hold", "push"), ("t_tuck", "tuck"), ("t_ext", "land")):
        t += p[dt] + 1e-3
        ks.append((t, np.array([p[f"{name}_{j}"] for j in ("hip", "knee", "ankle")])))
    t_land = t
    t += p["t_abs"]
    ks.append((t, np.array([p[f"abs_{j}"] for j in ("hip", "knee", "ankle")])))
    ks.append((max(t + 0.9, 2.95), s))
    arm = [(0.0, 0.0), (T_PUSH0 - 0.15, 0.0), (T_PUSH0 + p["t_push"] + p["arm_t"], p["arm_up"])]
    arm += [(t_land + 0.15, 0.6 * p["arm_up"]), (t_land + 0.8, 0.0)]
    return ks, arm


def smooth(ks, t):
    ts = [k[0] for k in ks]
    j = int(np.searchsorted(ts, t, side="right")) - 1
    if j >= len(ks) - 1:
        return ks[-1][1]
    s = (t - ts[j]) / (ts[j + 1] - ts[j])
    slow = ts[j] < T_PUSH0 - 1e-6 or ts[j + 1] - ts[j] > 0.5
    s = s * s * (3 - 2 * s) if slow else s
    return ks[j][1] + s * (ks[j + 1][1] - ks[j][1])


def sole_low(r, d):
    z = []
    for g in r.sole:
        R = d.geom_xmat[g].reshape(3, 3)
        z.append(d.geom_xpos[g, 2] - np.abs(R[2]) @ r.m.geom_size[g])
    return min(z)


VARIANTS = (  # friction, flex, torso mass, delay steps, motors, volt
    (0.8, 1e9, 0.0, 2, 1.0, 44.0),
    (0.6, 250.0, 0.5, 4, 0.9, 42.0),
    (1.0, 400.0, -0.4, 2, 1.0, 47.0),
    (0.8, 600.0, 0.3, 6, 0.95, 40.0),
)


def play(r, x, var, record=False):
    m, (fr, flex, mass, delay, strength, volt) = r.m, var
    ks, arm = keys_of(r, x)
    n = int(T_TOTAL / DT)
    tgt = np.tile(r.stand, (n + 1, 1))
    tgt[:, 11] = tgt[:, 13] = r.elbow0
    for i in range(n + 1):
        v = smooth(ks, i * DT)
        tgt[i, L_IDX] = tgt[i, R_IDX] = v
        tgt[i, 10] = tgt[i, 12] = r.sh0 + smooth(arm, i * DT)
    tgt = np.clip(tgt, r.lo + 0.03, r.hi - 0.03)
    dtgt = np.gradient(tgt, DT, axis=0)
    gain = 1 / (1 + r.kp / np.where(r.ankle, 0.5 * flex, flex))
    kp, kd = r.kp * gain, r.kd * gain
    fr0, m0 = m.geom_friction[r.sole].copy(), m.body_mass[r.torso]
    m.geom_friction[r.sole, 0], m.body_mass[r.torso] = fr, m0 + mass
    d = mujoco.MjData(m)
    d.qpos[2] = r.stand_z + 0.002
    d.qpos[3] = 1
    d.qpos[r.qa] = tgt[0]
    eff = r.eff * TAU_FRACTION * strength
    rec, air, load, peak_i, sat, dqmax = [], [], 0.0, 0.0, 0.0, 0.0
    clear = 0.0
    com0 = None
    rise = 0.0
    tilt_air = 0.0
    W = m.body_subtreemass[1] * 9.81
    f6 = np.zeros(6)
    ok = True
    for i in range(n):
        k = max(0, i - delay)
        q, dq = d.qpos[r.qa], d.qvel[r.va]
        raw = kp * (tgt[k] - q) + kd * (dtgt[k] - dq)
        tau, av = np.clip(raw, -eff, eff), strength * r.limit(dq, volt)
        tau = np.where(tau * dq > 0, np.clip(tau, -av, av), tau)
        sat += float(np.sum(np.maximum(np.abs(raw[:10]) - np.abs(tau[:10]), 0) > 5.0)) * DT
        if record:
            rec.append((q.copy(), dq.copy(), tau.copy(), d.qpos[:7].copy(), d.subtree_com[0].copy()))
        power = float(np.sum(tau * dq + r.copper * tau**2))
        if i * DT > 0.3:
            peak_i = max(peak_i, power / volt)
        d.qfrc_applied[r.va] = tau
        mujoco.mj_step(m, d)
        t = i * DT
        up = d.xmat[r.torso, 8]
        if up < 0.6 or not np.isfinite(d.qpos).all():
            ok = False
            break
        if t > T_PUSH0:
            touching = d.ncon > 0 and bool((d.contact.geom == r.floor).any())
            if not touching:
                air.append(t)
                clear = max(clear, sole_low(r, d))
                if len(air) == 1:
                    com0 = d.subtree_com[0].copy()
                rise = max(rise, d.subtree_com[0, 2] - com0[2])
                tilt_air = max(tilt_air, abs(float(np.linalg.norm(d.qvel[3:6]))))
            elif air:
                tot = sum(_fn(m, d, c, f6) for c in range(d.ncon))
                r.f = 0.6 * getattr(r, "f", 0.0) + 0.4 * tot
                load = max(load, r.f / W)
            if abs(dq[:10]).max() > dqmax:
                dqmax = abs(dq[:10]).max()
    m.geom_friction[r.sole], m.body_mass[r.torso] = fr0, m0
    r.f = 0.0
    if not ok:
        return -4.0 + 2 * t / T_TOTAL + 8 * min(rise, 0.05), dict(ok=0, rise=rise, clear=clear), rec
    drift = math.hypot(d.qpos[0], d.qpos[1])
    flight = air[-1] - air[0] if air else 0.0
    bounce = len(air) * DT < 0.8 * flight  # more than one flight
    tilt = math.degrees(math.acos(min(1, d.xmat[r.torso, 8])))
    err = float(np.abs(d.qpos[r.qa][:10] - r.stand[:10]).max())
    s = 3.0 + 40 * min(rise, RISE_GOAL) + 25 * min(clear, CLEAR_GOAL) - 4 * max(drift - 0.03, 0) - 0.05 * tilt
    s -= 1.0 * max(load - 3.0, 0) + 0.08 * max(peak_i - 26, 0) + 3.0 * sat + 0.25 * max(tilt_air - 1.0, 0)
    s -= 2.0 * bounce + 0.15 * max(dqmax - 18, 0) + 2 * max(err - 0.1, 0) + 20 * max(flight - 0.27, 0) + 40 * max(rise - 0.08, 0)
    info = dict(ok=1, rise=rise, clear=clear, drift=drift, load=load, amps=peak_i, sat=sat, flight=flight)
    info |= dict(t0=air[0] if air else 0, t1=air[-1] if air else 0, dq=dqmax, spin=tilt_air, tilt=tilt)
    return s, info, rec


def _fn(m, d, c, f6):
    mujoco.mj_contactForce(m, d, c, f6)
    return f6[0]


def init():
    r = C.Robot("")
    r.sole = [r.m.geom(f"{s}_foot_collision").id for s in "lr"]
    from mjlab_microduck.tasks import qdd_biped_arms as A

    r.sh0, r.elbow0 = A.ARM_WALK_SHOULDER0, A.ARM_WALK_ELBOW0
    v2 = C.mjlab_v2 = __import__("mjlab_microduck.robot.qdd_v2", fromlist=["x"])
    r.copper = np.array([v2.copper_per_nm2(n) for n in r.names])

    r.floor = r.m.geom("floor").id
    G["r"] = r


def job(x):
    out = [play(G["r"], x, v) for v in VARIANTS]
    s = [o[0] for o in out]
    return 0.6 * float(np.mean(s)) + 0.4 * min(s), out[0][1], [o[1].get("ok", 0) for o in out]


def export(x) -> None:
    """skills/hop_v2_ref.json + hop_v2.json from the nominal play (left and right averaged)."""
    from mjlab_microduck.robot import qdd_biped_constants as rc
    from mjlab_microduck.robot import qdd_v2

    r = G["r"]
    _, info, rec = play(r, x, VARIANTS[0], record=True)
    assert info["ok"], info
    step = 2  # rows every 4 ms
    q, dq, tau = (np.array([a_[k] for a_ in rec])[:, :10] for k in range(3))
    for a_ in (q, dq, tau):
        half = (a_[:, :5] * [1, -1, -1, 1, 1] + a_[:, 5:]) / 2
        half[:, 1:3] = 0.0  # sagittal
        a_[:, :5] = a_[:, 5:] = half
    t = np.arange(len(q)) * DT
    ks, arm = keys_of(r, x)
    # both ends: the standing pose at rest, no torque
    t_end = t[-1]
    on = np.clip((t - 0.05) / 0.35, 0, 1) * np.clip((t_end - 0.05 - t) / 0.35, 0, 1)
    on = (on * on * (3 - 2 * on))[:, None]
    q = r.stand[:10] + on * (q - r.stand[:10])
    tau = on * tau
    dq = np.gradient(q, DT, axis=0) * on
    q, dq, tau = (a_[::step] for a_ in (q, dq, tau))
    t = t[::step]
    t0, t1 = info["t0"], info["t1"]
    rs = np.interp(t, [0, 0.1, 0.4, T_PUSH0 - 0.05, T_PUSH0, t1 + 0.05, t1 + 0.3], [0.1, 0.1, 1.0, 1.0, 0.4, 0.4, 1.0])
    rnd = lambda a_, k: np.round(a_, k).tolist()  # noqa: E731
    out = dict(
        format="mochi-skill-reference-1",
        description="Feed-forward of the v2.0 jump, found by scripts/qdd_v2_jump_search.py: the angles, speeds and "
        "torques of the found motion on the nominal robot. Fields as skills/hop_ref.json.",
        dt=DT * step, joint_order=list(rc.QDD_JOINT_NAMES), n_rows=len(t),
        rise_m=round(info["rise"], 4), takeoff_speed_mps=round(math.sqrt(2 * 9.81 * info["rise"]), 4),
        t_takeoff=round(t0, 4), t_touchdown=round(t1, 4),
        q=rnd(q, 5), dq=rnd(dq, 4), tau_ff=rnd(tau, 3), residual_scale=rnd(rs, 3),
        foot_clear_m=round(info["clear"], 4), t_foot_clear=round((t0 + t1) / 2, 4),
    )  # fmt: skip
    skills = qdd_v2.DIR / "skills"
    (skills / "hop_v2_ref.json").write_text(json.dumps(out) + "\n")
    deg = lambda v: {n: round(math.degrees(a_), 1) for n, a_ in zip(("hip_pitch", "knee", "ankle_pitch"), v)}  # noqa: E731
    at = lambda s: q[int(round(s / (DT * step))), L_IDX]  # noqa: E731
    dur = 2.9
    spec = json.loads((skills / "hop.json").read_text())
    spec.update(
        name="hop_v2", reference_table="hop_v2_ref.json", duration_s=dur, settle_s=0.6,
        description=f"v2.0 の両足ジャンプ: 膝 {deg(ks[2][1])['knee']} 度までしゃがみ、重心を約 {100 * info['rise']:.0f} cm、足裏を約 "
        f"{100 * info['clear']:.0f} cm 上げる。元の動きは scripts/qdd_v2_jump_search.py。方策はその補正だけを学ぶ。",
        contact=[dict(t=0.0, feet="both"), dict(t=round(t0, 3), feet="none"), dict(t=round(t1, 3), feet="both")],
        keyframes=[dict(t=0.0, note="standing")]
        + [dict(t=round(s, 3), joints_deg=deg(at(s))) for s in (T_CROUCH, T_PUSH0, t0, (t0 + t1) / 2, t1, t1 + 0.25)]
        + [dict(t=dur, note="standing again")],
    )  # fmt: skip
    spec["flight"] = dict(
        com_rise_m=min(round(info["rise"], 3), 0.1), max_takeoff_speed_mps=1.4, max_landing_load_mg=4.0, toe_first=False
    )
    # torques are 2.6 x v1.1's, the power 2 x
    spec["reward_weights"].update(joint_torques=5.0e-5, joint_power=5.0e-4)
    (skills / "hop_v2.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
    keys = [(round(float(s), 3), round(float(v), 3)) for s, v in arm]
    (skills / "hop_v2_arms.json").write_text(json.dumps(dict(shoulder_add=keys)) + "\n")
    print({k: round(float(v), 3) for k, v in info.items()})


def search(a):
    mu, sd, lo, hi = (np.array([p[i] for p in P]) for i in (1, 2, 3, 4))
    if a.init:
        mu = np.load(a.init)["best"]
        sd = sd * 0.5
    rng = np.random.default_rng(a.seed)
    best, bx, keep, t0, it = -1e9, None, [], time.time(), 0
    with Pool(a.procs, init) as pool:
        while time.time() - t0 < a.budget_s:
            X = np.clip(mu + sd * rng.normal(size=(a.pop, mu.size)), lo, hi)
            X[0] = np.clip(mu, lo, hi)
            for j, x in enumerate(keep):
                X[1 + j] = x
            res = pool.map(job, list(X), chunksize=2)
            s = np.array([q[0] for q in res])
            el = np.argsort(s)[::-1][: a.pop // 6]
            mu = 0.4 * mu + 0.6 * X[el].mean(0)
            sd = 0.6 * sd + 0.4 * X[el].std(0) + 0.01 * (hi - lo) * 0.3
            keep = [X[i].copy() for i in el[:2]]
            if s[el[0]] > best:
                best, bx = s[el[0]], X[el[0]].copy()
                np.savez(a.out, best=bx, mu=mu)
            if it % 5 == 0:
                i = {k: round(float(v), 3) for k, v in res[el[0]][1].items()}
                print(f"{it} {time.time() - t0:.0f} s  best {s[el[0]]:.2f} elite {s[el].mean():.2f} ok {res[el[0]][2]} {i}", flush=True)
            it += 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("search", "show", "export"))
    p.add_argument("--out", required=True)
    p.add_argument("--init")
    p.add_argument("--budget-s", type=float, default=500)
    p.add_argument("--pop", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--procs", type=int, default=4)
    a = p.parse_args()
    if a.what == "search":
        search(a)
    else:
        init()
        x = np.load(a.out)["best"]
        if a.what == "export":
            export(x)
            sys.exit()
        print(json.dumps({n: round(float(v), 3) for n, v in zip(NAMES, x)}))
        for v in VARIANTS:
            s, i, _ = play(G["r"], x, v)
            print(round(s, 2), {k: round(float(q), 3) for k, q in i.items()})
