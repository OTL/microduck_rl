#!/usr/bin/env python3
"""Flat, then rough x 2 resumed from it, unattended: Mjlab-Velocity-{Flat,Rough}-QddBipedArmsReal.

Runs on the PC in the yatai checkout (it uses its .env, like robo's rl/yatai_launch.py):

  cd ~/yatai && python3 .../qdd_walk_real_chain.py --launcher .../yatai_launch.py --ref <sha> \
      --out .../rl/runs/walk_real --results-repo <clone of this repo on results/walk-1227> [--from box1]

After each stage the ONNX, video, snapshots and log go to results/walk1227[_imu]/<stage>/ of
the results repo and are pushed. It stops when a stage fails, and before a stage that could take
the total past --max-jpy (a stage costs at most ~310 yen: yatai ends a job after 3 h).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# --variant imu: the RealImu tasks, own checkpoints and results folder, so both can run at once
EXPERIMENT = {"base": "qdd_biped_walk_real", "imu": "qdd_biped_walk_real_imu"}
SUFFIX = {"base": "", "imu": "Imu"}
# (stage, task, iterations, the run_name it resumes: only runs called that are looked at)
STAGES = [("flat", "Flat", 2500, None), ("box1", "Rough", 1500, "flat"), ("box2", "Rough", 1500, "rough_box")]
STAGE_MAX_JPY = 330
STAGE_USUAL_JPY = 200  # what a stage of the other variant still to finish is counted as


def dotenv(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        m = re.match(rf"\s*(?:export\s+)?{name}\s*=\s*(.*)", line)
        if m:
            return m[1].strip().strip("'\"") or None
    return None


def newest_checkpoint(experiment: str, run_name: str) -> str:
    """'<experiment>/<run>/model_<n>.pt' with the largest n in yatai's checkpoint repo."""
    repo, token = dotenv("YATAI_DUCK_CKPT_REPO"), dotenv("HF_TOKEN")
    url = f"https://huggingface.co/api/models/{repo}/tree/main/{experiment}?recursive=true&limit=1000"
    found = []
    while url:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            found += [f["path"] for f in json.load(r)]
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
            url = m[1] if m else None
    ckpts = [(int(m[1]), p) for p in found if (m := re.search(rf"_{run_name}/model_(\d+)\.pt$", p))]
    if not ckpts:
        sys.exit(f"no checkpoint of {experiment} *_{run_name} in {repo}")
    return max(ckpts)[1]


def log_jpy(log: Path) -> float:
    """What the launcher last reported for a stage (the running cost while it trains)."""
    if not log.exists():
        return 0.0
    return max((float(x) for x in re.findall(r"約([\d.]+)円", log.read_text(encoding="utf-8"))), default=0.0)


def other_jpy(out: Path) -> float:
    """The other variant running beside this one: spent, or the usual cost if not finished."""
    total = 0.0
    for stage, *_ in STAGES:
        yen, done = log_jpy(out / stage / "launch.log"), any((out / stage).glob("*.onnx"))
        total += yen if done else max(yen, STAGE_USUAL_JPY)
    return total


def push(repo: Path, folder: Path, results: str, stage: str) -> None:
    dst = repo / "results" / results / stage
    dst.mkdir(parents=True, exist_ok=True)
    for f in folder.iterdir():
        if f.suffix in (".onnx", ".mp4", ".log"):  # the .json repeats the ONNX in base64
            shutil.copy(f, dst)
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "add", "-f", f"results/{results}"], check=True)
    subprocess.run([*git, "commit", "-qm", f"results: {results} {stage}"])
    for k in range(4):
        if subprocess.run([*git, "push", "-q", "origin", "HEAD"]).returncode == 0:
            return
        subprocess.run([*git, "pull", "-q", "--rebase"])  # the other variant pushes here too
        time.sleep(10 * 2**k)
    print(f"push failed ({stage}), the files are in {dst}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--launcher", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--results-repo", required=True)
    p.add_argument("--variant", choices=list(EXPERIMENT), default="base")
    p.add_argument("--from", dest="first", choices=[s[0] for s in STAGES], default="flat")
    p.add_argument("--max-jpy", type=float, default=1200)
    p.add_argument("--other-out", help="--out of the variant running at the same time")
    p.add_argument("--total-jpy", type=float, default=1500, help="limit of both variants together")
    a = p.parse_args()
    spent = 0.0
    first = [s[0] for s in STAGES].index(a.first)
    results = "walk1227" + ("" if a.variant == "base" else f"_{a.variant}")
    for stage, ground, iters, resume in STAGES[first:]:
        task = f"Mjlab-Velocity-{ground}-QddBipedArmsReal{SUFFIX[a.variant]}"
        if spent + STAGE_MAX_JPY > a.max_jpy:
            sys.exit(f"stop before {stage}: {spent:.0f} yen spent, limit {a.max_jpy:.0f}")
        both = spent + (other_jpy(Path(a.other_out)) if a.other_out else 0.0)
        if both + STAGE_MAX_JPY > a.total_jpy:
            sys.exit(f"stop before {stage}: {both:.0f} yen with the other variant, limit {a.total_jpy:.0f}")
        folder = Path(a.out) / stage
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", a.launcher, "--via-server", "--task", task, "--ref", a.ref, "--envs", "4096"]
        cmd += ["--iters", str(iters), "--video-s", "20", "--snap-every-s", "1200"]
        cmd += ["--label", f"mochi {results} {stage}", "--out", str(folder)]
        if resume:
            ckpt = newest_checkpoint(EXPERIMENT[a.variant], resume)
            print(f"{stage}: resume {ckpt}", flush=True)
            cmd += ["--resume", ckpt]
        log = folder / "launch.log"
        with open(log, "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        spent += log_jpy(log)
        push(Path(a.results_repo), folder, results, stage)
        print(f"{stage}: exit {rc}, {spent:.0f} yen so far", flush=True)
        if rc != 0:
            sys.exit(f"{stage} failed, see {log}")


if __name__ == "__main__":
    main()
