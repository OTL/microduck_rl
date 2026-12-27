#!/usr/bin/env python3
"""Flat, then rough x 2 resumed from it, unattended: Mjlab-Velocity-{Flat,Rough}-QddBipedArmsReal.

Runs on the PC in the yatai checkout (it uses its .env, like robo's rl/yatai_launch.py):

  cd ~/yatai && python3 .../qdd_walk_real_chain.py --launcher .../yatai_launch.py --ref <sha> \
      --out .../rl/runs/walk_real --results-repo <clone of this repo on results/walk-1227> [--from rough1]

After each stage the ONNX, video, snapshots and log go to results/walk1227/<stage>/ of the
results repo and are pushed. It stops when a stage fails, and before a stage that could take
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

EXPERIMENT = "qdd_biped_walk_real"
FLAT, ROUGH = "Mjlab-Velocity-Flat-QddBipedArmsReal", "Mjlab-Velocity-Rough-QddBipedArmsReal"
STAGES = [("flat", FLAT, 2500), ("rough1", ROUGH, 1500), ("rough2", ROUGH, 1500)]
STAGE_MAX_JPY = 330


def dotenv(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        m = re.match(rf"\s*(?:export\s+)?{name}\s*=\s*(.*)", line)
        if m:
            return m[1].strip().strip("'\"") or None
    return None


def newest_checkpoint() -> str:
    """'<experiment>/<run>/model_<n>.pt' with the largest n in yatai's checkpoint repo."""
    repo, token = dotenv("YATAI_DUCK_CKPT_REPO"), dotenv("HF_TOKEN")
    url = f"https://huggingface.co/api/models/{repo}/tree/main/{EXPERIMENT}?recursive=true&limit=1000"
    found = []
    while url:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            found += [f["path"] for f in json.load(r)]
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
            url = m[1] if m else None
    ckpts = [(int(m[1]), p) for p in found if (m := re.search(r"/model_(\d+)\.pt$", p))]
    if not ckpts:
        sys.exit(f"no checkpoint of {EXPERIMENT} in {repo}")
    return max(ckpts)[1]


def push(repo: Path, folder: Path, stage: str) -> None:
    dst = repo / "results" / "walk1227" / stage
    dst.mkdir(parents=True, exist_ok=True)
    for f in folder.iterdir():
        if f.suffix in (".onnx", ".mp4", ".log"):  # the .json repeats the ONNX in base64
            shutil.copy(f, dst)
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "add", "-f", "results/walk1227"], check=True)
    subprocess.run([*git, "commit", "-qm", f"results: walk_real {stage}"])
    for k in range(4):
        if subprocess.run([*git, "push", "-q", "origin", "HEAD"]).returncode == 0:
            return
        time.sleep(10 * 2**k)
    print(f"push failed ({stage}), the files are in {dst}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--launcher", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--results-repo", required=True)
    p.add_argument("--from", dest="first", choices=[s[0] for s in STAGES], default="flat")
    p.add_argument("--max-jpy", type=float, default=1200)
    a = p.parse_args()
    spent = 0.0
    first = [s[0] for s in STAGES].index(a.first)
    for stage, task, iters in STAGES[first:]:
        if spent + STAGE_MAX_JPY > a.max_jpy:
            sys.exit(f"stop before {stage}: {spent:.0f} yen spent, limit {a.max_jpy:.0f}")
        folder = Path(a.out) / stage
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", a.launcher, "--via-server", "--task", task, "--ref", a.ref, "--envs", "4096"]
        cmd += ["--iters", str(iters), "--video-s", "20", "--snap-every-s", "1200"]
        cmd += ["--label", f"mochi walk_real {stage}", "--out", str(folder)]
        if stage != "flat":
            ckpt = newest_checkpoint()
            print(f"{stage}: resume {ckpt}", flush=True)
            cmd += ["--resume", ckpt]
        log = folder / "launch.log"
        with open(log, "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        yen = [float(x) for x in re.findall(r"約([\d.]+)円", log.read_text(encoding="utf-8"))]
        spent += max(yen, default=0.0)
        push(Path(a.results_repo), folder, stage)
        print(f"{stage}: exit {rc}, {spent:.0f} yen so far", flush=True)
        if rc != 0:
            sys.exit(f"{stage} failed, see {log}")


if __name__ == "__main__":
    main()
