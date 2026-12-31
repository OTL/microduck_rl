#!/usr/bin/env python3
"""Embed the controller's contract (policy_io) into an ONNX that yatai exported without it.

    python scripts/attach_policy_io.py <TASK_ID> in.onnx out.onnx

For the "Real" QDD tasks (walking, get-up, jump; with or without -MochiV2). Without it mochi builds 39 observations and refuses
to start; checkpoints written by the task's own runner already carry it.
"""

import hashlib
import json
import shutil
import sys

import onnx

from record_controller_check import policy_io


def main():
    task, src, dst = sys.argv[1:]
    if "QddBipedArmsReal" not in task:
        sys.exit(f"{task} is not a Real task")
    shutil.copy(src, dst)
    model = onnx.load(dst)
    old = {p.key: p.value for p in model.metadata_props}
    text = json.dumps(policy_io(task), indent=2)
    new = {"policy_io": text, "policy_io_sha256": hashlib.sha256(text.encode()).hexdigest()}
    onnx.helper.set_model_props(model, {**old, **new})
    onnx.save(model, dst)
    print(f"{dst}: policy_io of {task}")


if __name__ == "__main__":
    main()
