#!/usr/bin/env python3
"""Embed the controller's contract (policy_io) into an ONNX that yatai exported without it.

    python scripts/attach_policy_io.py <TASK_ID> in.onnx out.onnx

Only for the "Real" QDD walking tasks. Without it mochi builds 39 observations and refuses
to start; checkpoints written by the task's own runner already carry it.
"""

import shutil
import sys

import onnx

from mjlab_microduck.tasks.qdd_biped_real import real_policy_io_onnx_metadata


def main():
    task, src, dst = sys.argv[1:]
    if "QddBipedArmsReal" not in task:
        sys.exit(f"{task} is not a Real walking task")
    shutil.copy(src, dst)
    model = onnx.load(dst)
    old = {p.key: p.value for p in model.metadata_props}
    onnx.helper.set_model_props(model, {**old, **real_policy_io_onnx_metadata(task)})
    onnx.save(model, dst)
    print(f"{dst}: policy_io of {task}")


if __name__ == "__main__":
    main()
