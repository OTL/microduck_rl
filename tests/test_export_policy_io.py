"""scripts/export.py must give the QDD policies the contract (policy_io) the robot's controller asks for."""

from pathlib import Path
from types import SimpleNamespace

import onnx
from onnx import TensorProto, helper

from mjlab_microduck.export import _policy_io_from_runner


class _Runner:
    """Writes an ONNX beside the checkpoint as the QDD runners do, with the metadata given."""

    def __init__(self, props):
        self.props, self.logger = props, SimpleNamespace()

    def _get_export_paths(self, path):
        return Path(path).parent, "p.onnx", Path(path).parent / "p.onnx"

    def save(self, path):
        assert self.logger.writer is None and self.logger.logger_type is None
        io = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in ("x", "y")]
        model = helper.make_model(helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", io[:1], io[1:]))
        helper.set_model_props(model, self.props)
        onnx.save(model, str(self._get_export_paths(path)[2]))


def test_policy_io_is_copied_from_the_runner():
    props = {"policy_io": "{}", "policy_io_sha256": "abc", "run_path": "x"}
    assert _policy_io_from_runner(_Runner(props)) == {"policy_io": "{}", "policy_io_sha256": "abc"}


def test_no_contract_is_only_a_warning(capsys):
    assert _policy_io_from_runner(_Runner({"run_path": "x"})) == {}
    assert "no policy_io" in capsys.readouterr().out
