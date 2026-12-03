"""Checkpoint loading rejects files that are not weights-only checkpoints."""

import pytest
import torch

from ecgxai.artifacts import create_run
from ecgxai.evaluation.cli import main
from ecgxai.evaluation.predict import load_checkpoint


class _Payload:
    """A user-defined class that weights-only unpickling must refuse."""


def _write_garbage(path):
    path.write_bytes(b"not a checkpoint \x00\x01\x02" * 8)


def _write_custom_object(path):
    torch.save({"model_state": {}, "payload": _Payload()}, path)


def _write_empty(path):
    path.write_bytes(b"")  # torch.load raises EOFError


def _write_one_byte(path):
    path.write_bytes(b"\x80")  # a lone pickle PROTO opcode; torch.load raises IndexError


_WRITERS = [_write_garbage, _write_custom_object, _write_empty, _write_one_byte]


@pytest.mark.parametrize("write", _WRITERS)
def test_unloadable_checkpoint_is_a_value_error(tmp_path, write):
    """Corrupt bytes and non-weights-only pickles name the file in a ValueError."""
    path = tmp_path / "best.pt"
    write(path)
    with pytest.raises(ValueError, match="^best.pt: not a loadable weights-only checkpoint: ") as error:
        load_checkpoint(path, "cpu")
    assert error.value.__cause__ is not None


@pytest.mark.parametrize("write", _WRITERS)
def test_cli_evaluate_unloadable_checkpoint_exits_one(tmp_path, config_path, write, caplog):
    """The stage 06 CLI logs the unloadable checkpoint and returns status one."""
    run = create_run(tmp_path / "runs", "corrupt")
    write(run.best_checkpoint)
    assert main(["evaluate", "--data-config", str(config_path), "--run-dir", str(run.root)]) == 1
    assert "not a loadable weights-only checkpoint" in caplog.text
