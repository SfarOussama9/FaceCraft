"""Checkpoint saving on Windows: another process (generate.py, antivirus) may briefly hold last.pt open."""
import os

import pytest
import torch


def test_save_ckpt_retries_when_file_is_locked(tmp_path, monkeypatch):
    import training.common as common
    calls, real_replace = [], os.replace

    def locked_twice(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        real_replace(src, dst)

    monkeypatch.setattr(common.os, "replace", locked_twice)
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    common.save_ckpt(tmp_path / "last.pt", torch.nn.Linear(2, 2), None, None, 5, {"a": 1})
    assert len(calls) == 3
    assert torch.load(tmp_path / "last.pt", weights_only=False)["step"] == 5


def test_save_ckpt_gives_up_if_file_stays_locked(tmp_path, monkeypatch):
    import training.common as common

    def always_locked(src, dst):
        raise PermissionError(32, "in use")

    monkeypatch.setattr(common.os, "replace", always_locked)
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        common.save_ckpt(tmp_path / "last.pt", torch.nn.Linear(2, 2), None, None, 5, {"a": 1})
