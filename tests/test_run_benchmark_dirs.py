from pathlib import Path

import pytest

from benchmarks.run_benchmark import _new_run_dir, _subdirs, validate_train_flags


def test_validate_train_flags_accepts_good_values():
    validate_train_flags(5, 0.05, 0.9)
    validate_train_flags(1, 0.05, 0.0)


@pytest.mark.parametrize("epochs,lr,momentum", [
    (0, 0.05, 0.0), (1, 0.0, 0.0), (1, -1.0, 0.0), (1, float("nan"), 0.0),
    (1, float("inf"), 0.0), (1, 0.05, 1.0), (1, 0.05, -0.1), (1, 0.05, float("nan")),
])
def test_validate_train_flags_rejects_bad_values(epochs, lr, momentum):
    with pytest.raises(ValueError):
        validate_train_flags(epochs, lr, momentum)


def test_new_run_dir_picks_the_one_new_dir():
    old, new = Path("b/20261201-ring"), Path("b/20261202-ring")
    assert _new_run_dir({old}, {old, new}) == new
    assert _new_run_dir(set(), {new}) == new


@pytest.mark.parametrize("before,after", [
    ({Path("a")}, {Path("a")}),                      # nothing new
    (set(), {Path("a"), Path("b")}),                 # two new
])
def test_new_run_dir_requires_exactly_one(before, after):
    with pytest.raises(RuntimeError, match="exactly one new run directory"):
        _new_run_dir(before, after)


def test_subdirs_ignores_files(tmp_path):
    (tmp_path / "run1").mkdir()
    (tmp_path / "note.txt").write_text("x")
    assert _subdirs(tmp_path) == {tmp_path / "run1"}
