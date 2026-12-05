from pathlib import Path

import pytest

from benchmarks.run_benchmark import _new_run_dir, _subdirs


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
