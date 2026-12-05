import random

import pytest
import torch

from trainmesh.training.sampler import (
    epoch_permutation,
    offsets,
    split_batch,
    step_indices,
    steps_per_epoch,
)


def test_permutation_deterministic():
    a = epoch_permutation(100, seed=7, epoch=3)
    b = epoch_permutation(100, seed=7, epoch=3)
    assert a.dtype == torch.int64
    assert torch.equal(a, b)


def test_permutation_differs_between_epochs():
    a = epoch_permutation(100, seed=7, epoch=0)
    b = epoch_permutation(100, seed=7, epoch=1)
    assert not torch.equal(a, b)


def test_permutation_is_a_permutation():
    p = epoch_permutation(57, seed=1, epoch=2)
    assert torch.equal(torch.sort(p).values, torch.arange(57))


def test_steps_per_epoch():
    assert steps_per_epoch(1000, 256) == 3
    with pytest.raises(ValueError, match="fewer than"):
        steps_per_epoch(100, 256)


def test_split_batch_even():
    assert split_batch(256, [1, 1, 1, 1]) == [64] * 4


def test_split_batch_remainder_goes_to_lowest_index_on_tie():
    assert split_batch(10, [1, 1, 1]) == [4, 3, 3]


def test_split_batch_min_one_each():
    assert split_batch(5, [100, 1]) == [4, 1]


def test_split_batch_errors():
    with pytest.raises(ValueError):
        split_batch(3, [1, 1, 1, 1])
    with pytest.raises(ValueError):
        split_batch(10, [1, 0])
    with pytest.raises(ValueError):
        split_batch(10, [1, -2])
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            split_batch(10, [1, bad])


def test_split_batch_property():
    rng = random.Random(0)
    for _ in range(200):
        k = rng.randint(1, 8)
        g = rng.randint(k, 300)
        weights = [rng.uniform(0.01, 100.0) for _ in range(k)]
        b = split_batch(g, weights)
        assert len(b) == k
        assert sum(b) == g
        assert all(x >= 1 for x in b)


def test_offsets():
    assert offsets([4, 3, 3]) == [0, 4, 7]


def test_step_slices_disjoint_and_cover():
    perm = epoch_permutation(100, seed=0, epoch=0)
    b = [4, 3, 3]
    offs = offsets(b)
    parts = [step_indices(perm, 2, 10, o, n) for o, n in zip(offs, b)]
    assert torch.equal(torch.cat(parts), perm[20:30])


def test_step_indices_wrong_size_raises():
    perm = epoch_permutation(20, seed=0, epoch=0)
    with pytest.raises(ValueError):
        step_indices(perm, 1, 10, 0, 50)
