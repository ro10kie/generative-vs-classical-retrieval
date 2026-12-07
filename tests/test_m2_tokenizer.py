"""The semantic tokenizer (docs/design.md, 8.8-b)."""

import numpy as np
import pytest
import torch

from gvcr.m2.tokenizer import collision_codes, fit, kmeans, semantic_ids


def _blobs(rng, centers, per, scale=0.01):
    return np.concatenate([c + scale * rng.standard_normal((per, len(c))) for c in centers])


def test_kmeans_finds_separated_clusters():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((5, 8)) * 10
    x = torch.from_numpy(_blobs(rng, centers, 40))
    c = kmeans(x, 5, torch.Generator().manual_seed(1)).numpy()
    # Every true center has a centroid next to it.
    d = ((centers[:, None, :] - c[None, :, :]) ** 2).sum(-1).min(1)
    assert (d < 0.01).all()


def test_residual_levels_reduce_the_error():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 16))
    tok = fit(x, 3, 8, seed=0)
    codes = tok.assign(x)
    errors, recon = [], np.zeros_like(x)
    for level in range(3):
        recon = recon + tok.centroids[level][codes[:, level]]
        errors.append(((x - recon) ** 2).sum())
    assert errors[0] > errors[1] > errors[2]


def test_fitting_uses_only_the_given_items_and_the_seed():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 8))
    fitted_on = np.arange(300) < 200
    first = np.ones(300, bool)
    a, _ = semantic_ids(x, fitted_on, first, 2, 6, seed=3)
    y = x.copy()
    y[200:] = rng.standard_normal((100, 8))  # change items it is not fitted on
    b, _ = semantic_ids(y, fitted_on, first, 2, 6, seed=3)
    assert np.array_equal(a[:200, :2], b[:200, :2])
    c, _ = semantic_ids(x, fitted_on, first, 2, 6, seed=4)
    assert not np.array_equal(a, c)


def test_codes_are_unique_and_first_pass_codes_ignore_the_second():
    prefix = np.array([[0, 1], [0, 1], [2, 2], [0, 1], [2, 2]])
    first = np.array([False, True, True, True, False])
    col = collision_codes(prefix, first)
    assert col.tolist() == [2, 0, 0, 1, 1]  # first-pass items 1 and 3 numbered before item 0
    assert len({(*p, c) for p, c in zip(prefix.tolist(), col.tolist(), strict=True)}) == 5
    # Dropping the second-pass items leaves the first-pass codes as they were.
    keep = first
    assert collision_codes(prefix[keep], first[keep]).tolist() == col[keep].tolist()


def test_semantic_ids_refuses_fitting_outside_the_first_pass():
    x = np.zeros((4, 2))
    with pytest.raises(ValueError):
        semantic_ids(x, np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 1], bool), 1, 1, 0)


def test_code_stats_count_the_first_pass_only():
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((60, 4))
    first = np.arange(60) < 40
    codes, stats = semantic_ids(vectors, first.copy(), first, 2, 3, seed=0)
    assert stats["items"] == 40
    assert stats["collision_code_max"] == int(codes[first, -1].max())
