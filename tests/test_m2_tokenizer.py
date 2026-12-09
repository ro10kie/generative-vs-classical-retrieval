"""The semantic tokenizer (docs/design.md, 8.8-b)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gvcr.m2.tokenizer import (
    RQVAE,
    collision_codes,
    fit,
    fit_rqvae,
    kmeans,
    reconstruction_error,
    rqvae_semantic_ids,
    semantic_ids,
)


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


# --- The RQ-VAE variant (8.12-f) --------------------------------------------------------------

TINY = {"hidden": [16, 8], "lr": 0.05, "batch_size": 32, "epochs": 4, "beta": 0.25}


def test_the_rqvae_layers_mirror_and_end_without_an_activation():
    m = RQVAE([12, 16, 8], levels=2, k=4)
    assert [type(x).__name__ for x in m.encoder] == ["Linear", "ReLU", "Linear"]
    assert [(x.in_features, x.out_features) for x in m.decoder if hasattr(x, "in_features")] == [
        (8, 16), (16, 12)]  # fmt: skip
    assert not any(p.requires_grad for p in m.buffers())


def test_codebooks_start_from_the_kmeans_of_the_encoder_outputs_level_by_level():
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.standard_normal((60, 12)).astype(np.float32))
    torch.manual_seed(0)
    m = RQVAE([12, 16, 8], levels=2, k=4)
    m.init_codebooks(x, torch.Generator().manual_seed(1), 50)
    z = m.encoder(x).double().detach()
    c0 = kmeans(z, 4, torch.Generator().manual_seed(1), 50)
    assert torch.allclose(m.codebooks[0].double(), c0, atol=1e-5)
    code = torch.cdist(z, c0).argmin(1)
    counts = torch.bincount(code, minlength=4).float()
    assert torch.equal(m.counts[0], counts)
    assert torch.allclose(m.sums[0], m.codebooks[0] * counts[:, None], atol=1e-5)


def test_a_moving_average_step_follows_the_smoothed_counts():
    m = RQVAE([4, 2], levels=1, k=3, decay=0.9, eps=1e-5)
    m.codebooks[0] = torch.tensor([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]])
    m.counts[0] = torch.tensor([2.0, 2.0, 0.0])
    m.sums[0] = m.codebooks[0] * m.counts[0][:, None]
    x = torch.tensor([[0.1, 0.0], [0.9, 1.2], [1.1, 1.0]])
    _, codes, _ = m.quantize(x, update=True)
    assert codes[:, 0].tolist() == [0, 1, 1]  # chosen with the codebook as it was
    counts = 0.9 * torch.tensor([2.0, 2.0, 0.0]) + 0.1 * torch.tensor([1.0, 2.0, 0.0])
    sums = 0.9 * torch.tensor([[0.0, 0.0], [2.0, 2.0], [0.0, 0.0]]) + 0.1 * torch.tensor(
        [[0.1, 0.0], [2.0, 2.2], [0.0, 0.0]])  # fmt: skip
    n = counts.sum()
    smoothed = (counts + 1e-5) / (n + 3e-5) * n
    assert torch.allclose(m.codebooks[0], sums / smoothed[:, None], atol=1e-6)


def test_only_the_first_level_commitment_reaches_the_encoder():
    """As in SpecGR's code, a level's residual is taken from the passed-on code, so the later
    levels' commitment terms send no gradient back."""
    torch.manual_seed(0)
    m = RQVAE([4, 3], levels=3, k=2)
    m.codebooks.normal_()
    z = torch.randn(5, 3, requires_grad=True)
    _, _, commitment = m.quantize(z, update=False)
    (g,) = torch.autograd.grad(commitment, z)
    q0 = m.codebooks[0][torch.cdist(z.detach(), m.codebooks[0]).argmin(1)]
    (g0,) = torch.autograd.grad(F.mse_loss(q0, z), z)
    assert torch.allclose(g, g0, atol=1e-6)


def test_the_rqvae_learns_to_rebuild_its_inputs():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((200, 12)).astype(np.float32)
    short = fit_rqvae(x, {**TINY, "epochs": 1}, 2, 4, seed=0)
    long = fit_rqvae(x, {**TINY, "epochs": 40}, 2, 4, seed=0)
    t = torch.from_numpy(x)
    err = [reconstruction_error(x, m.rebuild(m.encode(t)).numpy(), np.ones(200, bool))
           for m in (short, long)]  # fmt: skip
    assert err[1] < err[0]


def test_rqvae_ids_are_seeded_and_fitted_on_the_given_items_only():
    """8.12-f's test: neither the fitted network nor a code of the validation catalogue changes
    when items outside it (first seen in the test period) are added, removed or changed."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((120, 12)).astype(np.float32)
    fitted_on = np.arange(120) < 80
    first = np.arange(120) < 100  # items 100..119: first seen in the test period
    a, sa = rqvae_semantic_ids(x, fitted_on, first, 2, 4, 0, TINY, max_iter=20)
    y = x.copy()
    y[100:] = rng.standard_normal((20, 12))  # changed
    b, sb = rqvae_semantic_ids(y, fitted_on, first, 2, 4, 0, TINY, max_iter=20)
    c, sc = rqvae_semantic_ids(x[:100], fitted_on[:100], first[:100], 2, 4, 0, TINY, max_iter=20)
    assert np.array_equal(a[:100], b[:100]) and np.array_equal(a[:100], c)
    assert sa == sb == sc  # statistics count the validation catalogue only
    assert "reconstruction_error" in sa and sa["items"] == 100
    d, _ = rqvae_semantic_ids(x, fitted_on, first, 2, 4, 1, TINY, max_iter=20)
    assert not np.array_equal(a, d)
    with pytest.raises(ValueError):
        rqvae_semantic_ids(x, np.arange(120) < 110, first, 2, 4, 0, TINY)


def test_the_control_restarts_a_code_whose_count_falls_below_one():
    m = RQVAE([4, 2], levels=1, k=3, decay=0.9, restart=torch.Generator().manual_seed(0))
    m.codebooks[0] = torch.tensor([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]])
    m.counts[0] = torch.tensor([2.0, 2.0, 0.5])  # the third code is unused
    m.sums[0] = m.codebooks[0] * m.counts[0][:, None]
    x = torch.tensor([[0.1, 0.0], [0.9, 1.2], [1.1, 1.0]])
    m.quantize(x, update=True)
    assert m.counts[0][2] == pytest.approx(0.99)
    drawn = m.sums[0][2] / 0.99
    assert any(torch.allclose(drawn, row) for row in x)  # one of the batch's inputs
    n = m.counts[0].sum()
    assert torch.allclose(m.codebooks[0][2], m.sums[0][2] / ((0.99 + 1e-5) / (n + 3e-5) * n))
    off = RQVAE([4, 2], levels=1, k=3, decay=0.9)
    off.codebooks[0] = torch.tensor([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]])
    off.counts[0] = torch.tensor([2.0, 2.0, 0.5])
    off.quantize(x, update=True)
    assert off.counts[0][2] == pytest.approx(0.45)  # without the switch, nothing is restarted


def test_the_restart_keeps_the_fit_on_the_given_items_only():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((120, 12)).astype(np.float32)
    fitted_on, first = np.arange(120) < 80, np.arange(120) < 100
    on = {**TINY, "restart_unused": True}
    a, _ = rqvae_semantic_ids(x, fitted_on, first, 2, 4, 0, on, max_iter=20)
    y = x.copy()
    y[100:] = rng.standard_normal((20, 12))
    b, _ = rqvae_semantic_ids(y, fitted_on, first, 2, 4, 0, on, max_iter=20)
    assert np.array_equal(a[:100], b[:100])
    off, _ = rqvae_semantic_ids(x, fitted_on, first, 2, 4, 0, TINY, max_iter=20)
    assert a.shape == off.shape
