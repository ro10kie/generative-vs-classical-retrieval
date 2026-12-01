"""The two-tower objective, session tower and training loop (gvcr.two_tower)."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gvcr.sequences import Sequences
from gvcr.two_tower import (
    TowerParams,
    TwoTower,
    batch_loss,
    log_sampling_rates,
    sampled_softmax_loss,
    train,
)

N_ITEMS = 40


def reference_loss(queries, positives, model, log_p, p, uniform):
    """Per-position softmax written out term by term."""
    table = F.normalize(model.item.weight, dim=-1)
    candidates = sorted(set(positives.tolist()))
    total = 0.0
    for q, pos in zip(queries, positives.tolist(), strict=True):
        terms = {}
        for c in candidates:
            logit = float(q @ table[c]) / p.temperature
            if p.logq:
                logit -= math.log(len(positives)) + float(log_p[c])
            terms[("in", c)] = logit
        for k, u in enumerate(uniform.tolist()):
            if u == pos:
                continue  # accidental hit masked
            logit = float(q @ table[u]) / p.temperature
            if p.logq:
                logit -= math.log(len(uniform) / (N_ITEMS - 1))
            terms[("u", k)] = logit
        denom = math.log(sum(math.exp(v) for v in terms.values()))
        total += denom - terms[("in", pos)]
    return total / len(positives)


@pytest.mark.parametrize("logq", [False, True])
@pytest.mark.parametrize("n_uniform", [0, 7])
def test_loss_matches_term_by_term_reference(logq, n_uniform):
    torch.manual_seed(0)
    model = TwoTower(N_ITEMS, 8, 8)
    p = TowerParams(dim=8, hidden=8, logq=logq, n_uniform=n_uniform, temperature=0.5)
    queries = F.normalize(torch.randn(6, 8), dim=-1)
    positives = torch.tensor([3, 5, 3, 9, 1, 5])
    counts = np.arange(N_ITEMS) % 7
    log_p = log_sampling_rates(counts)
    gen = torch.Generator().manual_seed(4)
    got = sampled_softmax_loss(queries, positives, model, log_p, p, gen)
    uniform = (
        torch.randint(1, N_ITEMS, (n_uniform,), generator=torch.Generator().manual_seed(4))
        if n_uniform
        else torch.zeros(0, dtype=torch.long)
    )
    if n_uniform:  # the draw must contain an accidental hit for the mask to be exercised
        assert set(uniform.tolist()) & set(positives.tolist())
    assert float(got.detach()) == pytest.approx(
        reference_loss(queries, positives, model, log_p, p, uniform), rel=1e-5
    )


def test_session_tower_is_causal_and_ignores_right_padding():
    torch.manual_seed(1)
    model = TwoTower(N_ITEMS, 8, 8).eval()
    a = torch.tensor([[4, 7, 9, 2, 0, 0]])
    b = torch.tensor([[4, 7, 9, 5, 6, 0]])  # differs from position 3 on
    with torch.no_grad():
        sa, sb = model.session_states(a), model.session_states(b)
        assert torch.allclose(sa[0, :3], sb[0, :3])
        assert not torch.allclose(sa[0, 3], sb[0, 3])
        # The first position starts from a zero state: same as a length-1 sequence.
        assert torch.allclose(model.session_states(torch.tensor([[4]]))[0, 0], sa[0, 0])
        # The empty session is the projection of a zero state.
        h0 = torch.zeros(1, 8)
        assert torch.allclose(model.empty_session(), F.normalize(model.out(h0), dim=-1)[0])


def pattern_sequences(n=300, window=8, seed=0):
    """Next item = current item + 1 (mod), with random starts and lengths."""
    rng = np.random.default_rng(seed)
    items = np.zeros((n, window), dtype=np.int32)
    lengths = rng.integers(2, window + 1, n).astype(np.int16)
    for i, length in enumerate(lengths):
        start = rng.integers(1, N_ITEMS)
        items[i, :length] = (start - 1 + np.arange(length)) % (N_ITEMS - 1) + 1
    return Sequences(np.arange(n, dtype=np.int32), items, np.zeros_like(items), lengths)


def test_training_learns_a_simple_pattern():
    seq = pattern_sequences()
    p = TowerParams(
        dim=16,
        hidden=32,
        epochs=8,
        batch_sessions=32,
        lr=1e-2,
        n_uniform=8,
        temperature=0.1,
        checkpoint_every=10_000,
    )
    counts = np.ones(N_ITEMS, dtype=np.int64)
    model, losses = train(seq, N_ITEMS, counts, p, "cpu", log=lambda *_: None)
    assert losses[-1] < 0.5 * losses[0]
    with torch.no_grad():
        states = model.session_states(torch.from_numpy(seq.items))
        top1 = (states[:, 0] @ model.item_vectors()[1:].T).argmax(-1) + 1
    expected = torch.from_numpy(seq.items[:, 1])
    assert (top1 == expected).float().mean() > 0.9


def test_resumed_training_equals_uninterrupted(tmp_path, monkeypatch):
    seq = pattern_sequences(n=100)
    p = TowerParams(dim=8, hidden=8, epochs=2, batch_sessions=16, n_uniform=4, checkpoint_every=3)
    counts = np.ones(N_ITEMS, dtype=np.int64)
    full, full_losses = train(seq, N_ITEMS, counts, p, "cpu", log=lambda *_: None)

    import gvcr.two_tower as tt

    calls = {"n": 0}
    real_step = torch.optim.Adam.step

    def failing_step(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 10:  # preempted in the second epoch, after the step-9 checkpoint
            raise RuntimeError("preempted")
        return real_step(self, *a, **k)

    monkeypatch.setattr(torch.optim.Adam, "step", failing_step)
    ckpt = tmp_path / "ckpt.pt"
    with pytest.raises(RuntimeError, match="preempted"):
        tt.train(seq, N_ITEMS, counts, p, "cpu", checkpoint=ckpt, log=lambda *_: None)
    monkeypatch.setattr(torch.optim.Adam, "step", real_step)
    resumed, resumed_losses = tt.train(
        seq, N_ITEMS, counts, p, "cpu", checkpoint=ckpt, log=lambda *_: None
    )
    for name, value in full.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name]), name
    assert resumed_losses == pytest.approx(full_losses)


def test_batch_loss_uses_only_real_targets():
    torch.manual_seed(2)
    model = TwoTower(N_ITEMS, 8, 8)
    p = TowerParams(dim=8, hidden=8, n_uniform=0, logq=False)
    log_p = log_sampling_rates(np.ones(N_ITEMS, dtype=np.int64))
    short = torch.tensor([[3, 4, 0, 0]])
    loss = batch_loss(model, short, log_p, p)
    # One real target (4 after 3), so the loss is a single softmax over one candidate: zero.
    assert float(loss) == pytest.approx(0.0, abs=1e-6)
