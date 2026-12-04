"""The two-tower objective, session tower and training loop (gvcr.two_tower)."""

import math
from dataclasses import replace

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
    own_session_only,
    sampled_softmax_loss,
    train,
)

N_ITEMS = 40
# Positions of the loss tests: their true items and the batch row (session) of each.
POSITIVES = [3, 5, 3, 9, 1, 5]
SESSIONS = [0, 0, 0, 1, 1, 2]


def reference_loss(queries, positives, model, log_p, p, uniform, sessions=None):
    """Per-position softmax written out term by term."""
    table = F.normalize(model.item.weight, dim=-1)
    targets = positives.tolist()
    candidates = sorted(set(targets))
    total = 0.0
    for i, (q, pos) in enumerate(zip(queries, targets, strict=True)):
        terms = {}
        for c in candidates:
            if p.reject_session_targets and c != pos:
                found_in = {sessions[j] for j, t in enumerate(targets) if t == c}
                if found_in == {sessions[i]}:
                    continue  # reached the batch only through this position's own session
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
@pytest.mark.parametrize("reject", [False, True])
def test_loss_matches_term_by_term_reference(logq, n_uniform, reject):
    torch.manual_seed(0)
    model = TwoTower(N_ITEMS, 8, 8)
    p = TowerParams(
        dim=8,
        hidden=8,
        logq=logq,
        n_uniform=n_uniform,
        temperature=0.5,
        reject_session_targets=reject,
    )
    queries = F.normalize(torch.randn(6, 8), dim=-1)
    positives = torch.tensor(POSITIVES)
    counts = np.arange(N_ITEMS) % 7
    log_p = log_sampling_rates(counts)
    gen = torch.Generator().manual_seed(4)
    got = sampled_softmax_loss(
        queries, positives, model, log_p, p, gen, sessions=torch.tensor(SESSIONS)
    )
    uniform = (
        torch.randint(1, N_ITEMS, (n_uniform,), generator=torch.Generator().manual_seed(4))
        if n_uniform
        else torch.zeros(0, dtype=torch.long)
    )
    if n_uniform:  # the draw must contain an accidental hit for the mask to be exercised
        assert set(uniform.tolist()) & set(positives.tolist())
    assert float(got.detach()) == pytest.approx(
        reference_loss(queries, positives, model, log_p, p, uniform, SESSIONS), rel=1e-5
    )


def test_own_session_only_masks_items_that_reach_the_batch_through_the_session_alone():
    candidates, target = torch.unique(torch.tensor(POSITIVES), return_inverse=True)
    assert candidates.tolist() == [1, 3, 5, 9]
    mask = own_session_only(torch.tensor(SESSIONS), target, len(candidates))
    assert mask.tolist() == [
        # item 1, 3, 5, 9
        [False, False, False, False],  # session 0, true item 3: its own item, not masked
        [False, True, False, False],  # session 0, true item 5: 3 occurs in session 0 only
        [False, False, False, False],  # session 0, true item 3; 5 occurs in session 2 too
        [True, False, False, False],  # session 1, true item 9: 1 occurs in session 1 only
        [False, False, False, True],  # session 1, true item 1: 9 occurs in session 1 only
        [False, False, False, False],  # session 2, true item 5: no other target of its own
    ]


def test_rejecting_session_targets_changes_the_loss_and_needs_the_sessions():
    torch.manual_seed(0)
    model = TwoTower(N_ITEMS, 8, 8)
    p = TowerParams(dim=8, hidden=8, n_uniform=0, temperature=0.5)
    queries = F.normalize(torch.randn(6, 8), dim=-1)
    positives, sessions = torch.tensor(POSITIVES), torch.tensor(SESSIONS)
    log_p = log_sampling_rates(np.ones(N_ITEMS, dtype=np.int64))
    off = sampled_softmax_loss(queries, positives, model, log_p, p)
    off_with_sessions = sampled_softmax_loss(queries, positives, model, log_p, p, sessions=sessions)
    assert torch.equal(off, off_with_sessions)  # off: the sessions are not used
    on = replace(p, reject_session_targets=True)
    fewer = sampled_softmax_loss(queries, positives, model, log_p, on, sessions=sessions)
    assert float(fewer) < float(off)  # rows that lose negatives have a smaller denominator
    with pytest.raises(ValueError, match="session of every position"):
        sampled_softmax_loss(queries, positives, model, log_p, on)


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


@pytest.mark.parametrize("reject", [False, True])
def test_training_learns_a_simple_pattern(reject):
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
        reject_session_targets=reject,
    )
    counts = np.ones(N_ITEMS, dtype=np.int64)
    model, losses = train(seq, N_ITEMS, counts, p, "cpu", log=lambda *_: None)
    assert losses[-1] < 0.5 * losses[0]
    with torch.no_grad():
        states = model.session_states(torch.from_numpy(seq.items))
        top1 = (states[:, 0] @ model.item_vectors()[1:].T).argmax(-1) + 1
    expected = torch.from_numpy(seq.items[:, 1])
    assert (top1 == expected).float().mean() > 0.9


@pytest.mark.parametrize("reject", [False, True])
def test_resumed_training_equals_uninterrupted(tmp_path, monkeypatch, reject):
    seq = pattern_sequences(n=100)
    p = TowerParams(
        dim=8,
        hidden=8,
        epochs=2,
        batch_sessions=16,
        n_uniform=4,
        checkpoint_every=3,
        reject_session_targets=reject,
    )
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


def test_checkpoint_from_before_the_session_setting_reads_as_off(tmp_path):
    seq = pattern_sequences(n=40)
    p = TowerParams(dim=8, hidden=8, epochs=1, batch_sessions=16, n_uniform=4)
    counts = np.ones(N_ITEMS, dtype=np.int64)
    ckpt = tmp_path / "ckpt.pt"
    train(seq, N_ITEMS, counts, p, "cpu", checkpoint=ckpt, log=lambda *_: None)
    state = torch.load(ckpt, weights_only=False)
    del state["params"]["reject_session_targets"]  # as stored before the setting existed
    torch.save(state, ckpt)
    train(seq, N_ITEMS, counts, p, "cpu", checkpoint=ckpt, log=lambda *_: None)  # accepted
    with pytest.raises(ValueError, match="different parameters"):
        on = replace(p, reject_session_targets=True)
        train(seq, N_ITEMS, counts, on, "cpu", checkpoint=ckpt, log=lambda *_: None)


def test_batch_loss_uses_only_real_targets():
    torch.manual_seed(2)
    model = TwoTower(N_ITEMS, 8, 8)
    p = TowerParams(dim=8, hidden=8, n_uniform=0, logq=False)
    log_p = log_sampling_rates(np.ones(N_ITEMS, dtype=np.int64))
    short = torch.tensor([[3, 4, 0, 0]])
    loss = batch_loss(model, short, log_p, p)
    # One real target (4 after 3), so the loss is a single softmax over one candidate: zero.
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_batch_loss_gives_every_position_the_session_of_its_row():
    torch.manual_seed(3)
    model = TwoTower(N_ITEMS, 8, 8)
    p = TowerParams(dim=8, hidden=8, n_uniform=0, logq=False, reject_session_targets=True)
    log_p = log_sampling_rates(np.ones(N_ITEMS, dtype=np.int64))
    items = torch.tensor([[1, 3, 4, 0], [2, 4, 6, 0]])  # targets: 3, 4 and 4, 6
    inputs, targets = items[:, :-1], items[:, 1:]
    mask = targets != 0
    queries = F.normalize(model.session_states(inputs)[mask], dim=-1)
    positives = targets[mask]
    by_row = sampled_softmax_loss(
        queries, positives, model, log_p, p, sessions=torch.tensor([0, 0, 1, 1])
    )
    one_session = sampled_softmax_loss(
        queries, positives, model, log_p, p, sessions=torch.zeros(4, dtype=torch.long)
    )
    got = batch_loss(model, items, log_p, p)
    assert float(got) == pytest.approx(float(by_row), rel=1e-6)
    assert float(got) != pytest.approx(float(one_session), rel=1e-3)
