"""The content two-tower (docs/design.md, 8.8-f)."""

import numpy as np
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2 import content
from gvcr.m2.data import convert
from gvcr.m2.harness import cases, load_dataset, training
from gvcr.two_tower import own_session_only

C = {"logq_items": "trained", "dim": 8, "hidden": 16, "item_hidden": 16, "temperature": 0.05, "n_uniform": 1000,
     "lr": 0.01, "batch_size": 8, "max_epochs": 2, "patience": 5}  # fmt: skip


def test_own_user_rule_is_m1s_rule():
    users = torch.tensor([7, 7, 3, 3, 9])
    target = torch.tensor([0, 1, 1, 2, 3])  # candidate index of each example's target
    ours = content.own_user_only(users, target, 4)
    m1 = own_session_only(torch.tensor([0, 0, 1, 1, 2]), target, 4)
    assert torch.equal(ours, m1)


@pytest.fixture
def setup(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=3)
    convert(cfg)
    ds = load_dataset(cfg)
    text = np.random.default_rng(0).standard_normal((ds.n_items, 6)).astype(np.float32)
    return cfg, ds, text, tmp_path


def test_items_without_a_training_row_get_finite_scores(setup):
    _cfg, ds, text, _ = setup
    torch.manual_seed(0)
    model = content.ContentTwoTower(6, C)
    cs = cases(ds, "valid", 3)
    s = content.scorer(model, torch.from_numpy(text), "cpu")(cs.history, cs.hist_len)
    assert torch.isfinite(s).all()  # the text reaches every item, new or not


def test_the_full_softmax_branch_takes_every_trained_item_once(setup):
    _cfg, ds, text, _ = setup
    tr = training(ds, 3)
    torch.manual_seed(0)
    model = content.ContentTwoTower(6, C)
    ex = tr.examples
    trained = torch.from_numpy(np.flatnonzero(np.bincount(tr.item, minlength=tr.n_items) > 0))
    args = (model, torch.from_numpy(text), torch.from_numpy(np.where(ex.history >= 0, ex.history, 0)),
            torch.from_numpy(ex.hist_len.astype(np.int64)), torch.from_numpy(ex.target.astype(np.int64)),
            torch.from_numpy(ex.user.astype(np.int64)), trained, torch.zeros(tr.n_items))  # fmt: skip
    full = content.loss(*args, C)
    sampled = content.loss(*args, dict(C, n_uniform=3), torch.Generator().manual_seed(0))
    assert torch.isfinite(full) and torch.isfinite(sampled) and full != sampled


def test_without_in_batch_candidates_the_loss_is_cross_entropy_over_trained_items(setup):
    _cfg, ds, text, _ = setup
    tr = training(ds, 3)
    torch.manual_seed(0)
    model = content.ContentTwoTower(6, C)
    ex = tr.examples
    trained = torch.from_numpy(np.flatnonzero(np.bincount(tr.item, minlength=tr.n_items) > 0))
    t = torch.from_numpy(text)
    hist = torch.from_numpy(np.where(ex.history >= 0, ex.history, 0))
    n = torch.from_numpy(ex.hist_len.astype(np.int64))
    pos = torch.from_numpy(ex.target.astype(np.int64))
    users = torch.from_numpy(ex.user.astype(np.int64))
    got = content.loss(model, t, hist, n, pos, users, trained, torch.zeros(tr.n_items),
                       dict(C, in_batch=False))  # fmt: skip
    # By hand: each example's softmax over every trained item, its own target among them.
    scores = model.queries(model.item_vectors(t[hist]), n) @ model.item_vectors(t[trained]).T
    scores = scores / C["temperature"]
    picked = torch.stack([scores[i, int((trained == pos[i]).nonzero())] for i in range(len(pos))])
    assert torch.allclose(got, (torch.logsumexp(scores, 1) - picked).mean())
    with pytest.raises(ValueError, match="full softmax"):  # a sampled softmax has no such variant
        content.loss(model, t, hist, n, pos, users, trained, torch.zeros(tr.n_items),
                     dict(C, in_batch=False, n_uniform=3))  # fmt: skip


def test_training_resumes_exactly(setup):
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    quiet = {"log": lambda _: None}
    content.train(C, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "a.pt", **quiet)
    content.train(dict(C, max_epochs=1), cfg["eval"], text, tr, ds, valid, 0, "cpu",
                  tmp / "b.pt", **quiet)  # fmt: skip
    out = content.train(C, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "b.pt", **quiet)
    assert out["resumed_after_epoch"] == 1 and out["epochs"] == 2
    a = torch.load(tmp / "a.pt", weights_only=False)["model"]
    b = torch.load(tmp / "b.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_logq_shares_ignore_items_without_a_training_row():
    counts = np.array([3, 0, 1, 5])
    more = np.concatenate([counts, np.zeros(4, dtype=counts.dtype)])  # items seen only later
    assert np.allclose(content.log_shares(more)[:4], content.log_shares(counts))
    assert np.isclose(np.exp(content.log_shares(counts))[counts > 0].sum(), 1.0)


def test_a_checkpoint_refuses_other_text_vectors(setup):
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    quiet = {"log": lambda _: None}
    content.train(C, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "a.pt", **quiet)
    content.load_best(C, tmp / "a.pt", "cpu", text)  # the vectors it was trained on load
    with pytest.raises(RuntimeError, match="other text vectors"):
        content.load_best(C, tmp / "a.pt", "cpu", text + 1)
    content.train(dict(C, max_epochs=1), cfg["eval"], text, tr, ds, valid, 0, "cpu",
                  tmp / "b.pt", **quiet)  # fmt: skip
    with pytest.raises(RuntimeError, match="other text vectors"):  # nor resume on them
        content.train(C, cfg["eval"], text + 1, tr, ds, valid, 0, "cpu", tmp / "b.pt", **quiet)


def test_training_uses_the_shares_over_trained_items(setup, monkeypatch):
    cfg, ds, text, tmp = setup
    calls = []
    real = content.log_shares
    monkeypatch.setattr(
        content, "log_shares", lambda counts: calls.append(len(counts)) or real(counts)
    )
    content.train(dict(C, max_epochs=1), cfg["eval"], text, training(ds, 3), ds,
                  cases(ds, "valid", 3), 0, "cpu", tmp / "c.pt", log=lambda _: None)  # fmt: skip
    assert calls == [ds.n_items]
