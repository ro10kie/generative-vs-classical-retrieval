"""Popularity, co-visitation and SASRec of milestone 2 (docs/design.md, 8.4)."""

import json
import math
from collections import defaultdict

import numpy as np
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2 import sasrec
from gvcr.m2.baselines import (
    MS_PER_DAY,
    covisitation,
    covisitation_scorer,
    popularity,
    popularity_scorer,
)
from gvcr.m2.data import convert
from gvcr.m2.harness import Training, cases, load_dataset, training

CAP = 3


@pytest.fixture
def data(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=CAP)
    convert(cfg)
    ds = load_dataset(cfg)
    return {"cfg": cfg, "ds": ds, "tr": training(ds, CAP)}


def _training(sequences: list[list[int]], n_items: int, ts=None) -> Training:
    """A Training from per-user item sequences (users 0..n-1, in order)."""
    user = np.concatenate([np.full(len(s), u) for u, s in enumerate(sequences)]).astype(np.int32)
    pos = np.concatenate([np.arange(len(s)) for s in sequences]).astype(np.int32)
    item = np.concatenate(sequences).astype(np.int32)
    ts = np.arange(len(item), dtype=np.int64) if ts is None else np.asarray(ts, dtype=np.int64)
    return Training(n_items, user, item, ts, pos, examples=None)


def test_popularity_counts_the_window_and_cannot_score_unseen_items():
    day = MS_PER_DAY
    tr = _training([[0, 1, 2], [1, 2]], n_items=4, ts=[0, 5 * day, 9 * day, 8 * day, 9 * day])
    start = 10 * day
    assert popularity(tr, 0, start).tolist() == [1, 2, 2, -math.inf]
    assert popularity(tr, 3, start).tolist() == [0, 1, 2, -math.inf]  # rows from day 7 on
    scores = popularity_scorer(popularity(tr, 0, start))(np.zeros((5, 2), np.int32), np.ones(5))
    assert scores.shape == (5, 4)


def test_the_window_term_is_the_log_of_the_add_one_counts_ratio():
    from gvcr.m2.runs import window_term

    day = MS_PER_DAY
    # item 0: one old row; item 1: one old, one recent; item 2: two recent; item 3: no row
    tr = _training([[0, 1, 2], [1, 2]], n_items=4, ts=[0, 5 * day, 9 * day, 8 * day, 9 * day])
    term = window_term(tr, 3, 10 * day)  # the window: rows from day 7 on
    assert term.tolist() == pytest.approx([math.log(1 / 2), math.log(2 / 3), 0.0, 0.0])
    assert (term <= 0).all()
    # An item without rows gets the value of an item whose rows all lie in the window (8.11-j).
    assert term[3] == term[2] == 0.0
    assert window_term(tr, 0, 10 * day).tolist() == [0.0] * 4  # the window is the whole period
    assert window_term(tr, 1, 20 * day).tolist() == pytest.approx(
        [math.log(1 / 2), math.log(1 / 3), math.log(1 / 3), 0.0]
    )  # nothing in the window: only the whole period's counts are left


def _brute_pairs(sequences, window, decay):
    w = defaultdict(float)
    for s in sequences:
        for a in range(len(s)):
            for b in range(a + 1, min(len(s), a + window + 1)):
                w[(s[a], s[b])] += decay ** (b - a - 1)
    return w


def test_covisitation_matches_brute_force_and_keeps_the_top_k():
    rng = np.random.default_rng(3)
    n_items = 12
    sequences = [
        list(rng.choice(n_items, size=rng.integers(1, 8), replace=False)) for _ in range(40)
    ]
    tr = _training(sequences, n_items)
    for window, decay, top_k in [(1, 1.0, 100), (3, 0.5, 100), (4, 0.7, 3)]:
        nb = covisitation(tr, window, decay, top_k)
        brute = _brute_pairs(sequences, window, decay)
        for i in range(n_items):
            got = list(zip(nb.indices[nb.indptr[i] : nb.indptr[i + 1]].tolist(),
                           nb.weights[nb.indptr[i] : nb.indptr[i + 1]].tolist(), strict=True))  # fmt: skip
            want = sorted(
                ((j, v) for (a, j), v in brute.items() if a == i), key=lambda t: (-t[1], t[0])
            )
            assert [j for j, _ in got] == [j for j, _ in want[:top_k]]
            assert [v for _, v in got] == pytest.approx([v for _, v in want[:top_k]])


def test_covisitation_scores_and_the_popularity_fill():
    # Item 4 has no training row; item 3 has one but no neighbours of 0 or 1.
    tr = _training([[0, 1, 2], [1, 2], [3]], n_items=5)
    nb = covisitation(tr, 2, 0.5, 10)  # 0->1: 1, 0->2: .5, 1->2: 2
    fill = popularity(tr, 0, 100)  # [1, 2, 2, 1, -inf]
    score = covisitation_scorer(nb, 0.5, fill)
    history = np.array([[0, 1, -1], [3, -1, -1]], np.int32)
    s = score(history, np.array([2, 1], np.int32)).numpy()
    # Case 0: item 1 (recency 1) and item 0 (recency .5): score(1) = .5 * 1, score(2) = 2 + .5 * .5
    assert s[0, 2] == pytest.approx(2.25) and s[0, 1] == pytest.approx(0.5)
    assert -1 <= s[0, 0] < 0 and -1 <= s[0, 3] < 0  # no co-visitation: popularity order below
    assert s[0, 0] == s[0, 3]  # equal popularity: the harness breaks the tie by index
    assert s[0, 4] == -math.inf
    # Case 1: item 3 has no neighbours; the whole list is popularity.
    assert (s[1, :4] < 0).all() and s[1, 1] > s[1, 0]


def test_covisitation_keeps_the_order_of_tiny_scores():
    # Items 20 and 21 are reached only from the oldest of twelve history items, with weights 1
    # and 2; at recency decay 0.03 their scores are about 2e-17 and 4e-17, below float64's
    # resolution at 1.0. They must still come in the order of their scores, above the fill.
    tr = _training(
        [[0, 21, 99], [0, 20, 98], [0, 21, 97]] + [[i] for i in range(1, 12)], n_items=100
    )
    nb = covisitation(tr, 1, 1.0, 10)
    fill = popularity(tr, 0, 10_000)
    history = np.array([[0, *range(1, 12)]], np.int32)
    s = covisitation_scorer(nb, 0.03, fill)(history, np.array([12], np.int32)).numpy()[0]
    assert 0 < s[20] < s[21]
    assert s[21] > s[20] > s[[i for i in range(100) if i not in (20, 21)]].max()


def test_encode_skips_items_without_a_training_row_after_the_cut():
    tr = _training([[0, 2, 3]], n_items=5)  # items 1 and 4 have no training row
    vocab = sasrec.Vocab.from_training(tr)
    assert vocab.item_of.tolist() == [0, 2, 3] and vocab.model_of.tolist() == [1, 0, 2, 3, 0]
    history = np.array([[1, 2, 4], [0, 3, -1], [4, 1, -1]], np.int32)
    seq, lengths = sasrec.encode(history, np.array([3, 2, 2]), vocab)
    assert seq.tolist() == [[2, 0, 0], [1, 3, 0], [0, 0, 0]]
    assert lengths.tolist() == [1, 2, 1]  # nothing left: one padding item


SMALL = {
    "hidden": 8,
    "inner": 16,
    "layers": 2,
    "heads": 2,
    "dropout_hidden": 0.3,
    "dropout_attn": 0.3,
    "layer_norm_eps": 1e-12,
    "init_std": 0.02,
    "lr": 0.01,
    "weight_decay": 0.0,
    "batch_size": 8,
    "max_epochs": 2,
    "patience": 5,
}


def test_sasrec_output_ignores_what_follows_the_last_item():
    torch.manual_seed(0)
    model = sasrec.SASRec(10, 4, SMALL).eval()
    seq = torch.tensor([[3, 5, 0, 0], [3, 5, 7, 9]])
    h = model(seq, torch.tensor([2, 2]))
    assert torch.allclose(h[0], h[1], atol=1e-6)


def test_sasrec_resumes_exactly(data, tmp_path):
    ds, tr, cfg = data["ds"], data["tr"], data["cfg"]
    valid = cases(ds, "valid", CAP)
    pop = popularity(tr, 0, 1_000)
    quiet = {"log": lambda _: None}
    straight = tmp_path / "straight.pt"
    sasrec.train(SMALL, cfg["eval"], tr, ds, valid, 0, "cpu", straight, pop, **quiet)
    resumed = tmp_path / "resumed.pt"
    one = {**SMALL, "max_epochs": 1}
    sasrec.train(one, cfg["eval"], tr, ds, valid, 0, "cpu", resumed, pop, **quiet)
    out = sasrec.train(SMALL, cfg["eval"], tr, ds, valid, 0, "cpu", resumed, pop, **quiet)
    assert out["epochs"] == 2
    a = torch.load(straight, weights_only=False)["model"]
    b = torch.load(resumed, weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_sasrec_scores_unseen_items_minus_infinity(data):
    ds, tr = data["ds"], data["tr"]
    vocab = sasrec.Vocab.from_training(tr)
    model = sasrec.SASRec(len(vocab), CAP, SMALL)
    cs = cases(ds, "valid", CAP)
    s = sasrec.scorer(model, vocab, popularity(tr, 0, 1_000), "cpu")(cs.history, cs.hist_len)
    assert torch.isinf(s[:, ~ds.item_seen]).all() and torch.isfinite(s[:, ds.item_seen]).all()


def test_sasrec_ranks_a_case_with_nothing_to_read_by_popularity(data):
    ds, tr = data["ds"], data["tr"]
    vocab = sasrec.Vocab.from_training(tr)
    model = sasrec.SASRec(len(vocab), CAP, SMALL)
    pop = popularity(tr, 0, 1_000)
    unseen, seen = np.flatnonzero(~ds.item_seen), np.flatnonzero(ds.item_seen)
    history = np.array([[unseen[0], unseen[1], -1], [seen[0], unseen[0], -1]], np.int32)
    s = sasrec.scorer(model, vocab, pop, "cpu")(history, np.array([2, 2], np.int32))
    expected = torch.from_numpy(pop.astype(np.float32))
    assert torch.equal(s[0], expected)  # nothing to read: the popularity list (8.4-a)
    assert not torch.equal(s[1], expected)  # one item to read: the model


def test_sasrec_adds_an_offset_to_the_items_it_scores_and_not_to_a_fallback_case(data):
    from gvcr.m2.runs import _sasrec_term_scorer

    ds, tr = data["ds"], data["tr"]
    vocab = sasrec.Vocab.from_training(tr)
    model = sasrec.SASRec(len(vocab), CAP, SMALL)
    pop = popularity(tr, 0, 1_000)
    unseen, seen = np.flatnonzero(~ds.item_seen), np.flatnonzero(ds.item_seen)
    history = np.array(
        [[unseen[0], unseen[1], -1], [seen[0], unseen[0], -1], [seen[1], -1, -1]], np.int32
    )
    lengths = np.array([2, 2, 1], np.int32)
    offset = np.linspace(-3.0, -0.5, ds.n_items)
    plain = sasrec.scorer(model, vocab, pop, "cpu")(history, lengths)
    shifted = _sasrec_term_scorer(model, vocab, pop, "cpu", offset)(history, lengths)
    assert torch.equal(shifted[0], plain[0])  # ranked by popularity: the offset is not for it
    for row in (1, 2):
        expected = plain[row, seen] + torch.from_numpy(offset[seen].astype(np.float32))
        assert torch.equal(shifted[row, seen], expected)
        assert not torch.equal(shifted[row, seen], plain[row, seen])
        assert torch.isneginf(shifted[row, unseen]).all()  # still not listed (8.3-d)
    # With nothing to add, the scores are the scorer's own, bit for bit.
    zero = _sasrec_term_scorer(model, vocab, pop, "cpu", 0.0 * offset)(history, lengths)
    assert torch.equal(zero, plain)
    with pytest.raises(ValueError, match="finite value"):
        _sasrec_term_scorer(model, vocab, pop, "cpu", offset[:-1])
    broken = offset.copy()
    broken[seen[0]] = np.nan
    with pytest.raises(ValueError, match="finite value"):
        _sasrec_term_scorer(model, vocab, pop, "cpu", broken)


def test_a_checkpoint_loads_to_the_cpu_whatever_device_wrote_it(data, tmp_path):
    ds, tr, cfg = data["ds"], data["tr"], data["cfg"]
    path = tmp_path / "one.pt"
    pop = popularity(tr, 0, 1_000)
    one = {**SMALL, "max_epochs": 1}
    sasrec.train(one, cfg["eval"], tr, ds, cases(ds, "valid", CAP), 0, "cpu", path, pop, log=print)
    saved = sasrec.load_checkpoint(path)
    # What torch.set_rng_state needs, and what a GPU run's map_location="cuda" once broke.
    assert saved["rng_cpu"].dtype == torch.uint8 and saved["rng_cpu"].device.type == "cpu"
    torch.set_rng_state(saved["rng_cpu"])
    out = sasrec.train(SMALL, cfg["eval"], tr, ds, cases(ds, "valid", CAP), 0, "cpu", path, pop)
    assert out["resumed_after_epoch"] == 1 and out["epochs"] == 2


def test_a_run_records_which_training_code_trained_which_epochs(data, tmp_path):
    ds, tr, cfg = data["ds"], data["tr"], data["cfg"]
    valid, pop = cases(ds, "valid", CAP), popularity(tr, 0, 1_000)
    path = tmp_path / "run.pt"
    one = {**SMALL, "max_epochs": 1}
    first = sasrec.train(one, cfg["eval"], tr, ds, valid, 0, "cpu", path, pop, log=lambda _: None)
    digest = first["segments"][0]["code_digest"]
    assert first["segments"] == [{"from_epoch": 1, "to_epoch": 1, "code_digest": digest}]
    second = sasrec.train(
        SMALL, cfg["eval"], tr, ds, valid, 0, "cpu", path, pop, log=lambda _: None
    )
    assert [(s["from_epoch"], s["to_epoch"]) for s in second["segments"]] == [(1, 1), (2, 2)]

    # An unfinished checkpoint written by other training code is not resumed.
    other = tmp_path / "other.pt"
    sasrec.train(one, cfg["eval"], tr, ds, valid, 0, "cpu", other, pop, log=lambda _: None)
    saved = sasrec.load_checkpoint(other)
    saved["state"]["segments"][-1]["code_digest"] = "something else"
    torch.save(saved, other)
    with pytest.raises(RuntimeError, match="other training code"):
        sasrec.train(SMALL, cfg["eval"], tr, ds, valid, 0, "cpu", other, pop, log=lambda _: None)


def _with_sasrec_sections(cfg: dict, final_epochs: int) -> dict:
    keep = {k: v for k, v in SMALL.items()}
    return {
        **cfg,
        "popularity": {"days": 0},
        "sasrec_reference": {**keep, "seeds": [0], "gpu": "cpu"},
        "sasrec": {
            **keep,
            "weight_decay": 1e-4,
            "max_epochs": final_epochs,
            "seeds": [0],
            "gpu": "cpu",
        },
    }


def test_the_test_step_scores_finished_checkpoints_and_records_them(data, tmp_path):
    from gvcr.m2.heldout import read_log
    from gvcr.m2.runs import run_sasrec_test, train_sasrec_valid

    cfg = _with_sasrec_sections(data["cfg"], final_epochs=2)
    ckpt = tmp_path / "checkpoints"
    train_sasrec_valid(cfg, "sasrec_reference", 0, "cpu", ckpt)
    short = {**cfg, "sasrec": {**cfg["sasrec"], "max_epochs": 1}}  # stops before the configured 2
    train_sasrec_valid(short, "sasrec", 0, "cpu", ckpt)
    import shutil

    from gvcr.m2.runs import checkpoint_name

    shutil.copy(
        ckpt / checkpoint_name(short, "sasrec", 0), ckpt / checkpoint_name(cfg, "sasrec", 0)
    )
    with pytest.raises(RuntimeError, match="did not finish"):
        run_sasrec_test(cfg, ckpt, allow_heldout=True)
    assert read_log(cfg) == []  # refused before any evaluation
    train_sasrec_valid(cfg, "sasrec", 0, "cpu", ckpt)  # finishes the run
    results = run_sasrec_test(cfg, ckpt, allow_heldout=True)
    assert [r["role"] for r in results] == ["reference", "final"]
    entries = read_log(cfg)
    assert all(e["checkpoints"]["0"]["sha256_16"] for e in entries)


def test_a_finished_checkpoint_from_before_stretches_reports_none(data, tmp_path):
    ds, tr, cfg = data["ds"], data["tr"], data["cfg"]
    valid, pop = cases(ds, "valid", CAP), popularity(tr, 0, 1_000)
    path = tmp_path / "old.pt"
    sasrec.train(SMALL, cfg["eval"], tr, ds, valid, 0, "cpu", path, pop, log=lambda _: None)
    saved = sasrec.load_checkpoint(path)
    del saved["state"]["segments"]  # as written before stretches were recorded
    torch.save(saved, path)
    out = sasrec.train(SMALL, cfg["eval"], tr, ds, valid, 0, "cpu", path, pop, log=lambda _: None)
    assert out["segments"] is None and out["resumed_after_epoch"] == out["epochs"]
    assert out["checkpoint_sha256_16"]


def test_sasrec_selecting_on_the_tenth_reports_all_validation_cases(data, tmp_path, monkeypatch):
    from gvcr.m2 import runs
    from gvcr.m2.harness import Cases, cases, load_dataset
    from gvcr.m2.runs import train_sasrec_valid

    def half(cs, *_):  # the fixture has too few users for a tenth: every other user
        keep = cs.user % 2 == 0
        return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                     cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip

    monkeypatch.setattr(runs, "development_tenth", half)
    cfg = _with_sasrec_sections(data["cfg"], final_epochs=2)
    on_tenth = {**cfg, "eval": {**cfg["eval"], "select_on_tenth": True}}
    out = train_sasrec_valid(on_tenth, "sasrec", 0, "cpu", tmp_path / "ck")
    valid = cases(load_dataset(cfg), "valid", int(cfg["eval"]["history_cap"]))
    assert out["metrics"]["all"]["cases"] == len(valid)
    assert out["selection"]["metrics"]["all"]["cases"] == len(half(valid)) < len(valid)


def _window_world(tmp_path, monkeypatch):
    """A split whose window cuts the training rows, with one validation case that has nothing to
    read, and SASRec's section on it. Checkpoints go where a smoke run keeps them."""
    from gvcr.m2 import baselines

    monkeypatch.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    sequences = synthetic_sequences()
    sequences["U999"] = [  # its first case reads only an item without training rows
        ("N_VALID", 1_950), ("I003", 1_960), ("I004", 1_970), ("I006", 1_980), ("I007", 1_990),
    ]  # fmt: skip
    write_split_files(tmp_path / "data", official_lines(sequences))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=CAP)
    convert(cfg)
    section = {**SMALL, "max_epochs": 6, "patience": 9, "seeds": [0, 1], "gpu": "cpu"}
    ev = {**cfg["eval"], "ks": [1, 3, 5], "select": "ndcg@3"}
    cfg = {**cfg, "eval": ev, "popularity": {"days": 450}, "sasrec": section}
    return cfg, tmp_path / "data" / "checkpoints"


def _half(cs, *_):  # the fixture has too few users for a tenth: every other user
    from gvcr.m2.harness import Cases

    keep = cs.user % 2 == 0
    return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                 cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip


@pytest.mark.parametrize("tenth", [False, True])
def test_sasrec_with_the_window_term_is_recorded_as_a_scoring_by_hand_gives_it(
    tmp_path, monkeypatch, tenth
):
    """8.11-j for SASRec. The window cuts the training rows, so the term moves ranks; one
    validation case has nothing to read and is ranked by popularity. Every number of the record
    is set against a scoring written here."""
    from gvcr.m2 import runs
    from gvcr.m2.harness import error_slices, evaluate
    from gvcr.provenance import file_digest

    cfg, ck = _window_world(tmp_path, monkeypatch)
    monkeypatch.setattr(runs, "development_tenth", _half)
    if tenth:
        cfg = {**cfg, "eval": {**cfg["eval"], "select_on_tenth": True}}
    days, betas, ks, section = 450, [0, 0.01, 0.03, 0.1, 0.3, 1.0], [1, 3, 5], cfg["sasrec"]
    ds = load_dataset(cfg)
    tr, valid = training(ds, CAP), cases(ds, "valid", CAP)
    selected_on = _half(valid) if tenth else valid
    # The term from the rows themselves.
    in_training = ds.period == 0
    in_window = in_training & (ds.ts >= cfg["split"]["valid_start_ms"] - days)
    c_all = np.bincount(ds.item[in_training], minlength=ds.n_items)
    c_window = np.bincount(ds.item[in_window], minlength=ds.n_items)
    assert 0 < in_window.sum() < in_training.sum()
    term = np.log((c_window + 1) / (c_all + 1))
    assert len(set(term[ds.item_seen].round(6))) > 2 and (term[~ds.item_seen] == 0).all()
    pop = runs._popularity(cfg, tr)
    vocab = sasrec.Vocab.from_training(tr)
    nothing_to_read = [
        not ds.item_seen[h[:n]].any() for h, n in zip(valid.history, valid.hist_len, strict=True)
    ]
    assert sum(nothing_to_read) == 1

    def by_hand(weights, beta, cs):
        """(metrics, the breakdown by the target's training rows) of the list at `beta`."""
        model = sasrec.SASRec(len(vocab), CAP, section)
        model.load_state_dict(weights)
        model.eval()

        def fn(history, hist_len):
            seq, lengths = sasrec.encode(history, hist_len, vocab)
            with torch.no_grad():
                h = model(torch.from_numpy(seq), torch.from_numpy(lengths))
                logits = h @ model.item.weight[1:].T
            out = torch.full((len(seq), ds.n_items), -math.inf)
            shift = torch.from_numpy((beta * term[vocab.item_of]).astype(np.float32))
            out[:, vocab.item_of] = logits + shift
            for i in np.flatnonzero((seq == 0).all(1)):  # nothing to read: the popularity list
                out[i] = torch.from_numpy(pop.astype(np.float32))
            return out

        out = evaluate(fn, ds, cs, ks, 4, return_ranks=True)
        rows = error_slices(out.pop("ranks"), ds, cs, ks)["target_training_rows"]
        return out, rows

    def best_state(out):
        return sasrec.load_checkpoint(ck / out["checkpoint"])["state"]["best_state"]

    out = runs.train_sasrec_valid(cfg, "sasrec", 0, "cpu", ck)
    run_record = runs.write_sasrec_valid(cfg, "sasrec", 0, out)
    weights = best_state(out)
    # What chooses: the configured metric over every selection case, and no later period read.
    seen_by_best_beta, loads = [], []
    choose, load = runs.best_beta, runs.load_dataset
    monkeypatch.setattr(runs, "best_beta", lambda *a: seen_by_best_beta.append(a) or choose(*a))
    monkeypatch.setattr(runs, "load_dataset", lambda *a, **k: loads.append((a[1:], k)) or load(*a))
    rec = runs.window_scores(cfg, "sasrec", 0, ck, "cpu", betas=betas)
    assert loads == [((), {})]  # the Dataset without the test period (8.3-i)
    json.dumps(rec)  # the record is plain JSON as it is
    tried = [by_hand(weights, b, selected_on)[0] for b in betas]
    ((got_betas, got_tried, got_metric),) = seen_by_best_beta
    assert got_betas == betas and got_tried == tried and got_metric == "ndcg@3"
    values = [m["all"]["ndcg@3"] for m in tried]
    assert len(set(values)) > 2  # the betas do give different lists
    beta = betas[values.index(max(values))]  # the first of the best
    assert 0 < beta < betas[-1]
    sel = rec["selection"]
    assert sel["on"] == ("tenth" if tenth else "all") and sel["cases"] == len(selected_on)
    assert sel["metric"] == "ndcg@3"
    assert sel["by_beta"] == {f"{float(b):g}": m for b, m in zip(betas, tried, strict=True)}
    assert rec["window"] == {"days": days, "beta": beta, "chosen": True}
    tuned, own = by_hand(weights, beta, valid), by_hand(weights, 0.0, valid)
    assert (rec["metrics"], rec["target_training_rows"]) == tuned
    assert (rec["own"]["metrics"], rec["own"]["target_training_rows"]) == own
    assert own[0] == out["metrics"] and tuned[0] != own[0] and tuned[1] != own[1]
    assert rec["rung"] == "sasrec" and rec["section"] == "sasrec" and rec["seed"] == 0
    assert rec["checkpoint"] == out["checkpoint"]
    assert rec["checkpoint_sha256_16"] == file_digest(ck / out["checkpoint"])
    assert rec["config_hash"] == json.loads(run_record.read_text())["config_hash"]
    # Without a list of betas, the seven of 8.11-j.
    default = runs.window_scores(cfg, "sasrec", 0, ck, "cpu")
    assert list(default["selection"]["by_beta"]) == ["0", "0.25", "0.5", "0.75", "1", "1.5", "2"]

    # Seed 0's record is written once it agrees with the run's; seed 1 then takes its beta.
    with pytest.raises(FileNotFoundError, match="score seed 0 first"):
        runs.seed0_beta(cfg, "sasrec")
    path = runs.write_window_scores(cfg, rec)
    assert path.name == f"sasrec-{rec['config_hash']}-seed0-days{days}.json"
    assert path.parent.name == "window" and json.loads(path.read_text())["own_against_run"] == 0.0
    assert runs.seed0_beta(cfg, "sasrec") == beta
    out1 = runs.train_sasrec_valid(cfg, "sasrec", 1, "cpu", ck)
    runs.write_sasrec_valid(cfg, "sasrec", 1, out1)
    rec1 = runs.window_scores(cfg, "sasrec", 1, ck, "cpu", beta=beta)
    assert "selection" not in rec1 and rec1["seed"] == 1
    assert rec1["window"] == {"days": days, "beta": beta, "chosen": False}
    assert rec1["checkpoint"] == out1["checkpoint"] != out["checkpoint"]
    assert (rec1["metrics"], rec1["target_training_rows"]) == by_hand(best_state(out1), beta, valid)
    assert rec1["own"]["metrics"] == out1["metrics"] != out["metrics"]
    assert runs.write_window_scores(cfg, rec1).name.endswith(f"-seed1-days{days}.json")
    at_another = {**rec1, "window": {**rec1["window"], "beta": betas[-1]}}
    with pytest.raises(ValueError, match="another beta"):
        runs.check_window_scores(cfg, at_another)
    with pytest.raises(ValueError, match="another beta"):  # nor may a later seed choose
        runs.check_window_scores(cfg, {**rec1, "window": {**rec1["window"], "chosen": True}})
    with pytest.raises(ValueError, match="seed 0 chooses"):
        runs.check_window_scores(cfg, {**rec, "window": {**rec["window"], "chosen": False}})

    # Who is given a beta, and which.
    with pytest.raises(ValueError, match="pass beta"):
        runs.window_scores(cfg, "sasrec", 1, ck, "cpu", betas=betas)
    with pytest.raises(ValueError, match="none is given"):
        runs.window_scores(cfg, "sasrec", 0, ck, "cpu", betas=betas, beta=0.3)
    for bad in (-0.5, math.nan):
        with pytest.raises(ValueError, match="not negative"):
            runs.window_scores(cfg, "sasrec", 1, ck, "cpu", beta=bad)
    for bad in ([0.5, 1.0], [0, 1.0, 1.0], [0, 2.0, 1.0], []):
        with pytest.raises(ValueError, match="start at 0 and rise"):
            runs.window_scores(cfg, "sasrec", 0, ck, "cpu", betas=bad)

    # A run that has not finished is not scored: its kept model may still change.
    longer = {**cfg, "sasrec": {**section, "max_epochs": 7}}
    import shutil

    shutil.copy(ck / out["checkpoint"], ck / runs.checkpoint_name(longer, "sasrec", 0))
    with pytest.raises(RuntimeError, match="did not finish"):
        runs.window_scores(longer, "sasrec", 0, ck, "cpu", betas=betas)


@pytest.mark.parametrize("part", ["all", "seen", "unseen"])
@pytest.mark.parametrize("key", ["cases", "recall@1", "ndcg@5"])
def test_a_list_at_beta_0_that_is_not_the_runs_is_refused(tmp_path, monkeypatch, part, key):
    """What `check_window_scores` holds a record to, one fault at a time."""
    from gvcr.m2 import runs

    cfg, ck = _window_world(tmp_path, monkeypatch)
    out = runs.train_sasrec_valid(cfg, "sasrec", 0, "cpu", ck)
    rec = runs.window_scores(cfg, "sasrec", 0, ck, "cpu")
    with pytest.raises(FileNotFoundError, match="write the run's first"):
        runs.write_window_scores(cfg, rec)  # the run has no record yet
    run_record = runs.write_sasrec_valid(cfg, "sasrec", 0, out)
    assert runs.check_window_scores(cfg, rec) == 0.0

    def changed(by):
        other = json.loads(json.dumps(rec))
        other["own"]["metrics"][part][key] += by
        return other

    assert runs.check_window_scores(cfg, changed(5e-6)) == pytest.approx(5e-6, rel=1e-3)
    for by in (2e-5, -2e-5):
        with pytest.raises(ValueError, match=f"differs from the run's record in {part} {key}"):
            runs.check_window_scores(cfg, changed(by))
    with pytest.raises(ValueError, match="differs from the run's record"):
        runs.check_window_scores(cfg, changed(math.nan))  # a number on one side only
    missing = json.loads(json.dumps(rec))
    del missing["own"]["metrics"][part][key]
    with pytest.raises(ValueError, match="other metrics"):
        runs.check_window_scores(cfg, missing)
    with pytest.raises(RuntimeError, match="not the checkpoint its run recorded"):
        runs.check_window_scores(cfg, {**rec, "checkpoint_sha256_16": "0" * 16})
    with pytest.raises(ValueError, match="not a record of this configuration"):
        runs.check_window_scores({**cfg, "sasrec": {**cfg["sasrec"], "lr": 0.5}}, rec)
    assert not (tmp_path / "results" / "window").exists()  # nothing refused was written
    path = runs.write_window_scores(cfg, changed(5e-6))
    assert json.loads(path.read_text())["own_against_run"] == pytest.approx(5e-6, rel=1e-3)
    assert run_record.exists()


class _FakeSlicesModal:
    """`gvcr.m2.modal_app.slices_valid`, run here on the CPU, from the configuration, the
    overrides and the window's settings it is sent."""

    def __init__(self, base, ck, monkeypatch):
        import contextlib

        from gvcr.config import _merge
        from gvcr.m2 import launch, modal_app, runs

        self.sent = []
        fake = self

        def load(config, smoke=False, overrides=None):
            return _merge(base, overrides or {})

        class Function:
            def remote(self, config, overrides, section, seed, beta=None, beams=None):
                fake.sent.append((config, overrides, section, seed, beta, beams))
                fn = {"sasrec": runs.sasrec_slices, "genret": runs.genret_slices,
                      "content": runs.content_slices}[runs.family(section)]  # fmt: skip
                term = {k: v for k, v in (("beta", beta), ("beams", beams)) if v is not None}
                return fn(load(config, overrides=overrides), section, seed, ck, "cpu", **term)

        class App:
            def run(self, **_):
                return contextlib.nullcontext()

        monkeypatch.setattr(modal_app, "slices_valid", Function())
        monkeypatch.setattr(modal_app, "app", App())
        monkeypatch.setattr(launch, "load_config", load)
        monkeypatch.setattr(launch, "clean_state", lambda: {"commit": "fedcba9", "dirty": False})


def test_sasrec_is_analysed_at_the_list_it_reports_or_the_analysis_is_not_recorded(
    tmp_path, monkeypatch
):
    """8.3-e for a list with the window's term (8.11-j): the breakdown of the list at the weight
    seed 0 chose, set against a scoring written here, and written only when it repeats the
    seed's own record of that list."""
    from gvcr.m2 import launch, runs
    from gvcr.m2.harness import error_slices, evaluate

    cfg, ck = _window_world(tmp_path, monkeypatch)
    days, betas, ks, section = 450, [0, 0.01, 0.03, 0.1, 0.3, 1.0], [1, 3, 5], cfg["sasrec"]
    ds = load_dataset(cfg)
    tr, valid = training(ds, CAP), cases(ds, "valid", CAP)
    in_training = ds.period == 0
    in_window = in_training & (ds.ts >= cfg["split"]["valid_start_ms"] - days)
    c_all = np.bincount(ds.item[in_training], minlength=ds.n_items)
    c_window = np.bincount(ds.item[in_window], minlength=ds.n_items)
    term = np.log((c_window + 1) / (c_all + 1))
    pop, vocab = runs._popularity(cfg, tr), sasrec.Vocab.from_training(tr)

    def by_hand(out, beta):
        """(the breakdown, the metrics) of a kept model's list at `beta`, scored here."""
        model = sasrec.SASRec(len(vocab), CAP, section)
        model.load_state_dict(sasrec.load_checkpoint(ck / out["checkpoint"])["state"]["best_state"])
        model.eval()

        def fn(history, hist_len):
            seq, lengths = sasrec.encode(history, hist_len, vocab)
            with torch.no_grad():
                h = model(torch.from_numpy(seq), torch.from_numpy(lengths))
                logits = h @ model.item.weight[1:].T
            scores = torch.full((len(seq), ds.n_items), -math.inf)
            shift = torch.from_numpy((beta * term[vocab.item_of]).astype(np.float32))
            scores[:, vocab.item_of] = logits + shift
            for i in np.flatnonzero((seq == 0).all(1)):  # nothing to read: the popularity list
                scores[i] = torch.from_numpy(pop.astype(np.float32))
            return scores

        scored = evaluate(fn, ds, valid, ks, 4, return_ranks=True)
        return error_slices(scored.pop("ranks"), ds, valid, ks), scored

    outs = {}
    for seed in (0, 1):
        outs[seed] = runs.train_sasrec_valid(cfg, "sasrec", seed, "cpu", ck)
        runs.write_sasrec_valid(cfg, "sasrec", seed, outs[seed])
    rec = runs.window_scores(cfg, "sasrec", 0, ck, "cpu", betas=betas)
    beta, key = rec["window"]["beta"], rec["config_hash"]
    assert 0 < beta < betas[-1]
    folder = tmp_path / "results" / "slices"

    # The run's own list, as before: the analysis writes it itself, under the run's name.
    own = runs.sasrec_slices(cfg, "sasrec", 0, ck, "cpu")
    assert "window" not in own and own["metrics"] == outs[0]["metrics"]
    assert own["slices"] == by_hand(outs[0], 0.0)[0]
    assert [p.name for p in folder.iterdir()] == [f"sasrec-{key}-seed0.json"]

    # The list it reports: returned, and written only once it is held to the seed's record.
    at = runs.sasrec_slices(cfg, "sasrec", 0, ck, "cpu", beta=beta)
    assert at["window"] == {"days": days, "beta": beta}
    assert (at["slices"], at["metrics"]) == by_hand(outs[0], beta)
    assert at["metrics"] == rec["metrics"] != own["metrics"]
    assert at["slices"]["target_training_rows"] == rec["target_training_rows"]
    assert at["slices"] != own["slices"]
    assert len(list(folder.iterdir())) == 1  # nothing written yet
    with pytest.raises(FileNotFoundError, match="no record of its list with the term"):
        runs.write_window_slices(cfg, at)
    runs.write_window_scores(cfg, rec)
    path = runs.write_window_slices(cfg, at)
    assert path == folder / f"sasrec-{key}-seed0-days{days}.json"
    assert json.loads(path.read_text())["against_window_record"] == 0.0
    kept = json.loads((folder / f"sasrec-{key}-seed0.json").read_text())
    assert kept["metrics"] == own["metrics"]  # the run's own analysis is still its own

    # What it is held to, one fault at a time.
    for other, why in (
        ({**at, "window": {**at["window"], "beta": betas[-1]}}, "analysed at beta"),
        ({**at, "window": {**at["window"], "days": 30}}, "analysed at days"),
        ({**at, "window": {**at["window"], "beams": 9}}, "analysed at beams"),
        ({k: v for k, v in at.items() if k != "window"}, "the run's own list"),
    ):
        with pytest.raises(ValueError, match=why):
            runs.check_window_slices(cfg, other)
    with pytest.raises(RuntimeError, match="not the checkpoint that was scored"):
        runs.check_window_slices(cfg, {**at, "checkpoint_sha256_16": "0" * 16})
    moved = json.loads(json.dumps(at))
    moved["metrics"]["seen"]["ndcg@3"] += 2e-5
    with pytest.raises(ValueError, match="differs from its record with the term in seen ndcg@3"):
        runs.check_window_slices(cfg, moved)
    moved["metrics"]["seen"]["ndcg@3"] -= 1.5e-5  # within what another GPU can move
    assert runs.check_window_slices(cfg, moved) == pytest.approx(5e-6, rel=1e-3)
    with pytest.raises(ValueError, match="not an analysis of this configuration"):
        runs.check_window_slices({**cfg, "sasrec": {**section, "lr": 0.5}}, at)
    elsewhere = runs.sasrec_slices(cfg, "sasrec", 0, ck, "cpu", beta=betas[-1])
    assert elsewhere["metrics"] != at["metrics"]
    with pytest.raises(ValueError, match="analysed at beta"):  # a list nobody reported
        runs.write_window_slices(cfg, elsewhere)

    # The launch reads the weight from seed 0's record, for every seed, and sends it; a seed
    # whose list with the term has no record is refused before anything is sent.
    fake = _FakeSlicesModal(cfg, ck, monkeypatch)
    state = {"commit": "fedcba9", "dirty": False}
    path.unlink()
    assert launch.slices_remote("x", "sasrec", 0, window=True) == path
    assert fake.sent == [("x", {"_git": state}, "sasrec", 0, beta, None)]
    assert json.loads(path.read_text())["commit"] == "fedcba9"
    with pytest.raises(FileNotFoundError, match="no record of seed 1's list with the term"):
        launch.slices_remote("x", "sasrec", 1, window=True)
    with pytest.raises(ValueError, match="reads its prior"):
        launch.slices_remote("x", "content", 0, window=True)
    assert len(fake.sent) == 1
    rec1 = runs.window_scores(cfg, "sasrec", 1, ck, "cpu", beta=beta)
    runs.write_window_scores(cfg, rec1)
    later = launch.slices_remote("x", "sasrec", 1, window=True)
    assert later.name == f"sasrec-{key}-seed1-days{days}.json"
    assert fake.sent[-1][3:] == (1, beta, None)
    assert json.loads(later.read_text())["metrics"] == rec1["metrics"] != rec["metrics"]
    # Without it, the run's own list under the run's name, as before.
    plain = launch.slices_remote("x", "sasrec", 0)
    assert plain == folder / f"sasrec-{key}-seed0.json" and fake.sent[-1][3:] == (0, None, None)
    assert json.loads(plain.read_text())["metrics"] == own["metrics"]
    # On the stand-in the same analysis runs here, and nothing is sent.
    path.unlink()
    assert launch.slices_remote("x", "sasrec", 0, smoke=True, window=True) == path
    assert json.loads(path.read_text())["metrics"] == rec["metrics"] and len(fake.sent) == 3


class _FakeWindowModal:
    """`gvcr.m2.modal_app.window_valid`, run here on the CPU: a spawned call scores as the
    container would, from the configuration and the overrides it is sent."""

    def __init__(self, base, ck, monkeypatch):
        import contextlib

        from gvcr.config import _merge
        from gvcr.m2 import launch, modal_app, runs

        self.spawned = []
        fake = self

        def load(config, smoke=False, overrides=None):
            return _merge(base, overrides or {})

        class Call:
            def __init__(self, args):
                self.args = args

            def get(self):
                config, overrides, section, seed, beta, beam_widths, beams, apart = self.args
                return runs.window_scores(load(config, overrides=overrides), section, seed, ck,
                                          "cpu", beta=beta, beam_widths=beam_widths,
                                          beams=beams, not_apart=apart)  # fmt: skip

        class Function:
            def spawn(self, *args):
                fake.spawned.append(args)
                return Call(args)

        class App:
            def run(self, **_):
                return contextlib.nullcontext()

        monkeypatch.setattr(modal_app, "window_valid", Function())
        monkeypatch.setattr(modal_app, "app", App())
        monkeypatch.setattr(launch, "load_config", load)
        monkeypatch.setattr(launch, "clean_state", lambda: {"commit": "fedcba9", "dirty": False})


def test_the_window_launch_sends_each_variant_and_collects_what_it_can(tmp_path, monkeypatch):
    from gvcr.m2 import launch, runs

    cfg, ck = _window_world(tmp_path, monkeypatch)
    wide = {"hidden": 16, "inner": 32}
    variants = [{}, wide]
    cfgs = [cfg, {**cfg, "sasrec": {**cfg["sasrec"], **wide}}]
    fake = _FakeWindowModal(cfg, ck, monkeypatch)
    # A variant whose run has no record here is refused before anything is launched.
    for c in cfgs[:1]:
        runs.write_sasrec_valid(c, "sasrec", 0, runs.train_sasrec_valid(c, "sasrec", 0, "cpu", ck))
    with pytest.raises(FileNotFoundError, match="its run comes first"):
        launch.window_remote("x", "sasrec", variants)
    assert fake.spawned == []
    out = runs.train_sasrec_valid(cfgs[1], "sasrec", 0, "cpu", ck)
    wide_run = runs.write_sasrec_valid(cfgs[1], "sasrec", 0, out)
    paths = launch.window_remote("x", "sasrec", variants)
    state = {"commit": "fedcba9", "dirty": False}
    assert fake.spawned == [  # no beta is sent to seed 0, and SASRec has no beam
        ("x", {"_git": state}, "sasrec", 0, None, None, None, runs.NOT_APART),
        ("x", {"_git": state, "sasrec": wide}, "sasrec", 0, None, None, None, runs.NOT_APART),
    ]
    records = [json.loads(p.read_text()) for p in paths]
    assert [r["config_hash"] for r in records] == [runs.rung_config(c, "sasrec")[0] for c in cfgs]
    assert records[0]["config_hash"] != records[1]["config_hash"]
    assert all(r["commit"] == "fedcba9" and r["own_against_run"] == 0.0 for r in records)
    assert all(list(r["selection"]["by_beta"]) == ["0", "0.25", "0.5", "0.75", "1", "1.5", "2"]
               for r in records)  # fmt: skip
    # Another seed is sent the beta its own configuration's seed 0 chose.
    with pytest.raises(FileNotFoundError, match="its run comes first"):
        launch.window_remote("x", "sasrec", variants, seed=1)
    for c in cfgs:
        runs.write_sasrec_valid(c, "sasrec", 1, runs.train_sasrec_valid(c, "sasrec", 1, "cpu", ck))
    kept = [0.25, 1.5]  # two betas that differ, as two configurations' seed 0 may choose
    for p, r, b in zip(paths, records, kept, strict=True):
        p.write_text(json.dumps({**r, "window": {**r["window"], "beta": b}}))
    later = launch.window_remote("x", "sasrec", variants, seed=1)
    assert [args[3:7] for args in fake.spawned[2:]] == [
        (1, 0.25, None, None),
        (1, 1.5, None, None),
    ]
    # What is asked about the beam is refused here, before anything is sent.
    with pytest.raises(ValueError, match="its seed 0 chose"):
        launch.window_remote("x", "sasrec", variants, seed=1, beam_widths=[5, 10])
    with pytest.raises(ValueError, match="SASRec has none"):
        launch.window_remote("x", "sasrec", variants, beam_widths=[5, 10])
    assert len(fake.spawned) == 4
    assert [json.loads(p.read_text())["window"]["beta"] for p in later] == kept
    assert all(p.name.endswith("-seed1-days450.json") for p in later)
    # While seed 1's record follows the beta in seed 0's, seed 0 is not recorded at another.
    kept_first = paths[0].read_text()
    with pytest.raises(RuntimeError, match="1 of 1 scorings failed.*follows another beta"):
        launch.window_remote("x", "sasrec", [{}])
    assert paths[0].read_text() == kept_first
    later[0].unlink()
    # A record that is refused does not stop the others from being collected.
    record = json.loads(wide_run.read_text())
    record["metrics"]["all"]["ndcg@3"] += 0.01
    wide_run.write_text(json.dumps(record))
    paths[0].unlink()
    with pytest.raises(RuntimeError, match="1 of 2 scorings failed.*differs from the run"):
        launch.window_remote("x", "sasrec", [wide, {}])
    assert paths[0].exists()
    # On the stand-in the same job runs here, from the checkpoints its smoke runs left.
    paths[0].unlink()
    assert launch.window_remote("x", "sasrec", [{}], smoke=True) == [paths[0]]
    paths[0].write_text(json.dumps({**records[0], "window": {**records[0]["window"], "beta": 2.0}}))
    assert launch.window_remote("x", "sasrec", [{}], seed=1, smoke=True) == [later[0]]
    again = json.loads(later[0].read_text())
    assert again["seed"] == 1 and again["window"] == {"days": 450, "beta": 2.0, "chosen": False}
    assert len(fake.spawned) == 7


@pytest.mark.parametrize(
    ("script", "flags"),
    [
        ("scripts/m2_sasrec.py", ["--seeds", "1"]),
        ("scripts/m2_sasrec.py", ["--beta", "0.5"]),
        ("scripts/m2_genret.py", ["--stage", "a"]),
        ("scripts/m2_genret.py", ["--gpu", "L4"]),
    ],
)
def test_the_window_command_refuses_a_flag_it_does_not_read(script, flags):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, str(root / script), "window", *flags], cwd=root, capture_output=True,
        text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 2
    assert "does not read" in done.stderr or "unrecognized arguments" in done.stderr


def test_the_covisitation_scorer_leaves_the_deterministic_setting_as_it_was():
    import torch

    from gvcr.m2.baselines import Neighbours

    nb = Neighbours(np.array([0, 1, 1]), np.array([1], np.int32), np.array([2.0]))
    score = covisitation_scorer(nb, 0.5, np.array([1.0, 0.0]))
    before = torch.are_deterministic_algorithms_enabled()
    out = score(np.array([[0]], np.int32), np.array([1], np.int32))
    assert torch.are_deterministic_algorithms_enabled() == before
    assert out.tolist() == [[-0.5, 2.0]]  # item 1 from item 0's neighbours; item 0 by the fill


def test_a_baseline_scored_on_the_tenth_is_recorded_apart(data, monkeypatch):
    from gvcr.m2 import runs
    from gvcr.m2.harness import Cases, cases, load_dataset

    def half(cs, *_):  # the fixture has too few users for a tenth: every other user
        keep = cs.user % 2 == 0
        return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                     cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip

    monkeypatch.setattr(runs, "development_tenth", half)
    cfg = _with_sasrec_sections(data["cfg"], final_epochs=1)
    valid = cases(load_dataset(cfg), "valid", int(cfg["eval"]["history_cap"]))
    payload = runs.baseline_valid_payload(cfg, "popularity", on_tenth=True)
    assert payload["cases_scored"] == "tenth"
    assert payload["metrics"]["all"]["cases"] == len(half(valid)) < len(valid)
    full = runs.run_baseline_valid(cfg, "popularity")
    tenth = runs._write_valid(cfg, "popularity", payload, tag="tenth")
    assert tenth.name == full.name.replace(".json", "-tenth.json") and full.exists()


def test_a_grid_with_several_stages_needs_its_stage_named():
    from gvcr.config import load_config
    from gvcr.m2.runs import grid_overrides

    cfg = load_config("configs/m2.toml")
    with pytest.raises(ValueError, match="name the stage"):
        grid_overrides(cfg, "covisit")
    assert len(grid_overrides(cfg, "covisit", "stage2")) == 24
    assert len(grid_overrides(cfg, "popularity")) == 4


def test_runs_are_not_launched_from_a_dirty_tree(monkeypatch):
    from gvcr.m2 import launch

    monkeypatch.setattr(launch, "git_state", lambda: {"commit": "abc1234", "dirty": True})
    with pytest.raises(RuntimeError, match="commit the code"):
        launch.clean_state()
    monkeypatch.setattr(launch, "git_state", lambda: {"commit": "abc1234", "dirty": False})
    assert launch.clean_state() == {"commit": "abc1234", "dirty": False}


def test_text_neighbours_rank_by_cosine_with_the_last_history_item():
    from gvcr.m2.baselines import text_neighbours_scorer

    text = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0], [0.9, 0.1]], dtype=np.float32)
    score = text_neighbours_scorer(text)
    history = np.array([[1, 0, -1], [2, -1, -1]], dtype=np.int32)  # last items: 0 and 2
    out = score(history, np.array([2, 1], dtype=np.int32)).numpy()
    assert out[0].argsort()[::-1].tolist() == [0, 3, 2, 1]  # item 0 itself, then its neighbours
    assert out[0, 0] == pytest.approx(1.0) and out[1, 2] == pytest.approx(1.0)
    assert out[1, 0] == pytest.approx(out[1, 1])  # the diagonal vector is as near to both axes


def test_the_text_neighbour_reference_is_scored_on_validation_and_is_no_rung_of_a_test_table(
    data, monkeypatch
):
    """The untrained list is a reference line (8.10, 8.11-f): scored on validation everywhere,
    and never evaluated on a test period as a rung. As a reference line it is read only where
    8.3-i allows the extra reads, which Video_Games' closed test period is not."""
    from gvcr.m2 import heldout, runs
    from gvcr.m2.data import M2Paths
    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import check_allowed, read_log
    from gvcr.m2.text import embeddings_path

    cfg = data["cfg"]
    n_items = load_dataset(cfg).n_items
    vectors = np.random.default_rng(0).standard_normal((n_items, 4)).astype(np.float32)
    np.save(embeddings_path(M2Paths.from_config(cfg)), vectors)
    record = json.loads(runs.run_baseline_valid(cfg, "text_neighbours", slices=True).read_text())
    assert record["rung"] == "text_neighbours" and "slices" in record
    assert record["config"]["encoder"] and "popularity" not in record["config"]
    with pytest.raises(ValueError, match="evaluated as a reference line"):
        runs.run_baseline_test(cfg, "text_neighbours", allow_heldout=True)
    assert cfg["data"]["category"] == "Video_Games" and "Video_Games" not in heldout.EXTRA_READS
    every = {**cfg, "popularity": {"days": 0}, "covisit": {}, "sasrec": {}, "content": {},
             "genret": {}}  # fmt: skip
    assert "text_neighbours" not in runs.final_test_plan(every)
    with pytest.raises(HeldoutAccessError, match="no reference_line evaluation on Video_Games"):
        check_allowed(cfg, "text_neighbours", "reference_line", "0" * 10)
    with pytest.raises(HeldoutAccessError, match="no without_term evaluation on Video_Games"):
        check_allowed(cfg, "sasrec", "without_term", "0" * 10)
    assert read_log(cfg) == []
    # Where the extra reads are allowed: the line is planned, and the roles keep to their kinds.
    monkeypatch.setattr(heldout, "EXTRA_READS", {"Video_Games"})
    plan = runs.final_test_plan(every)
    assert list(plan)[-1] == "text_neighbours"
    assert plan["text_neighbours"] == record["config_hash"]
    check_allowed(cfg, "text_neighbours", "reference_line", "0" * 10)
    check_allowed(cfg, "generative", "without_term", "0" * 10)
    for rung, role, why in (
        ("sasrec", "reference_line", "evaluated as a reference line"),
        ("text_neighbours", "without_term", "evaluated as a reference line"),
        ("popularity", "without_term", "only a trained rung has a list without its term"),
        ("covisit", "without_term", "only a trained rung has a list without its term"),
        ("retriever", "final", "rung must be one of"),
    ):
        with pytest.raises(ValueError, match=why):
            check_allowed(cfg, rung, role, "0" * 10)
