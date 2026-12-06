"""The evaluation harness of milestone 2 (docs/design.md, 8.3)."""

import math
import random

import numpy as np
import polars as pl
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2.data import M2Paths, convert
from gvcr.m2.harness import (
    HeldoutAccessError,
    case_counts,
    cases,
    catalogue,
    check_layout,
    evaluate,
    load_dataset,
    metrics,
    random_line,
    rank_cases,
    target_ranks,
    training,
)

CAP = 3


@pytest.fixture
def setup(tmp_path):
    seqs = synthetic_sequences()
    write_split_files(tmp_path / "data", official_lines(seqs))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=CAP)
    convert(cfg)
    paths = M2Paths.from_config(cfg)
    items = pl.read_parquet(paths.items)
    users = pl.read_parquet(paths.users)
    index = dict(zip(items["parent_asin"], items["item"], strict=True))
    return {"cfg": cfg, "ds": load_dataset(cfg), "seqs": seqs, "index": index, "users": users}


def _expected_cases(seqs, index, period_codes, cap, valid_start=1_000, test_start=2_000):
    """Brute force from the sequences: (user_id, ts, target, history) for every row of the
    periods with a non-empty history."""
    out = []
    for user_id in sorted(seqs):
        rows = seqs[user_id]
        for p, (asin, ts) in enumerate(rows):
            period = 2 if ts >= test_start else 1 if ts >= valid_start else 0
            if period in period_codes and p >= 1:
                history = [index[a] for a, _ in rows[max(0, p - cap) : p]]
                out.append((user_id, ts, index[asin], history))
    return out


def _as_tuples(cs, users):
    user_ids = users["user_id"].to_list()
    return [
        (user_ids[u], int(t), int(y), [int(i) for i in h[:n]])
        for u, t, y, h, n in zip(cs.user, cs.ts, cs.target, cs.history, cs.hist_len, strict=True)
    ]


@pytest.mark.parametrize("period, code", [("train", 0), ("valid", 1)])
def test_cases_hold_the_last_items_before_the_case(setup, period, code):
    cs = cases(setup["ds"], period, CAP)
    assert _as_tuples(cs, setup["users"]) == _expected_cases(
        setup["seqs"], setup["index"], {code}, CAP
    )
    # Padding after the history; the full length is the position.
    for h, n, full in zip(cs.history, cs.hist_len, cs.full_len, strict=True):
        assert (h[n:] == -1).all() and (h[:n] >= 0).all()
        assert n == min(full, CAP)


def test_test_cases_need_the_flag(setup):
    with pytest.raises(HeldoutAccessError):
        cases(setup["ds"], "test", CAP)
    cs = cases(setup["ds"], "test", CAP, allow_heldout=True)
    assert _as_tuples(cs, setup["users"]) == _expected_cases(
        setup["seqs"], setup["index"], {2}, CAP
    )


def test_training_holds_every_training_row_and_the_examples(setup):
    ds = setup["ds"]
    tr = training(ds, CAP)
    n_train = sum(t < 1_000 for rows in setup["seqs"].values() for _, t in rows)
    assert len(tr.item) == n_train and (tr.pos == 0).sum() > 0  # empty-history rows included
    assert len(tr.examples) == (tr.pos >= 1).sum()
    assert tr.n_items == ds.n_items


def test_catalogue_and_seen_items(setup):
    ds, index = setup["ds"], setup["index"]
    valid, test = catalogue(ds, "valid"), catalogue(ds, "test")
    assert test.all()
    assert not valid[index["N_TEST"]] and valid[index["N_VALID"]]
    assert valid.sum() == ds.n_items - 1
    assert not ds.item_seen[index["N_TEST"]] and not ds.item_seen[index["N_VALID"]]
    assert ds.item_seen.sum() == ds.n_items - 2


def test_layout_check_refuses_gaps_and_disorder():
    check_layout(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 0, 1, 2]))
    with pytest.raises(ValueError):
        check_layout(np.array([0, 0, 1, 1]), np.array([0, 2, 0, 1]))  # gap
    with pytest.raises(ValueError):
        check_layout(np.array([1, 1, 0, 0]), np.array([0, 1, 0, 1]))  # users out of order


def _brute_rank(scores, target, in_catalogue):
    """Position of the target after a stable sort of the catalogue's items by falling score."""
    items = [j for j in range(len(scores)) if in_catalogue[j]]
    order = sorted(items, key=lambda j: (-scores[j], j))
    return order.index(target) + 1


def test_target_ranks_match_a_sort_with_ties_broken_by_index():
    rng = random.Random(7)
    n_items, n_cases = 30, 200
    scores = [
        [float(rng.choice([0, 1, 2, 3, -math.inf])) for _ in range(n_items)] for _ in range(n_cases)
    ]
    in_catalogue = [rng.random() < 0.8 for _ in range(n_items)]
    targets = [rng.choice([j for j in range(n_items) if in_catalogue[j]]) for _ in range(n_cases)]
    got = target_ranks(
        torch.tensor(scores), torch.tensor(targets), torch.tensor(in_catalogue)
    ).tolist()
    assert got == [_brute_rank(s, t, in_catalogue) for s, t in zip(scores, targets, strict=True)]


def test_target_ranks_refuse_bad_input():
    mask = torch.tensor([True, True, False])
    with pytest.raises(ValueError, match="NaN"):
        target_ranks(torch.tensor([[0.0, math.nan, 0.0]]), torch.tensor([0]), mask)
    with pytest.raises(ValueError, match="NaN"):
        target_ranks(torch.tensor([[0.0, math.inf, 0.0]]), torch.tensor([0]), mask)
    with pytest.raises(ValueError, match="outside"):
        target_ranks(torch.tensor([[0.0, 1.0, 2.0]]), torch.tensor([2]), mask)
    with pytest.raises(ValueError, match="items"):
        target_ranks(torch.tensor([[0.0, 1.0]]), torch.tensor([0]), mask)


def test_metrics_by_hand():
    ranks = np.array([1, 2, 3, 60, 4])
    seen = np.array([True, True, False, False, True])
    m = metrics(ranks, seen, [1, 3])
    assert m["all"]["recall@1"] == pytest.approx(1 / 5)
    assert m["all"]["recall@3"] == pytest.approx(3 / 5)
    assert m["all"]["ndcg@3"] == pytest.approx((1 + 1 / math.log2(3) + 1 / math.log2(4)) / 5)
    assert m["seen"]["cases"] == 3 and m["seen"]["recall@3"] == pytest.approx(2 / 3)
    assert m["unseen"]["recall@3"] == pytest.approx(1 / 2)
    assert m["unseen_share"] == pytest.approx(2 / 5)


def test_random_line_matches_a_simulation_and_the_design():
    n_unseen, k = 7, 3
    line = random_line(n_unseen, 0.5, [k])
    rng = np.random.default_rng(0)
    draws = np.array([rng.permutation(n_unseen)[:k] for _ in range(100_000)])
    hit = (draws == 0).any(1)
    rank = np.where(hit, (draws == 0).argmax(1) + 1, 0)
    assert line["unseen"][f"recall@{k}"] == pytest.approx(hit.mean(), abs=0.005)
    ndcg = np.where(hit, 1 / np.log2(1 + np.maximum(rank, 1)), 0).mean()
    assert line["unseen"][f"ndcg@{k}"] == pytest.approx(ndcg, abs=0.005)
    assert line["all"][f"recall@{k}"] == pytest.approx(0.5 * k / n_unseen)
    # docs/design.md, 8.3-d: Video_Games' test cases, 2,636 unseen items.
    vg = random_line(2_636, 0.603, [10, 50])["unseen"]
    assert round(vg["recall@10"], 4) == 0.0038
    assert round(vg["recall@50"], 4) == 0.0190
    assert round(vg["ndcg@50"], 4) == 0.0049


def test_constant_scores_rank_by_index_and_chunks_do_not_matter(setup):
    ds = setup["ds"]
    cs = cases(ds, "valid", CAP)
    in_cat = catalogue(ds, "valid")

    def flat(history, hist_len):
        return np.zeros((len(history), ds.n_items), dtype=np.float32)

    ranks = rank_cases(flat, cs, in_cat, chunk=2)
    # All scores equal: the rank is 1 + the catalogue items with a smaller index.
    expected = [1 + int(in_cat[:t].sum()) for t in cs.target]
    assert ranks.tolist() == expected
    assert rank_cases(flat, cs, in_cat, chunk=1000).tolist() == expected


def test_evaluate_reports_groups_and_the_random_line(setup):
    ds = setup["ds"]
    cs = cases(ds, "valid", CAP)

    def oracle_free(history, hist_len):  # scores the most recent history item highest
        s = np.zeros((len(history), ds.n_items), dtype=np.float32)
        s[np.arange(len(history)), history[np.arange(len(history)), hist_len - 1]] = 1.0
        return s

    out = evaluate(oracle_free, ds, cs, [1, 3], chunk=3)
    assert out["all"]["cases"] == len(cs)
    assert out["seen"]["cases"] + out["unseen"]["cases"] == len(cs)
    assert out["catalogue_items"] == ds.n_items - 1
    assert out["random_line"]["unseen_items"] == 1  # N_VALID


def test_case_counts(setup):
    ds, seqs = setup["ds"], setup["seqs"]
    counts = case_counts(ds, CAP)
    rows = {p: 0 for p in ("train", "valid", "test")}
    for user_rows in seqs.values():
        for _, ts in user_rows:
            rows["test" if ts >= 2_000 else "valid" if ts >= 1_000 else "train"] += 1
    for period, n in rows.items():
        block = counts["periods"][period]
        assert block["rows"] == n
        assert block["cases"] + block["dropped_empty_history"] == n
    # Every user has one pair of rows with the same timestamp (positions 1 and 2).
    same = sum(1 for user_rows in seqs.values() if user_rows[1][1] == user_rows[2][1])
    assert sum(b["same_timestamp_in_history"] for b in counts["periods"].values()) == same
    cut = sum(1 for user_rows in seqs.values() for p in range(len(user_rows)) if p > CAP)
    assert sum(b["cut_by_cap"] for b in counts["periods"].values()) == cut
    assert counts["items"]["without_training_row"] == 2
    assert counts["items"]["valid_catalogue_without_training_row"] == 1
