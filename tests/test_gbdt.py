"""Candidates, targets and the re-ranker on synthetic data."""

import importlib.util

import polars as pl
import pytest
from test_covisit_rules import synthetic_events

from gvcr.candidates import CandidateParams, attach_targets, build_candidates, candidate_recall
from gvcr.covisit import SPECS, build_matrix
from gvcr.metrics import recall_at_k
from gvcr.rules import RuleParams, covisit_predictions, popular


def lightgbm_loads() -> bool:
    if importlib.util.find_spec("lightgbm") is None:
        return False
    try:
        import lightgbm  # noqa: F401
    except OSError:  # macOS without libomp
        return False
    return True


@pytest.fixture(scope="module")
def setup():
    train = synthetic_events(seed=11, n_sessions=1500, n_items=80, max_len=40)
    history = synthetic_events(seed=12, n_sessions=600, n_items=80, max_len=30).with_columns(
        pl.col("session") + 100_000
    )
    allowed = pl.concat([train, history])
    matrices = {name: build_matrix(allowed, spec) for name, spec in SPECS.items()}
    pad_c, pad_o = popular(history, 0), popular(history, 2)
    cp = CandidateParams(n_candidates=30, n_covisit=25)
    cands = build_candidates(
        history, matrices, allowed.lazy(), history, pad_c, pad_o, RuleParams(), cp
    )
    # Labels: a later click and the buys of a disjoint synthetic future.
    future = synthetic_events(seed=13, n_sessions=600, n_items=80, max_len=6).with_columns(
        pl.col("session") + 100_000
    )
    first_click = (
        future.filter(pl.col("type") == 0)
        .sort("session", "pos")
        .group_by("session")
        .agg(clicks=pl.col("aid").first())
    )
    sets = {
        t: future.filter(pl.col("type") == c)
        .group_by("session")
        .agg(pl.col("aid").unique().sort().alias(t))
        for t, c in (("carts", 1), ("orders", 2))
    }
    labels = (
        history.select("session")
        .unique()
        .join(first_click, on="session", how="left")
        .join(sets["carts"], on="session", how="left")
        .join(sets["orders"], on="session", how="left")
        .with_columns(pl.col("carts").fill_null([]), pl.col("orders").fill_null([]))
        .cast(
            {
                "session": pl.Int32,
                "clicks": pl.Int32,
                "carts": pl.List(pl.Int32),
                "orders": pl.List(pl.Int32),
            }
        )
    )
    rules_pred = covisit_predictions(history, matrices, pad_c, pad_o, RuleParams())
    return cands, labels, rules_pred, cp


def test_candidates_contain_the_rules_lists_and_respect_the_cap(setup):
    cands, _, rules_pred, cp = setup
    for kind, col in (("clicks", "clicks"), ("buys", "orders")):
        c = cands[kind]
        assert c.group_by("session").len()["len"].max() <= cp.n_candidates
        assert c.select("session", "aid").is_unique().all()
        have = c.group_by("session").agg(pl.col("aid"))
        joined = rules_pred.select("session", col).join(have, on="session")
        for row in joined.iter_rows(named=True):
            assert set(row[col]) <= set(row["aid"]), (kind, row["session"])
        # Candidates are ordered: rules list first, by its rank.
        ranked = c.filter(pl.col("rule_rank").is_not_null())
        assert (ranked["cand_rank"] == ranked["rule_rank"]).all()


def test_candidate_recall_bounds_the_rules(setup):
    cands, labels, rules_pred, _ = setup
    reachable = candidate_recall(cands, labels)
    rules = recall_at_k(labels, rules_pred)
    for t in ("clicks", "carts", "orders"):
        assert rules[t] <= reachable[t] + 1e-12


def test_targets_match_labels(setup):
    cands, labels, _, _ = setup
    y = attach_targets(cands, labels)
    pos = y["clicks"].filter(pl.col("y_clicks") == 1).select("session", "aid")
    expected = (
        labels.select("session", aid=pl.col("clicks"))
        .drop_nulls()
        .join(cands["clicks"].select("session", "aid"), on=["session", "aid"])
    )
    assert pos.sort("session").equals(expected.sort("session"))


def test_features_have_no_label_columns_or_raw_matrix_weights(setup):
    from gvcr.ranker import feature_columns

    cands, labels, _, _ = setup
    feats = feature_columns(attach_targets(cands, labels)["buys"])
    assert not [f for f in feats if f.startswith("y_")]
    assert not [f for f in feats if f.endswith("_wgt")]  # only the scale-free *_wgt_rel


@pytest.mark.skipif(not lightgbm_loads(), reason="lightgbm cannot load (macOS needs libomp)")
def test_cross_validation_scores_every_session_out_of_fold(setup):
    from gvcr.ranker import RankerParams, cross_validated_predictions

    cands, labels, _, _ = setup
    p = RankerParams(
        folds=3,
        neg_rate=0.5,
        seed=1,
        num_boost_round=20,
        lgbm={"learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 5, "num_threads": 1},
    )
    pred, importance = cross_validated_predictions(attach_targets(cands, labels), p)
    assert (
        pred.select("session").is_unique().all()
        and pred.height == cands["clicks"]["session"].n_unique()
    )
    assert pred["clicks"].list.len().max() <= 20 and set(importance) == {
        "clicks",
        "carts",
        "orders",
    }
    reachable = candidate_recall(cands, labels)
    got = recall_at_k(labels, pred)
    assert all(got[t] <= reachable[t] + 1e-12 for t in ("clicks", "carts", "orders"))
