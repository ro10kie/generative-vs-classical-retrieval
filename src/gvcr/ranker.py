"""LightGBM lambdarank re-ranker over gvcr.candidates (docs/design.md, section 6.0).

One model per event type: clicks on the clicks candidates, carts and orders on the shared buys
candidates. Validation uses 5-fold cross-validation over the validation sessions: each fold is
scored by a model trained on the other folds (out-of-fold), so every session's score comes from
a model that never saw it. For a Kaggle submission one model per type is trained on all
validation sessions.

Training rows: sessions with at least one positive candidate; all positives and a fixed,
seeded fraction of negatives. Scoring uses every candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

TARGETS = {"clicks": "clicks", "carts": "buys", "orders": "buys"}  # target -> candidate kind
NOT_FEATURES = {"session", "aid", "y_clicks", "y_carts", "y_orders", "fold"}


@dataclass(frozen=True)
class RankerParams:
    folds: int
    neg_rate: float
    seed: int
    num_boost_round: int
    lgbm: dict

    @classmethod
    def from_config(cls, section: dict) -> RankerParams:
        return cls(
            folds=int(section["folds"]),
            neg_rate=float(section["neg_rate"]),
            seed=int(section["seed"]),
            num_boost_round=int(section["num_boost_round"]),
            lgbm=dict(section["lgbm"]),
        )


def feature_columns(frame: pl.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in NOT_FEATURES]


def _hash(expr: pl.Expr, salt: int) -> pl.Expr:
    """Deterministic 32-bit hash of an integer expression (stable across polars versions)."""
    return ((expr.cast(pl.UInt64) + salt) * 2654435761) % (2**32)


def assign_folds(frame: pl.DataFrame, folds: int, seed: int) -> pl.DataFrame:
    return frame.with_columns(fold=(_hash(pl.col("session"), seed + 7) % folds).cast(pl.Int8))


def training_rows(frame: pl.DataFrame, target: str, neg_rate: float, seed: int) -> pl.DataFrame:
    """Sessions with a positive; all positives and a seeded fraction of negatives."""
    y = f"y_{target}"
    keep = frame.filter(pl.col(y).max().over("session") == 1)
    pair = pl.col("session").cast(pl.UInt64) * 2_000_003 + pl.col("aid").cast(pl.UInt64)
    sampled = keep.filter((pl.col(y) == 1) | (_hash(pair, seed) < neg_rate * 2**32))
    return sampled.sort("session", "cand_rank")


def train_model(rows: pl.DataFrame, target: str, p: RankerParams, features: list[str]):
    import lightgbm as lgb

    groups = rows.group_by("session", maintain_order=True).len()["len"].to_numpy()
    data = lgb.Dataset(
        rows.select(features).to_numpy().astype(np.float32),
        label=rows[f"y_{target}"].to_numpy(),
        group=groups,
        feature_name=features,
        free_raw_data=True,
    )
    params = {"objective": "lambdarank", "seed": p.seed, "verbose": -1, **p.lgbm}
    return lgb.train(params, data, num_boost_round=p.num_boost_round)


def score(model, frame: pl.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict(frame.select(features).to_numpy().astype(np.float32))


def top_k(scored: pl.DataFrame, name: str, k: int = 20) -> pl.DataFrame:
    """Prediction lists from (session, aid, score): best k per session, ties by candidate rank."""
    return (
        scored.sort(["session", "score", "cand_rank"], descending=[False, True, False])
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").head(k).cast(pl.Int32).alias(name))
    )


def cross_validated_predictions(
    cands: dict[str, pl.DataFrame], p: RankerParams, k: int = 20
) -> tuple[pl.DataFrame, dict]:
    """Out-of-fold prediction lists for all three targets, and per-target feature importance."""
    lists, importance = [], {}
    for target, kind in TARGETS.items():
        frame = assign_folds(cands[kind], p.folds, p.seed)
        features = feature_columns(cands[kind])
        parts, gains = [], np.zeros(len(features))
        for f in range(p.folds):
            rows = training_rows(frame.filter(pl.col("fold") != f), target, p.neg_rate, p.seed)
            model = train_model(rows, target, p, features)
            held = frame.filter(pl.col("fold") == f)
            parts.append(
                held.select("session", "aid", "cand_rank").with_columns(
                    score=score(model, held, features)
                )
            )
            gains += model.feature_importance("gain")
        importance[target] = dict(
            sorted(zip(features, (gains / p.folds).round(1).tolist()), key=lambda t: -t[1])
        )
        lists.append(top_k(pl.concat(parts), target, k))
    pred = (
        lists[0]
        .join(lists[1], on="session", how="full", coalesce=True)
        .join(lists[2], on="session", how="full", coalesce=True)
    )
    return pred, importance


def fit_and_predict(
    train: dict[str, pl.DataFrame], test: dict[str, pl.DataFrame], p: RankerParams, k: int = 20
) -> pl.DataFrame:
    """Train one model per target on all of `train`, return prediction lists for `test`."""
    lists = []
    for target, kind in TARGETS.items():
        features = feature_columns(train[kind])
        if feature_columns(test[kind]) != features:
            raise ValueError("train and test candidate tables have different features")
        rows = training_rows(train[kind], target, p.neg_rate, p.seed)
        model = train_model(rows, target, p, features)
        scored = (
            test[kind]
            .select("session", "aid", "cand_rank")
            .with_columns(score=score(model, test[kind], features))
        )
        lists.append(top_k(scored, target, k))
    return (
        lists[0]
        .join(lists[1], on="session", how="full", coalesce=True)
        .join(lists[2], on="session", how="full", coalesce=True)
    )
