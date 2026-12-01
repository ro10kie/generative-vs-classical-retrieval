"""Experiment run functions. Scripts and notebooks call these; each writes a result file that
records its configuration, seed, commit and environment (gvcr.provenance)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import polars as pl

from gvcr.candidates import CandidateParams, attach_targets, build_candidates, candidate_recall
from gvcr.config import config_hash
from gvcr.covisit import build_matrix_chunked, specs_from_config, to_seconds
from gvcr.metrics import ndcg_at_k, recall_at_k
from gvcr.paths import Paths
from gvcr.provenance import code_digest, current_git, file_digest, provenance, write_result
from gvcr.ranker import RankerParams, cross_validated_predictions, fit_and_predict
from gvcr.rules import RuleParams, covisit_predictions, popular, popularity_predictions
from gvcr.split import dev_subsample
from gvcr.submission import write_submission


def strict(cfg: dict) -> bool:
    """Decision 4.3-a: "competition" (default) or "strict" statistics."""
    setting = cfg["eval"].get("setting", "competition")
    if setting not in ("competition", "strict"):
        raise ValueError(f"unknown eval.setting {setting!r}")
    return setting == "strict"


def _inputs(cfg: dict, mode: str) -> tuple[pl.LazyFrame, Path]:
    """(events a run may use for statistics, path of the sessions to predict) per mode.

    valid:  cut training sessions + visible validation events (decision 4.3-a);
    kaggle: all training events + visible Kaggle test events, refit on four weeks (4.3-b).
    In the strict setting, statistics use the training events only; each session still sees
    its own visible events, as features.
    """
    p = Paths.from_config(cfg)
    if mode == "valid":
        history = p.valid / "valid_visible.parquet"
        train = pl.scan_parquet(p.valid / "train.parquet")
    elif mode == "kaggle":
        history = p.kaggle_test
        train = pl.scan_parquet(p.train)
    else:
        raise ValueError(mode)
    allowed = train if strict(cfg) else pl.concat([train, pl.scan_parquet(history)])
    return to_seconds(allowed), history


def _week_events(cfg: dict, allowed: pl.LazyFrame, visible: pl.DataFrame) -> pl.DataFrame:
    """Events behind "this week's" popularity: the evaluation sessions' visible events, or in
    the strict setting the last 7 days of the statistics data. ts in seconds."""
    if not strict(cfg):
        return visible
    end = allowed.select(pl.col("ts").max()).collect().item()
    return allowed.filter(pl.col("ts") > end - 7 * 24 * 3600).collect()


def covisit_cache_dir(cfg: dict, mode: str, top_k: int | None = None) -> Path:
    """Cache folder keyed by the configuration, the mode, the data, the matrix code and, for
    wide matrices, their top_k."""
    p = Paths.from_config(cfg)
    key = config_hash(
        mode,
        cfg["split"],
        cfg["covisit"],
        file_digest(p.stats),
        code_digest("data", "covisit"),
        *([top_k] if top_k else []),
        *(["strict"] if strict(cfg) else []),
    )
    return p.cache / f"covisit-{mode}-{key}"


def covisit_matrices(cfg: dict, mode: str, top_k: int | None = None) -> dict[str, pl.DataFrame]:
    """Build the three co-visitation matrices, or read them from the cache.

    With `top_k`, each matrix keeps max(its own top_k, top_k) items per source item ("wide").
    The first top_k rows of a wide matrix equal the normal matrix: both come from the same sums,
    sorted the same way."""
    out_dir = covisit_cache_dir(cfg, mode, top_k)
    allowed, _ = _inputs(cfg, mode)
    c = cfg["covisit"]
    matrices = {}
    for name, spec in specs_from_config(c).items():
        if top_k:
            spec = replace(spec, top_k=max(spec.top_k, top_k))
        path = out_dir / f"{name}.parquet"
        if not path.exists():
            t = time.time()
            rows = build_matrix_chunked(
                allowed, spec, path, out_dir / "_work", c["n_session_chunks"], c["n_aid_parts"]
            )
            print(f"{name}: {rows:,} rows in {time.time() - t:.0f}s -> {path}")
        matrices[name] = pl.read_parquet(path)
    return matrices


def covisit_ladder_predictions(cfg: dict, mode: str, dev: bool = False) -> dict[str, pl.DataFrame]:
    """Predictions of the popularity and co-visitation + rules rungs."""
    allowed, history_path = _inputs(cfg, mode)
    history = to_seconds(pl.read_parquet(history_path))
    matrices = covisit_matrices(cfg, mode)
    rp = RuleParams.from_config(cfg["rules"])
    pad = bool(cfg["rules"]["pad"])
    # Padding and popularity come from this week's events (all visible events, or in the strict
    # setting the last training week), also in a dev run.
    week = _week_events(cfg, allowed, history)
    pad_clicks = popular(week, 0, rp.n) if pad else []
    pad_orders = popular(week, 2, rp.n) if pad else []
    sessions = history.select("session").unique().sort("session")
    full_history = week
    if dev:
        sessions = dev_subsample(sessions, cfg["eval"]["dev_buckets"])
        history = history.join(sessions, on="session")
    return {
        "popularity": popularity_predictions(sessions, full_history),
        "covisit_rules": covisit_predictions(history, matrices, pad_clicks, pad_orders, rp),
    }


def run_covisit_valid(cfg: dict, dev: bool = False) -> dict[str, dict]:
    """Score popularity and co-visitation + rules on the validation split.

    Writes <results_dir>/valid/<rung>-<config hash>.json unless `dev` (dev numbers are never
    reported, decision 4.2-b).
    """
    p = Paths.from_config(cfg)
    preds = covisit_ladder_predictions(cfg, "valid", dev)
    labels = pl.read_parquet(p.valid / "valid_labels.parquet")
    k = int(cfg["eval"]["k"])
    # The configuration sections each rung depends on; popularity ignores co-visitation and rules.
    rung_sections = {
        "popularity": ("split", "eval"),
        "covisit_rules": ("split", "eval", "covisit", "rules"),
    }
    out = {}
    for rung, pred in preds.items():
        sections = {s: cfg[s] for s in rung_sections[rung]}
        lab = labels.join(pred.select("session"), on="session") if dev else labels
        metrics = {"recall@20": recall_at_k(lab, pred, k), "ndcg@20": ndcg_at_k(lab, pred, k)}
        key = config_hash(rung, sections)
        result = {
            "experiment": "covisit",
            "rung": rung,
            "split": "valid",
            "config_hash": key,
            "config": sections,
            "data_stats_digest": file_digest(p.stats),
            "covisit_cache": covisit_cache_dir(cfg, "valid").name,
            "code_digest": code_digest("data", "split", "labels", "metrics", "covisit", "rules"),
            "sessions": lab.height,
            "subsample": f"dev 1/{cfg['eval']['dev_buckets']}" if dev else "full",
            **provenance(cfg, seed=int(cfg["split"]["seed"])),
            "metrics": metrics,
        }
        if not dev:
            path = write_result(p.results / "valid" / f"{rung}-{key}.json", result)
            print(f"wrote {path}")
        out[rung] = result
    return out


def make_covisit_submission(cfg: dict, rung: str = "covisit_rules") -> Path:
    """Write a Kaggle submission file for one rung, refit on the full four training weeks.
    Writing the file reads no labels; sending it is gvcr.submission.submit_to_kaggle."""
    p = Paths.from_config(cfg)
    pred = covisit_ladder_predictions(cfg, "kaggle")[rung]
    n_sessions = (
        pl.scan_parquet(p.kaggle_test).select(pl.col("session").n_unique()).collect().item()
    )
    sections = {s: cfg[s] for s in ("covisit", "rules")}
    key = config_hash(rung, sections)
    path = p.submissions / f"{rung}-{current_git(cfg)['commit']}-{key}.csv"
    write_submission(pred, path, n_sessions)
    # Sidecar with how the file was made; submit_to_kaggle copies it into the held-out log.
    write_result(
        path.with_suffix(".json"),
        {
            "rung": rung,
            "config_hash": key,
            "config": sections,
            "data_stats_digest": file_digest(p.stats),
            "covisit_cache": covisit_cache_dir(cfg, "kaggle").name,
            **provenance(cfg, seed=None),
        },
    )
    print(f"wrote {path}")
    return path


def gbdt_candidates(cfg: dict, mode: str, dev: bool = False) -> dict[str, pl.DataFrame]:
    """Candidate tables with features for the GBDT re-ranker (gvcr.candidates)."""
    allowed, history_path = _inputs(cfg, mode)
    visible = to_seconds(pl.read_parquet(history_path))
    week = _week_events(cfg, allowed, visible)
    # Wide matrices feed candidates and co-visitation features; their first top_k rows are the
    # rules' matrices, which give the rules' ranks.
    wide = covisit_matrices(cfg, mode, top_k=int(cfg["gbdt"]["candidate_top_k"]))
    specs = specs_from_config(cfg["covisit"])
    matrices = {n: m.filter(pl.col("rank") < specs[n].top_k) for n, m in wide.items()}
    rp = RuleParams.from_config(cfg["rules"])
    pad = bool(cfg["rules"]["pad"])
    pad_clicks = popular(week, 0, rp.n) if pad else []
    pad_orders = popular(week, 2, rp.n) if pad else []
    history = visible
    if dev:
        sessions = dev_subsample(visible.select("session").unique(), cfg["eval"]["dev_buckets"])
        history = visible.join(sessions, on="session")
    return build_candidates(
        history,
        matrices,
        allowed,
        week,
        pad_clicks,
        pad_orders,
        rp,
        CandidateParams.from_config(cfg["gbdt"]),
        candidate_matrices=wide,
    )


def run_candidate_recall(cfg: dict, dev: bool = False) -> dict[str, float]:
    """Best Recall@20 reachable by re-ranking the validation candidates."""
    cands = gbdt_candidates(cfg, "valid", dev)
    labels = pl.read_parquet(Paths.from_config(cfg).valid / "valid_labels.parquet")
    labels = labels.join(cands["clicks"].select("session").unique(), on="session")
    return candidate_recall(cands, labels, int(cfg["eval"]["k"]))


GBDT_SECTIONS = ("split", "eval", "covisit", "rules", "gbdt")


def run_gbdt_valid(cfg: dict, dev: bool = False, write: bool = True) -> dict:
    """GBDT re-ranker on the validation split, scored out of fold (docs/design.md, section 6.0).
    Returns the result dict; writes it unless `write` is False or `dev`."""
    p = Paths.from_config(cfg)
    t = time.time()
    cands = gbdt_candidates(cfg, "valid", dev)
    labels = pl.read_parquet(p.valid / "valid_labels.parquet")
    labels = labels.join(cands["clicks"].select("session").unique(), on="session")
    k = int(cfg["eval"]["k"])
    reachable = candidate_recall(cands, labels, k)
    pred, importance = cross_validated_predictions(
        attach_targets(cands, labels), RankerParams.from_config(cfg["gbdt"]), k
    )
    sections = {s: cfg[s] for s in GBDT_SECTIONS}
    key = config_hash("gbdt", sections)
    result = {
        "experiment": "gbdt",
        "rung": "gbdt",
        "split": "valid",
        "config_hash": key,
        "config": sections,
        "data_stats_digest": file_digest(p.stats),
        "covisit_cache": covisit_cache_dir(
            cfg, "valid", top_k=int(cfg["gbdt"]["candidate_top_k"])
        ).name,
        "code_digest": code_digest(
            "data", "split", "labels", "metrics", "covisit", "rules", "candidates", "ranker"
        ),
        "sessions": labels.height,
        "subsample": f"dev 1/{cfg['eval']['dev_buckets']}" if dev else "full",
        **provenance(cfg, seed=int(cfg["gbdt"]["seed"])),
        "seconds": round(time.time() - t),
        "metrics": {
            "recall@20": recall_at_k(labels, pred, k),
            "ndcg@20": ndcg_at_k(labels, pred, k),
            "candidate_recall@20": reachable,
        },
        "feature_importance_gain": importance,
    }
    if write and not dev:
        print(f"wrote {write_result(p.results / 'valid' / f'gbdt-{key}.json', result)}")
    return result


def make_gbdt_submission(cfg: dict, write_sidecar: bool = True) -> Path:
    """Train on all validation candidates, score the Kaggle test candidates, write the file
    (and, unless `write_sidecar` is False, its provenance sidecar)."""
    p = Paths.from_config(cfg)
    train = gbdt_candidates(cfg, "valid")
    labels = pl.read_parquet(p.valid / "valid_labels.parquet")
    test = gbdt_candidates(cfg, "kaggle")
    pred = fit_and_predict(
        attach_targets(train, labels),
        test,
        RankerParams.from_config(cfg["gbdt"]),
        int(cfg["eval"]["k"]),
    )
    n_sessions = (
        pl.scan_parquet(p.kaggle_test).select(pl.col("session").n_unique()).collect().item()
    )
    sections = {s: cfg[s] for s in GBDT_SECTIONS}
    key = config_hash("gbdt", sections)
    path = p.submissions / f"gbdt-{current_git(cfg)['commit']}-{key}.csv"
    write_submission(pred, path, n_sessions)
    if write_sidecar:
        write_result(path.with_suffix(".json"), gbdt_submission_record(cfg))
    print(f"wrote {path}")
    return path


def gbdt_submission_record(cfg: dict) -> dict:
    """How a GBDT submission file was made: configuration, data, caches and provenance."""
    p = Paths.from_config(cfg)
    sections = {s: cfg[s] for s in GBDT_SECTIONS}
    top_k = int(cfg["gbdt"]["candidate_top_k"])
    return {
        "rung": "gbdt",
        "config_hash": config_hash("gbdt", sections),
        "config": sections,
        "data_stats_digest": file_digest(p.stats),
        "covisit_cache": {
            mode: covisit_cache_dir(cfg, mode, top_k=top_k).name for mode in ("valid", "kaggle")
        },
        **provenance(cfg, seed=int(cfg["gbdt"]["seed"])),
    }
