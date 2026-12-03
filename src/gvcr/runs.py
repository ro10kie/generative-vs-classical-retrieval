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
        tower=tower_candidates(cfg, mode),
        n_tower=int(cfg["gbdt"].get("n_tower", 0)),
    )


def run_candidate_recall(cfg: dict, dev: bool = False) -> dict[str, float]:
    """Best Recall@20 reachable by re-ranking the validation candidates."""
    cands = gbdt_candidates(cfg, "valid", dev)
    labels = pl.read_parquet(Paths.from_config(cfg).valid / "valid_labels.parquet")
    labels = labels.join(cands["clicks"].select("session").unique(), on="session")
    return candidate_recall(cands, labels, int(cfg["eval"]["k"]))


GBDT_SECTIONS = ("split", "eval", "covisit", "rules", "gbdt")


def tower_source_record(cfg: dict, modes: tuple[str, ...]) -> dict | None:
    """Where a GBDT run's two-tower candidates came from (None without the source)."""
    if not int(cfg["gbdt"].get("n_tower", 0)):
        return None
    out = {}
    for mode in modes:
        path, name = tower_topk_path(cfg, mode)
        out[mode] = {"top_lists": path.name, "checkpoint": name}
    out["code_digest"] = code_digest("sequences", "two_tower", "tower_eval")
    return out


def gbdt_sections(cfg: dict) -> dict:
    """Configuration behind a GBDT result; with the two-tower source, the two-tower settings
    too (they determine its model)."""
    sections = {s: cfg[s] for s in GBDT_SECTIONS}
    if int(cfg["gbdt"].get("n_tower", 0)):
        sections["two_tower"] = cfg["two_tower"]
    return sections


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
    sections = gbdt_sections(cfg)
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
        "two_tower_source": tower_source_record(cfg, ("valid",)),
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
    sections = gbdt_sections(cfg)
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
    sections = gbdt_sections(cfg)
    top_k = int(cfg["gbdt"]["candidate_top_k"])
    return {
        "rung": "gbdt",
        "config_hash": config_hash("gbdt", sections),
        "config": sections,
        "data_stats_digest": file_digest(p.stats),
        "covisit_cache": {
            mode: covisit_cache_dir(cfg, mode, top_k=top_k).name for mode in ("valid", "kaggle")
        },
        "two_tower_source": tower_source_record(cfg, ("valid", "kaggle")),
        **provenance(cfg, seed=int(cfg["gbdt"]["seed"])),
    }


# ---- Two-tower retriever (docs/design.md, sections 6.1-6.3b) ----

TOWER_SECTIONS = ("split", "eval", "two_tower")
# Settings that change only how a trained model is scored, not the model. They are left out of
# the checkpoint key, so a trained model can be scored again (other delays) without retraining.
TOWER_EVAL_ONLY = ("seeds", "delays_s", "eval_query_chunk", "gpu")


def tower_train_key(cfg: dict, data: str = "valid_train") -> str:
    """Key of the trained model: its training data (the validation split's training weeks, or
    all four weeks) and the two-tower settings that affect training."""
    tc = {k: v for k, v in cfg["two_tower"].items() if k not in TOWER_EVAL_ONLY}
    if data == "valid_train":
        return config_hash("two_tower_train", cfg["split"], tc)
    return config_hash("two_tower_train", data, tc)


def _sequence_events(cfg: dict, which: str) -> pl.LazyFrame:
    p = Paths.from_config(cfg)
    return {
        "valid_train": lambda: pl.scan_parquet(p.valid / "train.parquet"),
        "valid_eval": lambda: pl.scan_parquet(p.valid / "valid_full.parquet"),
        "full_train": lambda: pl.scan_parquet(p.train),
        "valid_visible": lambda: pl.scan_parquet(p.valid / "valid_visible.parquet"),
        "kaggle_test": lambda: pl.scan_parquet(p.kaggle_test),
    }[which]()


def tower_sequences(cfg: dict, which: str):
    """Click sequences, cached: valid_train (cut training weeks), valid_eval (validation-week
    sessions, untruncated) or full_train (all four weeks), each with sessions of 2 or more
    clicks; valid_visible / kaggle_test (the sessions the GBDT ranks, as far as they are
    visible), with every session that has a click, as queries. The test week's full sessions go
    through gvcr.heldout instead."""
    from gvcr.sequences import Sequences, click_sequences

    p = Paths.from_config(cfg)
    window = int(cfg["two_tower"]["window"])
    min_clicks = 1 if which in ("valid_visible", "kaggle_test") else 2
    key = config_hash(
        which, window, file_digest(p.stats), code_digest("data", "click_protocol", "sequences")
    )
    path = p.cache / f"sequences-{which}-{key}.npz"
    if not path.exists():
        t = time.time()
        click_sequences(_sequence_events(cfg, which), window, min_clicks).save(path)
        print(f"sequences {which}: {path} in {time.time() - t:.0f}s")
    return Sequences.load(path)


def n_item_slots(cfg: dict) -> int:
    """Item indices are aid + 1 with 0 for padding; aids are 0 .. max contiguously."""
    p = Paths.from_config(cfg)
    max_aid = pl.scan_parquet(p.train).select(pl.col("aid").max()).collect().item()
    return int(max_aid) + 2


def run_two_tower_valid(
    cfg: dict,
    seed: int,
    device: str,
    checkpoint_dir: Path | None = None,
    after_checkpoint=None,
) -> dict:
    """Train on the cut training weeks and score the validation week on the click protocol, at
    every configured feature delay. Returns the result dict (the caller writes it)."""
    from gvcr.click_protocol import click_targets, score_click_predictions
    from gvcr.sequences import Sequences, item_click_counts, predictions_frame
    from gvcr.tower_eval import no_context_share, top_k_targets
    from gvcr.two_tower import TowerParams, train

    t0 = time.time()
    tc = cfg["two_tower"]
    params = TowerParams.from_config(tc, seed)
    sections = {s: cfg[s] for s in TOWER_SECTIONS}
    key = config_hash("two_tower", sections)
    n_items = n_item_slots(cfg)
    train_seq = tower_sequences(cfg, "valid_train")
    if int(tc.get("max_train_sessions", 0)):  # debugging only; recorded in the config
        n = int(tc["max_train_sessions"])
        train_seq = Sequences(
            train_seq.sessions[:n], train_seq.items[:n], train_seq.ts[:n], train_seq.lengths[:n]
        )
    counts = item_click_counts(train_seq, n_items)
    ckpt = checkpoint_dir / tower_checkpoint_name(cfg, seed) if checkpoint_dir else None
    model, losses = train(
        train_seq, n_items, counts, params, device, ckpt, after_checkpoint=after_checkpoint
    )
    t_train = time.time() - t0

    eval_seq = tower_sequences(cfg, "valid_eval")
    events = _sequence_events(cfg, "valid_eval").collect()
    targets = click_targets(events, int(tc["window"]))
    if targets.height != eval_seq.targets():
        raise RuntimeError("click targets and sequences disagree")
    metrics = {}
    for delay in tc["delays_s"]:
        sessions, ts, top = top_k_targets(
            model,
            eval_seq,
            int(cfg["eval"]["k"]),
            int(delay),
            device,
            query_chunk=int(tc["eval_query_chunk"]),
        )
        metrics[f"delay_{delay}s"] = {
            **score_click_predictions(
                targets, predictions_frame(sessions, ts, top), int(cfg["eval"]["k"])
            ),
            "no_context_share": no_context_share(eval_seq, int(delay)),
        }
    return {
        "experiment": "two_tower",
        "rung": "two_tower",
        "split": "valid",
        "protocol": "organizers' click-only Recall@20 (docs/design.md, section 4.4)",
        "config_hash": key,
        "config": sections,
        "variant": {"logq": params.logq, "n_uniform": params.n_uniform},
        "data_stats_digest": file_digest(Paths.from_config(cfg).stats),
        "code_digest": code_digest(
            "data", "click_protocol", "sequences", "two_tower", "tower_eval"
        ),
        "train_sessions": len(train_seq),
        "eval_targets": targets.height,
        "epoch_losses": losses,
        "seconds_train": round(t_train),
        "seconds_total": round(time.time() - t0),
        "checkpoint": ckpt.name if ckpt else None,
        **provenance(cfg, seed=seed),
        "metrics": metrics,
    }


def tower_checkpoint_name(cfg: dict, seed: int, data: str = "valid_train") -> str:
    tag = "" if data == "valid_train" else f"{data}-"
    return f"two_tower-train-{tag}{tower_train_key(cfg, data)}-seed{seed}.pt"


def load_tower(cfg: dict, checkpoint: Path, seed: int):
    """A fully trained two-tower model from `checkpoint`, checked against the configuration."""
    import torch

    from gvcr.two_tower import TowerParams, TwoTower

    params = TowerParams.from_config(cfg["two_tower"], seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # Compared as TowerParams, so a setting added later reads as its default in older checkpoints.
    if TowerParams(**state["params"]) != params:
        raise ValueError(f"{checkpoint} was trained with other settings")
    if state["epoch"] != params.epochs or state["step"] != 0:
        raise ValueError(f"{checkpoint} is not fully trained")
    model = TwoTower(n_item_slots(cfg), params.dim, params.hidden)
    model.load_state_dict(state["model"])
    return model.eval()


def run_ann_valid(cfg: dict, checkpoint: Path) -> dict:
    """HNSW index over a validation model's item vectors: share of the exact top k it returns,
    the click-protocol Recall@k with its results instead of exact search, and timings, on a
    seeded sample of validation sessions (docs/design.md, 6.3)."""
    import numpy as np
    import torch

    from gvcr.ann import AnnParams, build_index, overlap_at_k, search, single_query_latency_us
    from gvcr.click_protocol import click_targets, score_click_predictions
    from gvcr.sequences import Sequences, predictions_frame
    from gvcr.tower_eval import query_vectors, top_k_targets

    ac, k = cfg["ann"], int(cfg["eval"]["k"])
    p = AnnParams.from_config(ac)
    model = load_tower(cfg, checkpoint, int(ac["model_seed"]))
    with torch.no_grad():
        vectors = model.item_vectors().numpy()

    eval_seq = tower_sequences(cfg, "valid_eval")
    n = min(int(ac["sample_sessions"]), len(eval_seq))
    rows = np.sort(np.random.default_rng(int(ac["seed"])).choice(len(eval_seq), n, replace=False))
    sample = Sequences(
        eval_seq.sessions[rows], eval_seq.items[rows], eval_seq.ts[rows], eval_seq.lengths[rows]
    )
    events = (
        _sequence_events(cfg, "valid_eval")
        .filter(pl.col("session").is_in(pl.Series(sample.sessions).implode()))
        .collect()
    )
    targets = click_targets(events, int(cfg["two_tower"]["window"]))

    sessions, ts, queries = query_vectors(model, sample)
    t = time.time()
    s_exact, t_exact, exact = top_k_targets(model, sample, k, query_chunk=128)
    seconds_exact = time.time() - t
    if not (np.array_equal(s_exact, sessions) and np.array_equal(t_exact, ts)):
        raise RuntimeError("exact and approximate queries are not aligned")
    if targets.height != len(queries):
        raise RuntimeError("click targets and sample sequences disagree")

    t = time.time()
    index = build_index(vectors, p)
    seconds_build = time.time() - t
    threads = p.threads if p.threads > 0 else -1
    by_ef = {}
    for ef in ac["ef_search"]:
        t = time.time()
        approx = search(index, queries, k, int(ef), threads)
        seconds = time.time() - t
        by_ef[str(ef)] = {
            "overlap_at_k": overlap_at_k(approx, exact),
            "click_protocol": score_click_predictions(
                targets, predictions_frame(sessions, ts, approx), k
            ),
            "batch_queries_per_s": len(queries) / seconds,
            "single_query": single_query_latency_us(
                index, queries[: int(ac["latency_queries"])], k, int(ef)
            ),
        }
    return {
        "experiment": "ann",
        "split": "valid",
        "config_hash": config_hash("ann", ac, cfg["eval"], cfg["two_tower"], checkpoint.name),
        "config": {"ann": ac, "eval": cfg["eval"], "two_tower": cfg["two_tower"]},
        "checkpoint": checkpoint.name,
        "code_digest": code_digest("ann", "tower_eval", "two_tower", "sequences"),
        "items": int(vectors.shape[0] - 1),
        "sample_sessions": n,
        "sample_targets": len(queries),
        "seconds_build": round(seconds_build, 1),
        "index_bytes": int(index.index_file_size()),
        "exact": {
            "click_protocol": score_click_predictions(
                targets, predictions_frame(sessions, ts, exact), k
            ),
            "seconds": round(seconds_exact, 1),
        },
        "by_ef_search": by_ef,
        **provenance(cfg, seed=p.seed),
    }


# ---- Click recall by kind of target (docs/design.md, section 4.6) ----


def click_slices_key(cfg: dict) -> str:
    """Key shared by the seeds of one model configuration: the sample, k and the trained model."""
    return config_hash("click_slices", cfg["click_slices"], cfg["eval"], tower_train_key(cfg))


CLICK_SLICES_CPU_CHUNK = 128  # queries scored against the full catalogue at once on the CPU


def run_click_slices_valid(cfg: dict, checkpoint: Path, seed: int, device: str = "cpu") -> dict:
    """Click-protocol Recall@k of one validation model on a seeded sample of validation
    sessions, exact search, split by whether the target is already among the session's clicks
    (gvcr.click_slices). The sample is drawn like the HNSW comparison's."""
    import numpy as np

    from gvcr.click_protocol import click_targets, score_click_predictions
    from gvcr.click_slices import slice_click_predictions
    from gvcr.sequences import Sequences, predictions_frame
    from gvcr.tower_eval import top_k_targets

    if "full_train" in checkpoint.name:  # tower_checkpoint_name: trained on all four weeks
        raise ValueError(f"{checkpoint.name} was trained on the validation week too")
    sc, tc, k = cfg["click_slices"], cfg["two_tower"], int(cfg["eval"]["k"])
    model = load_tower(cfg, checkpoint, seed)
    eval_seq = tower_sequences(cfg, "valid_eval")
    n = min(int(sc["sample_sessions"]), len(eval_seq))
    rows = np.sort(np.random.default_rng(int(sc["seed"])).choice(len(eval_seq), n, replace=False))
    sample = Sequences(
        eval_seq.sessions[rows], eval_seq.items[rows], eval_seq.ts[rows], eval_seq.lengths[rows]
    )
    events = (
        _sequence_events(cfg, "valid_eval")
        .filter(pl.col("session").is_in(pl.Series(sample.sessions).implode()))
        .collect()
    )
    targets = click_targets(events, int(tc["window"]))

    t = time.time()
    chunk = CLICK_SLICES_CPU_CHUNK if device == "cpu" else int(tc["eval_query_chunk"])
    sessions, ts, top = top_k_targets(model, sample, k, device=device, query_chunk=chunk)
    seconds = time.time() - t
    if targets.height != len(top):
        raise RuntimeError("click targets and sample sequences disagree")
    predictions = predictions_frame(sessions, ts, top)
    plain = score_click_predictions(targets, predictions, k)
    slices = slice_click_predictions(targets, predictions, k)
    if abs(slices["by_kind"]["all"]["recall"] - plain["recall"]) > 1e-12:
        raise RuntimeError("the recall over all kinds is not the click-protocol recall")
    return {
        "experiment": "click_slices",
        "split": "valid",
        "protocol": "organizers' click-only Recall@20 by kind of target (docs/design.md, 4.6)",
        "config_hash": click_slices_key(cfg),
        "config": {"click_slices": sc, "split": cfg["split"], "eval": cfg["eval"], "two_tower": tc},
        "checkpoint": checkpoint.name,
        "code_digest": code_digest(
            "data", "click_protocol", "click_slices", "sequences", "tower_eval", "two_tower"
        ),
        "data_stats_digest": file_digest(Paths.from_config(cfg).stats),
        "sample_sessions": n,
        "sample_targets": targets.height,
        "seconds_exact": round(seconds, 1),
        "click_protocol": plain,
        "slices": slices,
        **provenance(cfg, seed=seed),
    }


# ---- Two-tower as a candidate source for the GBDT (docs/design.md, section 6.3b) ----

TOWER_TOPK = 40  # items stored per session; gbdt.n_tower takes the first n of them
TOWER_SOURCE_SEED = 0  # the model seed whose top lists feed the GBDT
TOWER_SOURCE = {  # mode -> (sessions queried, the model's training data)
    "valid": ("valid_visible", "valid_train"),
    "kaggle": ("kaggle_test", "full_train"),
}


def tower_topk_path(cfg: dict, mode: str) -> tuple[Path, str]:
    """Cache file of the two-tower top lists for a GBDT mode, and the checkpoint behind it."""
    p = Paths.from_config(cfg)
    _which, data = TOWER_SOURCE[mode]
    name = tower_checkpoint_name(cfg, TOWER_SOURCE_SEED, data)
    key = config_hash(
        "tower_topk",
        mode,
        name,
        TOWER_TOPK,
        int(cfg["two_tower"]["window"]),
        file_digest(p.stats),
        code_digest("data", "sequences", "two_tower", "tower_eval"),
    )
    return p.cache / f"tower_topk-{mode}-{key}.parquet", name


def run_tower_topk(cfg: dict, mode: str, device: str, checkpoint_dir: Path) -> dict:
    """Each session's TOWER_TOPK best items after its last visible click, written to the cache
    (session, aid, tower_rank, tower_score). Sessions without a visible click get none."""
    import numpy as np

    from gvcr.tower_eval import session_top_k

    path, name = tower_topk_path(cfg, mode)
    model = load_tower(cfg, checkpoint_dir / name, TOWER_SOURCE_SEED)
    seq = tower_sequences(cfg, TOWER_SOURCE[mode][0])
    t = time.time()
    sessions, top, scores = session_top_k(
        model, seq, TOWER_TOPK, device, query_chunk=int(cfg["two_tower"]["eval_query_chunk"])
    )
    k = top.shape[1]
    frame = pl.DataFrame(
        {
            "session": np.repeat(sessions, k).astype(np.int32),
            "aid": (top.ravel().astype(np.int64) - 1).astype(np.int32),
            "tower_rank": np.tile(np.arange(k, dtype=np.int16), len(sessions)),
            "tower_score": scores.ravel().astype(np.float32),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp)
    tmp.replace(path)
    return {
        "path": str(path),
        "sessions": len(sessions),
        "checkpoint": name,
        "seconds": round(time.time() - t),
    }


def tower_candidates(cfg: dict, mode: str) -> pl.DataFrame | None:
    """The two-tower top lists for a GBDT run, or None when the source is off (gbdt.n_tower 0
    or absent)."""
    n = int(cfg["gbdt"].get("n_tower", 0))
    if not n:
        return None
    if n > TOWER_TOPK:
        raise ValueError(f"gbdt.n_tower {n} > {TOWER_TOPK} stored items")
    path, name = tower_topk_path(cfg, mode)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} (from {name}) is missing: run scripts/run_two_tower.py topk --mode {mode}"
        )
    return pl.read_parquet(path)


# ---- Two-tower on all four weeks, scored once on the test week (docs/design.md, 4.4 and 4.5) ----


def run_two_tower_full_train(
    cfg: dict,
    seed: int,
    device: str,
    checkpoint_dir: Path,
    after_checkpoint=None,
) -> dict:
    """Train the frozen configuration on all four training weeks (no held-out data). The model
    feeds the Kaggle candidates and the one test-week evaluation (`run_two_tower_test`)."""
    from gvcr.sequences import item_click_counts
    from gvcr.two_tower import TowerParams, train

    t0 = time.time()
    tc = cfg["two_tower"]
    if int(tc.get("max_train_sessions", 0)):
        raise ValueError("max_train_sessions is for debugging validation runs only")
    params = TowerParams.from_config(tc, seed)
    n_items = n_item_slots(cfg)
    train_seq = tower_sequences(cfg, "full_train")
    ckpt = checkpoint_dir / tower_checkpoint_name(cfg, seed, "full_train")
    _model, losses = train(
        train_seq,
        n_items,
        item_click_counts(train_seq, n_items),
        params,
        device,
        ckpt,
        after_checkpoint=after_checkpoint,
    )
    return {
        "experiment": "two_tower_full_train",
        "config": {"two_tower": tc},
        "data_stats_digest": file_digest(Paths.from_config(cfg).stats),
        "code_digest": code_digest("data", "sequences", "two_tower"),
        "train_sessions": len(train_seq),
        "epoch_losses": losses,
        "seconds_train": round(time.time() - t0),
        "checkpoint": ckpt.name,
        **provenance(cfg, seed=seed),
    }


def run_two_tower_test(
    cfg: dict, device: str, checkpoint_dir: Path, allow_heldout: bool = False
) -> dict:
    """The one test-week evaluation (section 4.5): every configured seed's four-week model on
    the organizers' click-only protocol over the full test week, no feature delay. Reads the
    test week through gvcr.heldout (guarded and logged)."""
    import numpy as np

    from gvcr.click_protocol import click_targets, score_click_predictions
    from gvcr.heldout import read_test_full, require
    from gvcr.sequences import click_sequences, predictions_frame
    from gvcr.tower_eval import top_k_targets

    require(allow_heldout, "run_two_tower_test")
    tc, k = cfg["two_tower"], int(cfg["eval"]["k"])
    seeds = [int(s) for s in tc["seeds"]]
    names = [tower_checkpoint_name(cfg, s, "full_train") for s in seeds]
    missing = [n for n in names if not (checkpoint_dir / n).exists()]
    if missing:  # all seeds together, or none (section 4.5)
        raise FileNotFoundError(f"four-week models missing: {missing}")
    events = read_test_full(cfg, allow_heldout=True)
    seq = click_sequences(events, int(tc["window"]))
    targets = click_targets(events, int(tc["window"]))
    if targets.height != seq.targets():
        raise RuntimeError("click targets and sequences disagree")
    per_seed = {}
    for seed, name in zip(seeds, names, strict=True):
        model = load_tower(cfg, checkpoint_dir / name, seed)
        sessions, ts, top = top_k_targets(
            model, seq, k, 0, device, query_chunk=int(tc["eval_query_chunk"])
        )
        per_seed[str(seed)] = score_click_predictions(
            targets, predictions_frame(sessions, ts, top), k
        )
    recalls = np.array([m["recall"] for m in per_seed.values()])
    return {
        "experiment": "two_tower",
        "rung": "two_tower",
        "split": "test_week",
        "protocol": "organizers' click-only Recall@20 (docs/design.md, section 4.4)",
        "config_hash": config_hash("two_tower_test", cfg["eval"], cfg["two_tower"]),
        "config": {"eval": cfg["eval"], "two_tower": tc},
        "checkpoints": names,
        "code_digest": code_digest(
            "data", "click_protocol", "sequences", "two_tower", "tower_eval", "heldout"
        ),
        "data_stats_digest": file_digest(Paths.from_config(cfg).stats),
        "test_sessions": int(events["session"].n_unique()),
        "test_targets": targets.height,
        "metrics": {
            "per_seed": per_seed,
            "recall_mean": float(recalls.mean()),
            "recall_std": float(recalls.std(ddof=1)) if len(recalls) > 1 else 0.0,
            "mrr_mean": float(np.mean([m["mrr"] for m in per_seed.values()])),
        },
        **provenance(cfg, seed=None),
    }
