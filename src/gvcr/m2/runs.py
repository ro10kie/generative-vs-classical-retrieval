"""Run functions of milestone 2's rungs: what scripts/m2_*.py and notebooks/m2_*
call. Each writes a result file with its configuration, seed and commit (CLAUDE.md, section 7):
validation results to <results_dir>/valid/, test-period results only through gvcr.m2.heldout.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import itertools
import json
import math
import time
import uuid
from pathlib import Path

import numpy as np
import polars as pl
import torch

from gvcr.config import config_hash, load_config
from gvcr.m2 import content, genret_train, heldout, sasrec
from gvcr.m2.baselines import (
    covisitation,
    covisitation_scorer,
    popularity,
    popularity_scorer,
    text_neighbours_scorer,
    window_counts,
)
from gvcr.m2.beam import Trie, as_scores, beam_search
from gvcr.m2.data import M2Paths
from gvcr.m2.download import ENCODER, REPO, REVISION
from gvcr.m2.harness import (
    Cases,
    HeldoutAccessError,
    _block,
    _labels,
    cases,
    catalogue,
    development_tenth,
    error_slices,
    evaluate,
    evaluate_offsets,
    load_dataset,
    load_tenth_users,
    training,
)
from gvcr.m2.heldout import check_allowed, evaluate_test, standing_evaluations
from gvcr.m2.text import load_embeddings
from gvcr.m2.tokenizer import rqvae_semantic_ids, semantic_ids
from gvcr.provenance import code_digest, current_git, file_digest, provenance, write_result

SASREC_SECTIONS = ("sasrec_reference", "sasrec")
GENRET_SECTIONS = ("genret_reference", "genret")
CONTENT_SECTIONS = ("content",)
TEXT_NEIGHBOURS = "text_neighbours"  # the untrained reference of 8.10: validation only
# The modules whose source a validation record's code digest covers.
RECORD_CODE = ("m2/harness", "m2/baselines", "m2/sasrec", "m2/runs", "m2/tokenizer", "m2/genret",
               "m2/beam", "m2/genret_train", "m2/text", "m2/content")  # fmt: skip
# Which seeds run, where, and how many cases are decoded at once are not the configuration; nor
# is the β at which a content tower's later seeds are reported, which its seed 0 fixes (8.11-e).
NOT_PART_OF_A_MODEL = {"seeds", "gpu", "eval_chunk", "prior_beta"}


def _eval_key(cfg: dict) -> dict:
    """The evaluation settings a result depends on (the chunk size does not change a number)."""
    return {k: v for k, v in cfg["eval"].items() if k != "case_chunk"}


def rung_config(cfg: dict, rung: str) -> tuple[str, dict]:
    """A rung's configuration and its hash: the data, split and evaluation settings, and the
    rung's own section(s). Co-visitation and SASRec fall back on popularity (8.4-a), so they
    carry its window too."""
    base = {"data": cfg["data"], "split": cfg["split"], "eval": _eval_key(cfg)}
    if rung == "popularity":
        own = {"popularity": {"days": cfg["popularity"]["days"]}}
    elif rung == "covisit":
        own = {"popularity": {"days": cfg["popularity"]["days"]}, "covisit": cfg["covisit"]}
    elif rung in SASREC_SECTIONS:
        own = {  # a case with nothing to read is ranked by popularity (8.4-a)
            "popularity": {"days": cfg["popularity"]["days"]},
            "sasrec": {k: v for k, v in cfg[rung].items() if k not in NOT_PART_OF_A_MODEL},
        }
    elif rung in GENRET_SECTIONS:
        own = {
            "encoder": ENCODER,
            "genret": {k: v for k, v in cfg[rung].items() if k not in NOT_PART_OF_A_MODEL},
        }
    elif rung in CONTENT_SECTIONS:
        own = {
            "encoder": ENCODER,
            "content": {k: v for k, v in cfg[rung].items() if k not in NOT_PART_OF_A_MODEL},
        }
        if cfg[rung].get("prior_betas") is not None:  # its prior is the popularity rung's window
            own["popularity"] = {"days": cfg["popularity"]["days"]}
    elif rung == TEXT_NEIGHBOURS:  # a reference with nothing fitted, not a rung (8.10)
        own = {"encoder": ENCODER}
    else:
        raise ValueError(f"unknown rung {rung!r}")
    config = copy.deepcopy({**base, **own})
    return config_hash(rung.replace("_reference", ""), config), config


def grid_overrides(cfg: dict, rung: str, stage: str | None = None) -> list[dict]:
    """One override per configuration of a rung's validation grid: [popularity] days_grid, or
    every combination of one stage of [covisit_grid] (default: the first)."""
    if rung == "popularity":
        return [{"popularity": {"days": int(d)}} for d in cfg["popularity"]["days_grid"]]
    if rung == "covisit":
        stages = cfg["covisit_grid"]
        if stage is None and len(stages) > 1:  # one config can hold several categories' stages
            raise ValueError(f"name the stage of [covisit_grid]: one of {list(stages)}")
        g = stages[stage or next(iter(stages))]
        return [
            {"covisit": {"window": w, "distance_decay": dd, "recency_decay": rd, "top_k": k}}
            for w in g["window"]
            for dd in g["distance_decay"]
            for rd in g["recency_decay"]
            for k in g["top_k"]
        ]
    raise ValueError(f"no grid for {rung!r}")


def run_baseline_grid(
    config: str, rung: str, stage: str | None = None, smoke: bool = False
) -> pl.DataFrame:
    """Score every configuration of a grid on validation, one result file each; returns them,
    best validation selection metric first."""
    base = load_config(config, smoke=smoke)
    rows = []
    for overrides in grid_overrides(base, rung, stage):
        cfg = load_config(config, smoke=smoke, overrides=overrides)
        record = json.loads(run_baseline_valid(cfg, rung).read_text())
        m = record["metrics"]["all"]
        own = record["config"]["covisit" if rung == "covisit" else "popularity"]
        rows.append(
            {**own, **{k: m[k] for k in m if k != "cases"}, "config": record["config_hash"]}
        )
    return pl.DataFrame(rows).sort(base["eval"]["select"], descending=True)


def _write_valid(
    cfg: dict, rung: str, payload: dict, seed: int | None = None, tag: str | None = None
) -> Path:
    """`tag` names a record scored on a part of the cases (the tenth), next to the record of the
    same configuration scored on all of them."""
    key, config = rung_config(cfg, rung)
    name = f"{rung.replace('_reference', '')}-{key}" + (f"-seed{seed}" if seed is not None else "")
    name += f"-{tag}" if tag else ""
    record = {
        "experiment": "m2_valid",
        "rung": rung.replace("_reference", ""),
        "period": "valid",
        "category": cfg["data"]["category"],
        "config_hash": key,
        "config": config,
        "dataset": {"repo": REPO, "revision": REVISION},
        **payload,
        # A run launched on Modal carries the digest of the code it was launched with (cfg
        # "_code_digest", like its commit in "_git"); the files may have changed since.
        "code_digest": cfg.get("_code_digest") or code_digest(*RECORD_CODE),
        **provenance(cfg, seed=seed),
    }
    if "hardware" not in record:  # a run on this machine; a remote run records its own
        record["hardware"] = {"device": "cpu", "machine": record["environment"]["machine"]}
    return write_result(Path(cfg["paths"]["results_dir"]) / "valid" / f"{name}.json", record)


def _popularity(cfg: dict, tr) -> np.ndarray:
    return popularity(tr, int(cfg["popularity"]["days"]), int(cfg["split"]["valid_start_ms"]))


def _scorer(cfg: dict, rung: str, tr, device: str = "cpu"):
    if rung == TEXT_NEIGHBOURS:
        return text_neighbours_scorer(load_embeddings(cfg), device)
    pop = _popularity(cfg, tr)
    if rung == "popularity":
        return popularity_scorer(pop, device)
    c = cfg["covisit"]
    nb = covisitation(tr, int(c["window"]), float(c["distance_decay"]), int(c["top_k"]))
    return covisitation_scorer(nb, float(c["recency_decay"]), pop, device)


def baseline_valid_payload(
    cfg: dict, rung: str, slices: bool = False, device: str = "cpu", on_tenth: bool = False
) -> dict:
    """Popularity or co-visitation on the validation cases, as configured: the metrics (and with
    `slices` the error analysis) of the record `run_baseline_valid` writes. `on_tenth`: on the
    fixed tenth only, for a grid searched on a large category (8.3-j, 8.9-e)."""
    ev = cfg["eval"]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    tr = training(ds, cap)
    cs = cases(ds, "valid", cap)
    if on_tenth:
        cs = development_tenth(cs, load_tenth_users(cfg))
    out = evaluate(_scorer(cfg, rung, tr, device), ds, cs, ks, chunk, device, return_ranks=slices)
    payload = {"metrics": {k: v for k, v in out.items() if k != "ranks"}}
    if slices:
        payload["slices"] = error_slices(out["ranks"], ds, cs, ks)
    if device != "cpu":
        payload["hardware"] = hardware(device)
    if on_tenth:
        payload["cases_scored"] = "tenth"
    return payload


def run_baseline_valid(cfg: dict, rung: str, slices: bool = False) -> Path:
    """Popularity or co-visitation on the validation cases, as configured, on this machine."""
    return _write_valid(cfg, rung, baseline_valid_payload(cfg, rung, slices))


def run_baseline_test(cfg: dict, rung: str, allow_heldout: bool = False) -> dict:
    """The final configuration of popularity or co-visitation on the test period (8.3-i)."""
    _, config = rung_config(cfg, rung)
    tr = training(load_dataset(cfg), int(cfg["eval"]["history_cap"]))
    return evaluate_test(
        cfg, rung, "final", config, {"-": _scorer(cfg, rung, tr)}, allow_heldout=allow_heldout
    )


def family(section: str) -> str:
    """The model a trained section configures: "sasrec", "genret" or "content"."""
    for name, sections in (("sasrec", SASREC_SECTIONS), ("genret", GENRET_SECTIONS),
                           ("content", CONTENT_SECTIONS)):  # fmt: skip
        if section in sections:
            return name
    raise ValueError(f"no trained model in section {section!r}")


def checkpoint_name(cfg: dict, section: str, seed: int) -> str:
    key, _ = rung_config(cfg, section)
    return f"{family(section)}-{key}-seed{seed}.pt"


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()[:16]


def codes_path(cfg: dict, key: str) -> Path:
    return M2Paths.from_config(cfg).processed / "semantic_ids" / f"{key}.npz"


def tokenizer_vectors(cfg: dict, section: str) -> np.ndarray:
    """The vectors a section's tokenizer reads: the item text vectors, or with `image` the text
    vector and the image vector, each scaled to unit length, side by side (8.12-g); an item
    without an image vector has zeros there."""
    text = load_embeddings(cfg)
    if not cfg[section].get("image"):
        return text
    from gvcr.m2.images import load_image_embeddings

    image = load_image_embeddings(cfg, str(cfg[section]["image"]))

    def unit(x: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return np.where(norm > 0, x / np.where(norm > 0, norm, 1), 0).astype(np.float32)

    return np.concatenate([unit(text), unit(image)], axis=1)


def genret_codes(
    cfg: dict, section: str, seed: int, ds=None, device: str = "cpu"
) -> tuple[np.ndarray, dict]:
    """Every item's semantic ID from the seed's tokenizer, fitted on the items with a training
    row; the validation catalogue is numbered first (8.8-b). Kept next to the vectors under a
    key of everything they depend on (the vectors, which items are fitted on and numbered first,
    the tokenizer's settings and seed, and its code), so a seed's tokenizer is fitted once: on
    Home_and_Kitchen that takes long on a CPU (8.9-e). The tokenizer is residual k-means, or with
    `tokenizer = "rqvae"` the RQ-VAE of 8.12-f, trained on `device`."""
    c = cfg[section]
    ds = ds or load_dataset(cfg)
    vectors = tokenizer_vectors(cfg, section)
    fitted_on, first_pass = ds.item_seen, catalogue(ds, "valid")
    settings = (int(c["levels"]), int(c["codebook"]), seed, int(c["kmeans_iter"]))
    kind = c.get("tokenizer", "kmeans")
    if kind not in ("kmeans", "rqvae"):
        raise ValueError(f"unknown tokenizer {kind!r}")
    parts = (_digest(vectors), _digest(fitted_on), _digest(first_pass), settings)
    if kind == "rqvae":  # the k-means variant keeps the key it had
        parts = (*parts, kind, c["rqvae"])
    path = codes_path(cfg, config_hash(*parts, code_digest("m2/tokenizer")))
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return z["codes"], json.loads(str(z["stats"]))
    if kind == "rqvae":
        levels, k, _, iters = settings
        codes, stats = rqvae_semantic_ids(vectors, fitted_on, first_pass, levels, k, seed,
                                          c["rqvae"], device, iters)  # fmt: skip
    else:
        codes, stats = semantic_ids(vectors, fitted_on, first_pass, *settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.part.npz")  # whole, then moved
    np.savez(part, codes=codes, stats=json.dumps(stats))
    part.rename(path)
    return codes, stats


def collision_groups(codes: np.ndarray, items: np.ndarray) -> dict:
    """The share of `items` (a mask, the validation catalogue) by the size of their collision
    group: the items that share their first codes, all but the collision code (8.8-b)."""
    _, inverse, counts = np.unique(codes[items, :-1], axis=0, return_inverse=True,
                                   return_counts=True)  # fmt: skip
    size = counts[inverse.ravel()]
    bins = {"1": (1, 2), "2-4": (2, 5), "5-19": (5, 20), "20-99": (20, 100), "100+": (100, None)}
    return {
        name: float(((size >= lo) & (size < (hi or size.max() + 1))).mean())
        for name, (lo, hi) in bins.items()
    }


def kmeans_reconstruction(cfg: dict, section: str, seed: int, ds=None) -> dict:
    """The code statistics of 8.12-f for a residual k-means configuration's seed, with the mean
    squared error of an item's vector rebuilt from its codes (the sum of its centroids), over
    the validation catalogue: the tokenizer is fitted again (its fit is deterministic given the
    seed), and its statistics are checked against the seed's validation record, which holds the
    statistics of the codes the run trained with."""
    from gvcr.m2.tokenizer import code_stats, fit, kmeans_rebuilt, reconstruction_error

    c = cfg[section]
    if c.get("tokenizer", "kmeans") != "kmeans":
        raise ValueError(f"[{section}] is not a residual k-means configuration")
    ds = ds or load_dataset(cfg)
    vectors = tokenizer_vectors(cfg, section)
    first = catalogue(ds, "valid")
    tok = fit(
        vectors[ds.item_seen], int(c["levels"]), int(c["codebook"]), seed, int(c["kmeans_iter"])
    )
    prefix = tok.assign(vectors)
    codes = np.concatenate([prefix, np.zeros((len(prefix), 1), np.int64)], axis=1)
    stats = {k: v for k, v in code_stats(codes, first, int(c["codebook"])).items()
             if k != "collision_code_max"}  # fmt: skip
    key = rung_config(cfg, section)[0]
    record = json.loads((Path(cfg["paths"]["results_dir"]) / "valid" /
                         f"genret-{key}-seed{seed}.json").read_text())  # fmt: skip
    recorded = {k: record["tokenizer"][k] for k in stats}
    if recorded != stats:
        raise RuntimeError(f"the fit again differs from the run's codes: {stats} {recorded}")
    stats["reconstruction_error"] = reconstruction_error(
        vectors, kmeans_rebuilt(tok, prefix), first
    )
    return {"experiment": "m2_codes_reconstruction", "category": cfg["data"]["category"],
            "section": section, "config_hash": key, "seed": seed, "codes": stats,
            **provenance(cfg, seed=seed)}  # fmt: skip


def write_codes_record(cfg: dict, section: str, seed: int, stats: dict) -> Path:
    """How a seed's semantic IDs fill the code space (`genret_codes`' counts and
    `collision_groups`), to <results_dir>/codes/."""
    c = cfg[section]
    settings = {k: c[k] for k in ("levels", "codebook", "kmeans_iter")}
    category = cfg["data"]["category"]
    name = f"{category}-levels{c['levels']}-codebook{c['codebook']}-seed{seed}.json"
    if c.get("tokenizer") or c.get("image"):  # a variant: named by its configuration's hash
        name = f"{category}-{rung_config(cfg, section)[0]}-seed{seed}.json"
        settings |= {k: c[k] for k in ("tokenizer", "rqvae", "image") if k in c}
    record = {"experiment": "m2_codes", "category": category, "section": section,
              "settings": settings, "seed": seed, "codes": stats,
              **provenance(cfg, seed=seed)}  # fmt: skip
    return write_result(Path(cfg["paths"]["results_dir"]) / "codes" / name, record)


def selection_cases(cfg: dict, valid: Cases) -> Cases:
    """The validation cases a run selects its best epoch or step on: all of them, or with
    [eval] select_on_tenth the fixed tenth of 8.3-j (8.9-d)."""
    if not cfg["eval"].get("select_on_tenth"):
        return valid
    return development_tenth(valid, load_tenth_users(cfg))


def _scored_on_all(out: dict, selected_on: int, metrics: dict) -> dict:
    """A run that selected on the tenth: the kept model's metrics on all validation cases become
    its metrics, the ones it selected on are kept apart (8.9-d)."""
    return {
        **out,
        "metrics": metrics,
        "selection": {"on": "tenth", "cases": selected_on, "metrics": out["metrics"]},
    }


def _genret_valid_scorer(model, codes: np.ndarray, ds, beams: int, device: str):
    """A trained decoder's lists for validation cases: beam search over the validation
    catalogue's trie, as in training's own evaluation."""
    trie = Trie.build(codes, np.flatnonzero(catalogue(ds, "valid")), model.s.sizes).to(device)
    codes_t = torch.from_numpy(codes).to(device)

    @torch.no_grad()
    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        n = torch.from_numpy(hist_len.astype(np.int64)).to(device)
        hc = genret_train.history_codes(codes_t, history)
        items, scores = beam_search(model, hc, n, trie, beams)
        return as_scores(items, scores, ds.n_items)

    return score


def train_genret_valid(
    cfg: dict, section: str, seed: int, device: str, checkpoint_dir: Path, after_checkpoint=None
) -> dict:
    """Fit the seed's tokenizer, train one seed of a generative configuration ("genret_reference"
    or "genret") and select it on validation; the caller writes the record."""
    ev = cfg["eval"]
    cap = int(ev["history_cap"])
    ds = load_dataset(cfg)
    codes, tokenizer_stats = genret_codes(cfg, section, seed, ds, device)
    valid = cases(ds, "valid", cap)
    select = selection_cases(cfg, valid)
    path = Path(checkpoint_dir) / checkpoint_name(cfg, section, seed)
    out = genret_train.train(
        cfg[section],
        ev,
        codes,
        training(ds, cap).examples,
        ds,
        select,
        np.flatnonzero(catalogue(ds, "valid")),
        seed,
        device,
        path,
        after_checkpoint,
    )
    if select is not valid:
        model, saved = genret_train.load_best(path, device)
        score = _genret_valid_scorer(model, saved, ds, int(cfg[section]["beams"]), device)
        out = _scored_on_all(out, len(select), evaluate(
            score, ds, valid, [int(k) for k in ev["ks"]], int(cfg[section]["eval_chunk"]), device
        ))  # fmt: skip
    return {
        "section": section,
        "checkpoint": checkpoint_name(cfg, section, seed),
        "hardware": hardware(device),
        "tokenizer": tokenizer_stats,
        **out,
    }


def content_prior(cfg: dict, section: str, tr) -> np.ndarray | None:
    """The prior a content tower's score adds (8.11-e): the log add-one share of the popularity
    rung's window, for every item of the table. None when the section names no `prior_betas`."""
    if cfg[section].get("prior_betas") is None:
        return None
    days, start = int(cfg["popularity"]["days"]), int(cfg["split"]["valid_start_ms"])
    return content.log_prior(window_counts(tr, days, start))


def _reported_beta(cfg: dict, section: str, seed: int) -> float | None:
    """The β a content tower with a prior is reported at when the section fixes it; None when
    the run reports at its own best. Only seed 0 may: the others take the β that seed 0 kept
    (`prior_beta`), so that one configuration's seeds share one β (8.11-e)."""
    fixed = cfg[section].get("prior_beta")
    if fixed is None and seed != 0:
        raise ValueError(f"seed {seed} reports at the beta seed 0 kept: set prior_beta")
    return None if fixed is None else float(fixed)


def _content_prior_scorer(c: dict, path: Path, vectors, text, prior_t, device: str, beta: float):
    """The scoring function of a tower that scored with a prior: its best pass at `beta`, with
    the prior at that β (at 0: the pass kept on content alone, and no prior)."""
    model = content.load_best(c, path, device, vectors, beta=beta)
    return content.scorer(model, text, device, content.prior_offsets(c, prior_t, [beta])[0])


def _content_scored(cfg: dict, section: str, path: Path, vectors, prior, ds, cs, device: str,
                    beta: float, return_ranks: bool = False) -> dict:  # fmt: skip
    """The cases' metrics for a tower that scored with a prior: its best pass at `beta`, scored
    at that β."""
    c, ev = cfg[section], cfg["eval"]
    text = torch.from_numpy(vectors.astype(np.float32)).to(device)
    prior_t = torch.from_numpy(prior.astype(np.float32)).to(device)
    fn = _content_prior_scorer(c, path, vectors, text, prior_t, device, beta)
    return evaluate(fn, ds, cs, [int(k) for k in ev["ks"]], int(ev["case_chunk"]), device,
                    return_ranks=return_ranks)  # fmt: skip


def train_content_valid(
    cfg: dict, section: str, seed: int, device: str, checkpoint_dir: Path, after_checkpoint=None
) -> dict:
    """Train one seed of the content two-tower (8.8-f) and select it on validation; the caller
    writes the record. With a prior (8.11-e) the record's metrics are at the run's best β, or
    at `prior_beta` when the section fixes it from seed 0, and "content_alone" holds the best
    pass at β = 0, both on all validation cases."""
    ev = cfg["eval"]
    cap = int(ev["history_cap"])
    ds = load_dataset(cfg)
    vectors = load_embeddings(cfg)
    valid = cases(ds, "valid", cap)
    select = selection_cases(cfg, valid)
    path = Path(checkpoint_dir) / checkpoint_name(cfg, section, seed)
    tr = training(ds, cap)
    prior = content_prior(cfg, section, tr)
    fixed = None if prior is None else _reported_beta(cfg, section, seed)  # before any training
    out = content.train(
        cfg[section],
        ev,
        vectors,
        tr,
        ds,
        select,
        seed,
        device,
        path,
        after_checkpoint,
        prior=prior,
    )
    if prior is not None:
        kept = out["prior"]
        beta = float(kept["best_beta"]) if fixed is None else fixed
        entry = kept["by_beta"][content.beta_key(beta)]
        out = {**out, "best_epoch": entry["best_epoch"], "metrics": entry["metrics"]}
        out["prior"] = {**kept, "beta": beta, "days": int(cfg["popularity"]["days"])}
        alone = kept["by_beta"][content.beta_key(0.0)]
        out["content_alone"] = {"best_epoch": alone["best_epoch"], "metrics": alone["metrics"]}
        if select is not valid:
            args = (cfg, section, path, vectors, prior, ds, valid, device)
            out = _scored_on_all(out, len(select), _content_scored(*args, beta))
            out["content_alone"] = {
                "best_epoch": alone["best_epoch"],
                "metrics": _content_scored(*args, 0.0),
                "selection": {"on": "tenth", "cases": len(select), "metrics": alone["metrics"]},
            }
    elif select is not valid:
        model = content.load_best(cfg[section], path, device, vectors)
        text = torch.from_numpy(vectors.astype(np.float32)).to(device)
        out = _scored_on_all(out, len(select), evaluate(
            content.scorer(model, text, device), ds, valid, [int(k) for k in ev["ks"]],
            int(ev["case_chunk"]), device,
        ))  # fmt: skip
    return {
        "section": section,
        "checkpoint": checkpoint_name(cfg, section, seed),
        "hardware": hardware(device),
        **out,
    }


def train_sasrec_valid(
    cfg: dict, section: str, seed: int, device: str, checkpoint_dir: Path, after_checkpoint=None
) -> dict:
    """Train one seed of a SASRec configuration ("sasrec_reference" or "sasrec") and return its
    validation record (the caller writes it, with its own commit, through write_sasrec_valid)."""
    ev = cfg["eval"]
    cap = int(ev["history_cap"])
    ds = load_dataset(cfg)
    tr = training(ds, cap)
    valid = cases(ds, "valid", cap)
    select = selection_cases(cfg, valid)
    path = Path(checkpoint_dir) / checkpoint_name(cfg, section, seed)
    out = sasrec.train(
        cfg[section],
        ev,
        tr,
        ds,
        select,
        seed,
        device,
        path,
        _popularity(cfg, tr),
        after_checkpoint,
    )
    if select is not valid:
        model, vocab = sasrec.load_best(cfg[section], ev, tr, path, device)
        fn = sasrec.scorer(model, vocab, _popularity(cfg, tr), device)
        out = _scored_on_all(out, len(select), evaluate(
            fn, ds, valid, [int(k) for k in ev["ks"]], int(ev["case_chunk"]), device
        ))  # fmt: skip
    return {
        "section": section,
        "checkpoint": checkpoint_name(cfg, section, seed),
        "hardware": hardware(device),
        **out,
    }


def hardware(device: str) -> dict:
    """Where a run trained: the GPU and the library versions in the process that ran it."""
    import platform

    import torch

    out = {"device": device, "machine": f"{platform.machine()} {platform.system()}",
           "torch": torch.__version__}  # fmt: skip
    if device == "cuda":
        out |= {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    return out


def write_sasrec_valid(cfg: dict, section: str, seed: int, out: dict) -> Path:
    return _write_valid(cfg, section, out, seed=seed)


def slices_record_path(cfg: dict, record: dict) -> Path:
    """Where an error analysis is recorded: named by the run, and by the window when the list
    analysed is the one with the window's term (8.11-j), which is no part of the run's hash."""
    name = f"{record['rung']}-{record['config_hash']}-seed{record['seed']}"
    if "window" in record:
        name += f"-days{int(record['window']['days'])}"
    return Path(cfg["paths"]["results_dir"]) / "slices" / f"{name}.json"


def sasrec_slices(
    cfg: dict,
    section: str,
    seed: int,
    checkpoint_dir: Path,
    device: str,
    beta: float | None = None,
) -> dict:
    """Error analysis of one trained seed on the validation cases (8.3-e), from its checkpoint.
    Its metrics are those of the training run's best epoch, computed again here (on another
    device, they may differ in the last digits), and the record is written to
    <results_dir>/slices/.

    With `beta`, the list the configuration reports is analysed instead (8.11-j): the model's
    scores with the window's term at that weight, the one its seed 0 chose. That record is
    returned and not written: the caller holds it against the seed's record of that list first
    (`write_window_slices`)."""
    ev = cfg["eval"]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    tr = training(ds, cap)
    cs = cases(ds, "valid", cap)
    name = checkpoint_name(cfg, section, seed)
    path = Path(checkpoint_dir) / name
    model, vocab = sasrec.load_best(cfg[section], ev, tr, path, device)
    fallback, window = _popularity(cfg, tr), {}
    if beta is None:
        fn = sasrec.scorer(model, vocab, fallback, device)
    else:
        days = int(cfg["popularity"]["days"])
        term = window_term(tr, days, int(cfg["split"]["valid_start_ms"]))
        fn = _sasrec_term_scorer(model, vocab, fallback, device, float(beta) * term)
        window = {"window": {"days": days, "beta": float(beta)}}
    out = evaluate(fn, ds, cs, ks, chunk, device, return_ranks=True)
    key, config = rung_config(cfg, section)
    record = {
        "experiment": "m2_valid_slices",
        "rung": "sasrec",
        "section": section,
        "period": "valid",
        "config_hash": key,
        "config": config,
        "checkpoint": name,
        "checkpoint_sha256_16": file_digest(path),
        **window,
        "metrics": {k: v for k, v in out.items() if k != "ranks"},
        "slices": error_slices(out["ranks"], ds, cs, ks),
        "hardware": hardware(device),
        **provenance(cfg, seed=seed),
    }
    if beta is None:
        write_result(slices_record_path(cfg, record), record)
    return record


def code_depth(listed: np.ndarray, codes: np.ndarray, target: np.ndarray) -> np.ndarray:
    """For each case, the most leading codes that any listed item shares with the target: 0 when
    no listed item has the target's first code, all of them only when the target is listed.
    listed [n, beams] item indices, -1 for a beam that holds no item; codes [n_items, L]."""
    t = codes[target][:, None, :]
    c = codes[np.where(listed >= 0, listed, 0)]
    shared = np.cumprod(c == t, axis=2).sum(2)
    shared[listed < 0] = 0
    return shared.max(1)


def content_slices(cfg: dict, section: str, seed: int, checkpoint_dir: Path, device: str) -> dict:
    """Error analysis of one trained seed of the content two-tower on the validation cases
    (8.3-e), from its checkpoint, written to <results_dir>/slices/. Its metrics are those of the
    training run's best pass, computed again here (on another device, they may differ in the
    last digits)."""
    ev = cfg["eval"]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    cs = cases(ds, "valid", cap)
    name = checkpoint_name(cfg, section, seed)
    path = Path(checkpoint_dir) / name
    vectors = load_embeddings(cfg)
    alone = {}
    if cfg[section].get("prior_betas") is None:
        model = content.load_best(cfg[section], path, device, vectors)
        text = torch.from_numpy(vectors.astype(np.float32)).to(device)
        out = evaluate(
            content.scorer(model, text, device), ds, cs, ks, chunk, device, return_ranks=True
        )
    else:  # at the β the run kept (or `prior_beta`), and on content alone (8.11-e)
        prior = content_prior(cfg, section, training(ds, cap))
        fixed = _reported_beta(cfg, section, seed)
        beta = float(content.kept_beta(path)) if fixed is None else fixed
        args = (cfg, section, path, vectors, prior, ds, cs, device)
        out = _content_scored(*args, beta, return_ranks=True)
        zero = _content_scored(*args, 0.0, return_ranks=True)
        alone = {
            "prior": {"beta": beta, "days": int(cfg["popularity"]["days"])},
            "content_alone": {
                "metrics": {k: v for k, v in zero.items() if k != "ranks"},
                "slices": error_slices(zero["ranks"], ds, cs, ks),
            },
        }
    key, config = rung_config(cfg, section)
    record = {
        "experiment": "m2_valid_slices",
        "rung": "content",
        "period": "valid",
        "config_hash": key,
        "config": config,
        "checkpoint": name,
        "checkpoint_sha256_16": file_digest(path),
        "metrics": {k: v for k, v in out.items() if k != "ranks"},
        "slices": error_slices(out["ranks"], ds, cs, ks),
        **alone,
        "hardware": hardware(device),
        **provenance(cfg, seed=seed),
    }
    write_result(
        Path(cfg["paths"]["results_dir"]) / "slices" / f"content-{key}-seed{seed}.json", record
    )
    return record


@torch.no_grad()
def first_code_rank(model, codes: np.ndarray, cs, device: str, chunk: int) -> np.ndarray:
    """For each case, the rank (1: the best) of the target's first code among all first codes, by
    the model's scores before anything is decoded."""
    s = model.s
    lo, hi = s.offsets[0], s.offsets[0] + s.sizes[0]
    codes_t = torch.from_numpy(codes).to(device)
    out = np.empty(len(cs), dtype=np.int64)
    for a in range(0, len(cs), chunk):
        part = slice(a, a + chunk)
        h = genret_train.history_codes(codes_t, cs.history[part])
        n = torch.from_numpy(cs.hist_len[part].astype(np.int64)).to(device)
        target = codes_t[torch.from_numpy(cs.target[part].astype(np.int64)).to(device)]
        # Position 0 reads the history and the start token only: the target does not leak in.
        logits = model(h, n, target)[:, 0, lo:hi]
        out[part] = ((logits > logits.gather(1, target[:, :1])).sum(1) + 1).cpu().numpy()
    return out


def distinct_first_codes(listed: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """For each case, how many different first codes its listed items have. listed [n, beams]
    item indices, -1 for a beam that holds no item; codes [n_items, L]."""
    held = listed >= 0
    first = np.where(held, codes[np.where(held, listed, 0), 0], -1)
    first.sort(axis=1)  # the empty beams' -1 first, then each first code's run
    # Along a sorted row every step up starts a code, the step up from an empty beam too.
    return (first[:, 1:] != first[:, :-1]).sum(1) + (first[:, 0] >= 0)


def genret_slices(
    cfg: dict,
    section: str,
    seed: int,
    checkpoint_dir: Path,
    device: str,
    beta: float | None = None,
    beams: int | None = None,
) -> dict:
    """Error analysis of one trained seed of the generative retriever on the validation cases
    (8.3-e, 8.8-h), from its checkpoint. Besides error_slices: `code_depth`, the share of cases
    whose beam reaches 0, 1, ... of the target's leading codes (all of them: the beam holds the
    target), by seen and unseen target and for the seen cases missed; recall on seen cases by
    the size of the target's collision group (the items of the validation catalogue sharing its
    codes before the collision code); and `first_code_rank`, where the model ranks the target's
    first code before decoding, for seen cases whose beam holds an item with that first code or
    none (a low rank: the model's error; a high one: the search's). Its metrics are those of the
    training run's best step, computed again here (on another device, they may differ in the
    last digits), and the record is written to <results_dir>/slices/.

    With `beta` and `beams`, the list the configuration reports is analysed instead (8.11-d,
    8.11-j): decoded with `beams` beams, the window's term added to the listed items at the
    weight `beta`, both as its seed 0 chose them, and read by its first items, as many as a
    list holds. The beam is then longer than the list: a missed case whose beam reaches all of
    the target's codes is one the search found and the cut left out. That record is returned
    and not written: the caller holds it against the seed's record of that list first
    (`write_window_slices`)."""
    ev = cfg["eval"]
    cap, ks = int(ev["history_cap"]), [int(k) for k in ev["ks"]]
    c = cfg[section]
    if (beta is None) != (beams is None):
        raise ValueError("the window's weight and the beam width of a seed 0 come together")
    ds = load_dataset(cfg)
    cs = cases(ds, "valid", cap)
    name = checkpoint_name(cfg, section, seed)
    path = Path(checkpoint_dir) / name
    model, codes = genret_train.load_best(path, device)
    in_valid = catalogue(ds, "valid")
    trie = Trie.build(codes, np.flatnonzero(in_valid), model.s.sizes).to(device)
    codes_t = torch.from_numpy(codes).to(device)
    own_width, chunk = int(c["beams"]), int(c["eval_chunk"])
    width = own_width if beams is None else int(beams)
    # A wider beam decodes fewer cases at once: no more beams in memory than the run's.
    at_once = max(1, min(chunk, chunk * own_width // width))
    depths, distinct, done = [], [], [0]

    @torch.no_grad()
    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        n = torch.from_numpy(hist_len.astype(np.int64)).to(device)
        hc = genret_train.history_codes(codes_t, history)
        items, scores = beam_search(model, hc, n, trie, width)
        # Each part's beams are read as they come and not kept: at 200 beams the lists of
        # every validation case of a large category would not fit the memory at once.
        part = slice(done[0], done[0] + len(history))
        if not np.array_equal(history, cs.history[part]):
            raise RuntimeError("the cases are not scored in their order")
        done[0] = part.stop
        listed = items.cpu().numpy()
        depths.append(code_depth(listed, codes, cs.target[part]))
        distinct.append(distinct_first_codes(listed, codes))
        return as_scores(items, scores, ds.n_items)

    window = {}
    if beta is None:
        out = evaluate(score, ds, cs, ks, at_once, device, return_ranks=True)
    else:  # the term on the listed items before they are ranked, as `window_scores` adds it
        days = int(cfg["popularity"]["days"])
        term = window_term(training(ds, cap), days, int(cfg["split"]["valid_start_ms"]))
        term_t = torch.from_numpy(term.astype(np.float32)).to(device)
        offsets = torch.stack([float(beta) * term_t])
        out = evaluate_offsets(score, ds, cs, ks, at_once, offsets, device, return_ranks=True)[0]
        window = {"window": {"days": days, "beta": float(beta), "beams": width}}
    if done[0] != len(cs):
        raise RuntimeError("not every case was decoded once")
    depth, distinct_first = np.concatenate(depths), np.concatenate(distinct)
    seen = ds.item_seen[cs.target]
    missed = out["ranks"] > max(ks)
    n_codes = codes.shape[1]
    rank1 = first_code_rank(model, codes, cs, device, chunk)
    first_listed = depth >= 1
    rank_bins = [(1, "1"), (2, "2-3"), (4, "4-10"), (11, "11-30"), (31, "31+")]

    def rank_shares(chosen: np.ndarray) -> dict:
        labels, n = _labels(rank1[chosen], rank_bins), max(1, int(chosen.sum()))
        part = {b: float((labels == b).sum() / n) for _, b in rank_bins}
        return {"cases": int(chosen.sum()), **part}

    def shares(chosen: np.ndarray) -> dict:
        part = np.bincount(depth[chosen], minlength=n_codes + 1) / max(1, chosen.sum())
        return {"cases": int(chosen.sum()), **{str(d): float(v) for d, v in enumerate(part)}}

    levels = int(c["levels"])
    _, inv, cnt = np.unique(codes[in_valid, :levels], axis=0, return_inverse=True,
                            return_counts=True)  # fmt: skip
    group = np.zeros(ds.n_items, dtype=np.int64)
    group[np.flatnonzero(in_valid)] = cnt[inv.ravel()]
    labels = _labels(group[cs.target], [(0, "1"), (2, "2-4"), (5, "5-19"), (20, "20+")])
    key, config = rung_config(cfg, section)
    record = {
        "experiment": "m2_valid_slices",
        "rung": "genret",
        "section": section,
        "period": "valid",
        "config_hash": key,
        "config": config,
        "checkpoint": name,
        "checkpoint_sha256_16": file_digest(path),
        **window,
        "metrics": {k: v for k, v in out.items() if k != "ranks"},
        "slices": error_slices(out["ranks"], ds, cs, ks),
        "code_depth": {
            "positions": n_codes,
            "all": shares(np.ones(len(cs), dtype=bool)),
            "seen": shares(seen),
            "seen_missed": shares(seen & missed),
            "unseen": shares(~seen),
        },
        "first_code_rank": {
            "seen_first_code_listed": rank_shares(seen & first_listed),
            "seen_first_code_not_listed": rank_shares(seen & ~first_listed),
            "unseen": rank_shares(~seen),
        },
        "listed_distinct_first_codes": {
            q: float(np.percentile(distinct_first, p))
            for q, p in (("q25", 25), ("median", 50), ("q75", 75))
        },
        "seen_target_collision_group": {
            label: {
                "share": float((labels[seen] == label).mean()),
                **_block(out["ranks"][seen & (labels == label)], ks),
            }
            for label in ["1", "2-4", "5-19", "20+"]
        },
        "hardware": hardware(device),
        **provenance(cfg, seed=seed),
    }
    if beta is None:
        write_result(slices_record_path(cfg, record), record)
    return record


ROLE = {"sasrec_reference": "reference", "sasrec": "final"}


def run_sasrec_test(
    cfg: dict, checkpoint_dir: Path, device: str = "cpu", allow_heldout: bool = False
) -> list[dict]:
    """SASRec's last step (8.3-i, step 4): the reference-size configuration and the one frozen on
    validation, each with all its seeds, on the test period, once each and together. If the two
    are one configuration, it is evaluated once, as the final one."""
    if not allow_heldout:
        raise HeldoutAccessError("the test period is evaluated only with allow_heldout=True")
    ev = cfg["eval"]
    tr = training(load_dataset(cfg), int(ev["history_cap"]))
    configs = {s: rung_config(cfg, s) for s in SASREC_SECTIONS}
    sections = list(SASREC_SECTIONS)
    if configs["sasrec_reference"][0] == configs["sasrec"][0]:
        sections = ["sasrec"]
    # Every check before any evaluation, so a refusal never leaves one of the two done.
    for section in sections:
        check_allowed(cfg, "sasrec", ROLE[section], configs[section][0])
        seeds = [int(s) for s in cfg[section]["seeds"]]
        missing = [
            checkpoint_name(cfg, section, s)
            for s in seeds
            if not (Path(checkpoint_dir) / checkpoint_name(cfg, section, s)).exists()
        ]
        if missing:  # every seed together, or none (8.3-i)
            raise FileNotFoundError(f"checkpoints missing: {missing}")
        for s in seeds:
            state = sasrec.load_checkpoint(Path(checkpoint_dir) / checkpoint_name(cfg, section, s))
            state = state["state"]
            c = cfg[section]
            if state["epoch"] < int(c["max_epochs"]) and state["bad"] < int(c["patience"]):
                raise RuntimeError(f"{checkpoint_name(cfg, section, s)}: training did not finish")
    results = []
    for section in sections:
        fns, used = {}, {}
        for seed in [int(s) for s in cfg[section]["seeds"]]:
            path = Path(checkpoint_dir) / checkpoint_name(cfg, section, seed)
            model, vocab = sasrec.load_best(cfg[section], ev, tr, path, device)
            fns[str(seed)] = sasrec.scorer(model, vocab, _popularity(cfg, tr), device)
            used[str(seed)] = {"file": path.name, "sha256_16": file_digest(path)}
        config = configs[section][1]
        results.append(
            evaluate_test(
                cfg, "sasrec", ROLE[section], config, fns, True, device, extra={"checkpoints": used}
            )
        )
    return results


GENRET_ROLE = {"genret_reference": "reference", "genret": "final"}


def _require_finished(cfg: dict, section: str, checkpoint_dir: Path, finished) -> None:
    """Every seed of a section has a checkpoint whose training finished (8.3-i: every seed
    together, or none: every seed with a validation record is listed), and the file is the one
    its validation record describes (its digest); `finished(state, c)` says when a run of
    section c has."""
    names = [checkpoint_name(cfg, section, int(s)) for s in cfg[section]["seeds"]]
    missing = [n for n in names if not (Path(checkpoint_dir) / n).exists()]
    if missing:
        raise FileNotFoundError(f"checkpoints missing: {missing}")
    key, folder = rung_config(cfg, section)[0], Path(cfg["paths"]["results_dir"]) / "valid"
    stem = f"{family(section)}-{key}-seed"
    validated = {int(p.stem[len(stem) :]) for p in folder.glob(f"{stem}*.json")}
    unlisted = sorted(validated - {int(s) for s in cfg[section]["seeds"]})
    if unlisted:
        raise RuntimeError(f"seeds {unlisted} of {key} were validated but are not listed")
    for n in names:
        path = Path(checkpoint_dir) / n
        state = torch.load(path, map_location="cpu", weights_only=False)
        if not finished(state["state"], cfg[section]):
            raise RuntimeError(f"{n}: training did not finish")
        record = Path(cfg["paths"]["results_dir"]) / "valid" / f"{Path(n).stem}.json"
        if not record.exists():
            raise FileNotFoundError(f"{n}: no validation record {record}")
        if json.loads(record.read_text()).get("checkpoint_sha256_16") != file_digest(path):
            raise RuntimeError(f"{n} is not the checkpoint its validation record describes")


def _require_expected(planned: dict, expect: dict | None) -> None:
    """The configurations about to be evaluated, by role, are those the caller named (their
    validation hashes): a section not yet frozen is never evaluated by mistake, which 8.3-i
    would leave no way to undo."""
    if expect is None:
        raise ValueError(f"name the configurations to be evaluated (expect): here {planned}")
    if planned != expect:
        raise ValueError(
            f"about to evaluate {planned}, expected {expect}: freeze the sections first"
        )


def _genret_sections(cfg: dict) -> list[str]:
    """The sections the generative test step evaluates: the reference size and the frozen
    configuration, or the latter alone if the two are one configuration."""
    keys = {s: rung_config(cfg, s)[0] for s in GENRET_SECTIONS}
    return ["genret"] if keys["genret_reference"] == keys["genret"] else list(GENRET_SECTIONS)


def genret_test_plan(cfg: dict) -> dict[str, str]:
    """What the generative test step evaluates: the validation hash of each role."""
    return {GENRET_ROLE[s]: rung_config(cfg, s)[0] for s in _genret_sections(cfg)}


def content_test_plan(cfg: dict) -> dict[str, str]:
    """What the content test step evaluates: {"final": its validation hash}."""
    return {"final": rung_config(cfg, "content")[0]}


def _decoder_finished(state: dict, c: dict) -> bool:
    return state["step"] >= int(c["max_steps"]) or state["bad"] >= int(c["patience"])


def _towers_finished(state: dict, c: dict) -> bool:
    return state["epoch"] >= int(c["max_epochs"]) or state["bad"] >= int(c["patience"])


def genret_test_scorer(path: Path, beams: int, device: str):
    """The scoring function of one trained decoder on the test period's catalogue: every item the
    model can name; histories read as the model can (8.8-i). Returns it and the number of items
    whose collision code lies beyond the model's, which no list holds."""
    model, codes = genret_train.load_best(path, device)
    readable, beyond = genret_train.readable_codes(codes, model.s.sizes)
    trie = Trie.build(readable, np.flatnonzero(~beyond), model.s.sizes).to(device)
    codes_t = torch.from_numpy(readable).to(device)
    return genret_train.scorer(model, codes_t, trie, beams, len(codes)), int(beyond.sum())


def run_genret_test(
    cfg: dict,
    checkpoint_dir: Path,
    device: str = "cpu",
    allow_heldout: bool = False,
    expect: dict | None = None,
) -> list[dict]:
    """The generative retriever's last step (8.3-i, 8.8-g): the reference-size and the frozen
    configuration, each with all its seeds, on the test period, once each and together. The beam
    search is constrained to the test period's catalogue (8.3-d, 8.8-e): every item the model can
    name (an item whose collision code lies beyond the model's cannot be listed, 8.8-i). If the
    two are one configuration, it is evaluated once, as the final one. A configuration already
    evaluated in the same role at the same commit is skipped, so that a run stopped between the
    two can be completed; any other earlier evaluation is refused by the guard. Cases are decoded
    `eval_chunk` at a time. On the ladder the rung is "generative"; each result also names the
    configuration's validation hash. `expect`, required: the validation hash of each role to be
    evaluated ({"reference": ..., "final": ...}); anything else is refused before any
    evaluation."""
    if not allow_heldout:
        raise HeldoutAccessError("the test period is evaluated only with allow_heldout=True")
    cfg = {**cfg, "_git": current_git(cfg)}  # read once: both roles log one commit
    _require_expected(genret_test_plan(cfg), expect)
    configs = {s: rung_config(cfg, s) for s in GENRET_SECTIONS}
    sections = _genret_sections(cfg)
    test_keys = {s: config_hash("generative", configs[s][1]) for s in sections}
    category, commit = cfg["data"]["category"], current_git(cfg)["commit"]
    done = {(e["config_hash"], e["role"]) for e in standing_evaluations(cfg)
            if (e["category"], e["rung"], e["commit"]) == (category, "generative", commit)}  # fmt: skip
    finished = [s for s in sections if (test_keys[s], GENRET_ROLE[s]) in done]
    for section in finished:
        print(f"{section}: configuration {test_keys[section]} already evaluated; skipped")
    sections = [s for s in sections if s not in finished]
    # Every check and every model before any evaluation, so that a refusal or a failure never
    # leaves one of the two done.
    for section in sections:
        check_allowed(cfg, "generative", GENRET_ROLE[section], test_keys[section])
        _require_finished(cfg, section, checkpoint_dir, _decoder_finished)
    built = {}
    for section in sections:
        fns, used = {}, {}
        for seed in [int(s) for s in cfg[section]["seeds"]]:
            path = Path(checkpoint_dir) / checkpoint_name(cfg, section, seed)
            fns[str(seed)], beyond = genret_test_scorer(path, int(cfg[section]["beams"]), device)
            used[str(seed)] = {"file": path.name, "sha256_16": file_digest(path),
                               "items_beyond_the_model": beyond}  # fmt: skip
        built[section] = fns, used
    results = []
    for section in sections:
        fns, used = built[section]
        valid_key, config = configs[section]
        extra = {"checkpoints": used, "valid_config_hash": valid_key}
        chunk = int(cfg[section]["eval_chunk"])
        results.append(
            evaluate_test(
                cfg, "generative", GENRET_ROLE[section], config, fns, True, device, extra, chunk
            )
        )
    return results


PRIOR_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # the βs of 8.11-e


def prior_sweep(
    cfg: dict,
    section: str,
    seed: int,
    checkpoint_dir: Path | None,
    device: str,
    betas: list[float],
    untrained: bool = False,
) -> dict:
    """Stage 0 of 8.11-e, with nothing trained: one list scored on all validation cases with
    the popularity rung's prior at every β. The list is a trained tower's kept model, from its
    checkpoint, or with `untrained` the text-neighbour list, its cosines taken over the
    section's temperature like a tower's. Returns the record: for each β the metrics and the
    breakdown by the target's training rows."""
    ev, c = cfg["eval"], cfg[section]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    cs = cases(ds, "valid", cap)
    days = int(cfg["popularity"]["days"])
    counts = window_counts(training(ds, cap), days, int(cfg["split"]["valid_start_ms"]))
    prior = torch.from_numpy(content.log_prior(counts).astype(np.float32)).to(device)
    vectors = load_embeddings(cfg)
    used: dict = {}
    if untrained:
        rung, fn = TEXT_NEIGHBOURS, text_neighbours_scorer(vectors, device)
        key, config = rung_config(cfg, TEXT_NEIGHBOURS)
    else:
        rung, name = "content", checkpoint_name(cfg, section, seed)
        path = Path(checkpoint_dir) / name
        text = torch.from_numpy(vectors.astype(np.float32)).to(device)
        fn = content.scorer(content.load_best(c, path, device, vectors), text, device)
        key, config = rung_config(cfg, section)
        used = {"checkpoint": name, "checkpoint_sha256_16": file_digest(path)}
    offsets = content.prior_offsets(c, prior, betas)
    results = evaluate_offsets(fn, ds, cs, ks, chunk, offsets, device, return_ranks=True)
    by_beta = {}
    for beta, out in zip(betas, results, strict=True):
        rows = error_slices(out["ranks"], ds, cs, ks)["target_training_rows"]
        by_beta[content.beta_key(beta)] = {
            "metrics": {k: v for k, v in out.items() if k != "ranks"},
            "target_training_rows": rows,
        }
    return {
        "experiment": "m2_prior_sweep",
        "rung": rung,
        "period": "valid",
        "category": cfg["data"]["category"],
        "config_hash": key,
        "config": config,
        **used,
        "prior": {"days": days, "temperature": float(c["temperature"]), "betas": list(betas)},
        "by_beta": by_beta,
        "hardware": hardware(device),
        **provenance(cfg, seed=None if untrained else seed),
    }


def write_prior_sweep(cfg: dict, record: dict) -> Path:
    """Named by the list and by the prior's window, which is no part of the list's hash."""
    name = f"{record['rung']}-{record['config_hash']}"
    name += f"-seed{record['seed']}" if record.get("seed") is not None else ""
    name += f"-days{record['prior']['days']}"
    return write_result(Path(cfg["paths"]["results_dir"]) / "prior" / f"{name}.json", record)


def window_term(tr, days: int, valid_start_ms: int) -> np.ndarray:
    """The term of 8.11-j that SASRec's and the decoder's scores may take, for every item of the
    table: the log of the item's add-one count in the popularity rung's window over its add-one
    count in the whole training period, which is the difference of the two add-one log shares
    less a constant that moves no rank. At most 0: 0 for an item whose training rows all lie in
    the window and for an item without any, and lower the more of an item's rows are older."""
    in_window, in_all = window_counts(tr, days, valid_start_ms), window_counts(tr, 0, 0)
    return np.log((in_window + 1.0) / (in_all + 1.0))


def _sasrec_term_scorer(model, vocab, fallback: np.ndarray, device: str, offset: np.ndarray):
    """SASRec's scoring function (`gvcr.m2.sasrec.scorer`) with `offset` [n_items] added to the
    model's score of every item it scores. A case with nothing to read is ranked by popularity
    (8.4-a) and does not take it; an item without a training row stays unlisted. Written here and
    not in gvcr.m2.sasrec: that module's source is part of the digest an unfinished SASRec run is
    resumed under, and the term is no part of training."""
    if offset.shape != fallback.shape or not np.isfinite(offset[vocab.item_of]).all():
        raise ValueError("offset must hold a finite value for every item with a training row")
    plain = sasrec.scorer(model, vocab, fallback, device)
    fallback_t = torch.from_numpy(fallback.astype(np.float32)).to(device)
    shift = torch.zeros(len(fallback), dtype=torch.float32, device=device)
    scored = torch.from_numpy(vocab.item_of).to(device)
    shift[scored] = torch.from_numpy(offset[vocab.item_of].astype(np.float32)).to(device)

    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        out = plain(history, hist_len)
        seq, _ = sasrec.encode(history, hist_len, vocab)
        nothing_to_read = torch.from_numpy(~(seq > 0).any(1)).to(device)
        out += shift  # in place, every case; -inf, an item without a training row, stays -inf
        out[nothing_to_read] = fallback_t  # and these cases get the popularity list back
        return out

    return score


def best_beta(betas: list[float], tried: list[dict], metric: str) -> float:
    """The β whose list does best by `metric` over all of the cases it was tried on, seen and
    unseen targets together (8.11-a); the smaller β on a tie. `tried`: each β's metrics, in the
    order of `betas`, which rise."""
    return betas[int(np.argmax([m["all"][metric] for m in tried]))]  # the first of the best


NOT_APART = 0.0003  # 8.11-a: a smaller difference between two configurations is not counted


def best_width(
    widths: list[int], tried: list[dict], metric: str, then_by: str, not_apart: float = NOT_APART
) -> int:
    """The beam width a decoder's lists are decoded with (8.11-d). `tried`: for each width of
    `widths`, which rise, the metrics of its list at the β that suits it. The widths whose
    `metric` over all cases is less than `not_apart` behind the best one are told apart by
    `then_by`, the recall of a whole list; a tie there goes to the narrower beam, which decodes
    in less time."""
    values = [m["all"][metric] for m in tried]
    level = [i for i, v in enumerate(values) if max(values) - v < not_apart]
    return widths[max(level, key=lambda i: (tried[i]["all"][then_by], -i))]


def beam_arguments(
    cfg: dict,
    section: str,
    seed: int,
    beam_widths: list[int] | tuple[int, ...] | None = None,
    beams: int | None = None,
) -> tuple[int | None, list[int] | None, int | None]:
    """What a scoring with the window's term is told about the beam (8.11-d), checked before
    anything is read or launched. Returns the run's own width, the widths its seed 0 chooses
    among (None: the run's own alone) and the width another seed is given; three None for
    SASRec, which has no beam."""
    if family(section) != "genret":
        if beam_widths is not None or beams is not None:
            raise ValueError("a beam width is the decoder's: SASRec has none")
        return None, None, None
    own, whole = int(cfg[section]["beams"]), max(int(k) for k in cfg["eval"]["ks"])
    if seed != 0:
        if beam_widths is not None or beams is None:
            raise ValueError(
                f"seed {seed} takes the beam width its seed 0 chose: pass beams (seed0_beams)"
            )
        return own, None, int(beams)
    if beams is not None:
        raise ValueError("seed 0 chooses its beam width: none is given to it")
    if beam_widths is None:
        return own, None, None
    widths = [int(w) for w in beam_widths]
    if not widths or any(b <= a for a, b in itertools.pairwise(widths)):
        raise ValueError("beam widths rise")
    if widths[0] < whole:
        raise ValueError(f"a beam holds a whole list of {whole} items")
    return own, widths, None


def _window_record_path(cfg: dict, section: str, seed: int) -> Path:
    """Where a kept model's scores with the window's term are recorded: named by the run and by
    the window, which is no part of a SASRec or decoder hash."""
    name = f"{family(section)}-{rung_config(cfg, section)[0]}-seed{seed}"
    return Path(cfg["paths"]["results_dir"]) / "window" / (
        f"{name}-days{int(cfg['popularity']['days'])}.json"
    )  # fmt: skip


def seed0_beta(cfg: dict, section: str) -> float:
    """The β a configuration's seed 0 chose, from its record: what its other seeds are scored at
    (8.11-j). Refused when that record is not here or did not choose."""
    path = _window_record_path(cfg, section, 0)
    if not path.exists():
        raise FileNotFoundError(f"no record of seed 0's beta at {path}: score seed 0 first")
    window = json.loads(path.read_text())["window"]
    if not window["chosen"]:
        raise ValueError(f"{path} does not hold a beta that seed 0 chose")
    return float(window["beta"])


def seed0_beams(cfg: dict, section: str) -> int | None:
    """The beam width a decoder configuration's seed 0 chose, from the record that holds its β:
    what its other seeds are decoded with (8.11-d). None for SASRec, which has no beam."""
    if family(section) != "genret":
        return None
    seed0_beta(cfg, section)  # the same record, refused for the same reasons
    path = _window_record_path(cfg, section, 0)
    width = json.loads(path.read_text())["window"].get("beams")
    if width is None:
        raise ValueError(f"{path} names no beam width")
    return int(width)


def follower_records(cfg: dict, section: str) -> list[Path]:
    """The window records of a configuration's seeds other than 0, which hold the β, and for a
    decoder the beam width, that its seed 0 chose when they were scored."""
    zero = _window_record_path(cfg, section, 0)
    others = zero.parent.glob(zero.name.replace("-seed0-", "-seed*-"))
    return sorted(p for p in others if p != zero)


def window_scores(
    cfg: dict,
    section: str,
    seed: int,
    checkpoint_dir: Path,
    device: str,
    betas: list[float] | tuple[float, ...] = PRIOR_BETAS,
    beta: float | None = None,
    beam_widths: list[int] | tuple[int, ...] | None = None,
    beams: int | None = None,
    not_apart: float = NOT_APART,
) -> dict:
    """8.11-j: the lists of a kept SASRec or decoder model with the window's term
    (`window_term`) added to its scores at a weight β.

    Seed 0 chooses β: every β of `betas` is scored on the cases the run selected on (the tenth
    of 8.9-d, or all validation cases), and `best_beta` keeps one. Every other seed is given the
    β its seed 0 chose (`seed0_beta`) and chooses nothing. All validation cases are then scored
    at that β and at 0, where the list is the run's own: "own" must repeat the run's record
    (`write_window_scores` checks it).

    The decoder's beam width (8.11-d). A run decodes with the width of its section, which is
    part of its name. With `beam_widths`, seed 0 also chooses the width its lists are decoded
    with: each width is decoded once on the cases the run selected on and scored at every β,
    takes the β that suits it, and `best_width` keeps one width, with `not_apart` as what is not
    counted as a difference. A wider beam is a longer list; the metrics read its first items,
    as many as a list holds, after the term has been added. Every other seed must be given the
    width its seed 0 chose (`beams`, from `seed0_beams`). "own" stays the run's own list, at
    its own width and β = 0; when another width was chosen, "without_term" is that width's list
    at β = 0. With each width the record keeps the seconds its beam search took on the
    selection cases ("decoding_seconds") and those of the whole scoring, the ranking at every β
    included ("seconds").

    A run that has not finished is refused: its kept model may still change. SASRec's cases
    with nothing to read, ranked by popularity, do not take the term. The decoder's listed items
    take it before they are ranked; its search is unchanged. Validation cases only. Returns the
    record."""
    ev, c, kind = cfg["eval"], cfg[section], family(section)
    if kind not in ("sasrec", "genret"):
        raise ValueError(f"the window's term is for SASRec and the decoder, not {section!r}")
    betas = [float(b) for b in betas]
    if not betas or betas[0] != 0.0 or any(b <= a for a, b in itertools.pairwise(betas)):
        raise ValueError("betas start at 0 and rise")
    if seed == 0 and beta is not None:
        raise ValueError("seed 0 chooses its beta: none is given to it")
    if seed != 0 and beta is None:
        raise ValueError(f"seed {seed} takes the beta its seed 0 chose: pass beta (seed0_beta)")
    if beta is not None and not float(beta) >= 0:
        raise ValueError("beta is not negative")
    cap, ks, select_on = int(ev["history_cap"]), [int(k) for k in ev["ks"]], ev["select"]
    own_width, widths, given = beam_arguments(cfg, section, seed, beam_widths, beams)
    name = checkpoint_name(cfg, section, seed)
    path = Path(checkpoint_dir) / name
    state = torch.load(path, map_location="cpu", weights_only=False)["state"]
    if not (_towers_finished if kind == "sasrec" else _decoder_finished)(state, c):
        raise RuntimeError(f"{name}: training did not finish")
    del state
    ds = load_dataset(cfg)
    tr = training(ds, cap)
    valid = cases(ds, "valid", cap)
    select = selection_cases(cfg, valid)
    days = int(cfg["popularity"]["days"])
    term = window_term(tr, days, int(cfg["split"]["valid_start_ms"]))
    if kind == "sasrec":
        model, vocab = sasrec.load_best(c, ev, tr, path, device)
        fallback, chunk = _popularity(cfg, tr), int(ev["case_chunk"])

        def scored(cs: Cases, weights: list[float], ranks: bool = False) -> list[dict]:
            # One scoring a weight: a case that falls back on popularity keeps its list.
            return [
                evaluate(_sasrec_term_scorer(model, vocab, fallback, device, w * term), ds, cs,
                         ks, chunk, device, return_ranks=ranks)
                for w in weights
            ]  # fmt: skip

        def scored_at(width: int | None):
            return scored, None
    else:
        model, codes = genret_train.load_best(path, device)
        chunk = int(c["eval_chunk"])
        term_t = torch.from_numpy(term.astype(np.float32)).to(device)

        def scored_at(width: int | None):
            decode = _genret_valid_scorer(model, codes, ds, width, device)
            spent = [0.0]  # seconds in the beam search, apart from the ranking

            @functools.wraps(decode)
            def fn(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
                started = time.perf_counter()
                out = decode(history, hist_len)
                if out.is_cuda:
                    torch.cuda.synchronize()  # the lists are there before the clock is read
                spent[0] += time.perf_counter() - started
                return out

            # A wider beam decodes fewer cases at once: no more beams in memory than the run's.
            at_once = max(1, min(chunk, chunk * own_width // width))

            def scored(cs: Cases, weights: list[float], ranks: bool = False) -> list[dict]:
                # One decoding for every weight: an item outside the list stays at -inf.
                offsets = torch.stack([w * term_t for w in weights])
                return evaluate_offsets(
                    fn, ds, cs, ks, at_once, offsets, device, return_ranks=ranks
                )

            return scored, spent

    def by_beta(tried: list[dict]) -> dict:
        return {content.beta_key(b): m for b, m in zip(betas, tried, strict=True)}

    selection = None
    width = own_width if given is None else given
    if beta is None:
        selection = {
            "on": "tenth" if select is not valid else "all",
            "cases": len(select),
            "metric": select_on,
        }
        if widths is None:
            tried = scored_at(width)[0](select, betas)
            beta, selection["by_beta"] = best_beta(betas, tried, select_on), by_beta(tried)
        else:  # the decoder's seed 0: each width at the β that suits it, then one width
            then_by, each = f"recall@{max(ks)}", {}
            for w in widths:
                started = time.perf_counter()
                scored, spent = scored_at(w)
                tried = scored(select, betas)  # decoded once, ranked at every β
                each[w] = {
                    "decoding_seconds": spent[0],
                    "seconds": time.perf_counter() - started,
                    "beta": best_beta(betas, tried, select_on),
                    "by_beta": by_beta(tried),
                }
            suited = [each[w]["by_beta"][content.beta_key(each[w]["beta"])] for w in widths]
            width = best_width(widths, suited, select_on, then_by, not_apart)
            beta = each[width]["beta"]
            selection |= {
                "by_beta": each[width]["by_beta"],  # the chosen width's
                "beam_widths": {str(w): each[w] for w in widths},
                "not_apart": float(not_apart),
                "then_by": then_by,
            }
    beta = float(beta)
    # All validation cases at β = 0 and at β; one decoding gives both.
    at_width = scored_at(width)[0](valid, [0.0] if beta == 0.0 else [0.0, beta], ranks=True)
    own, tuned, plain = at_width[0], at_width[-1], None
    if width != own_width:  # another width than the run's: its own list is decoded apart
        own, plain = scored_at(own_width)[0](valid, [0.0], ranks=True)[0], at_width[0]

    def block(out: dict) -> dict:
        rows = error_slices(out["ranks"], ds, valid, ks)["target_training_rows"]
        return {
            "metrics": {k: v for k, v in out.items() if k != "ranks"},
            "target_training_rows": rows,
        }

    key, config = rung_config(cfg, section)
    return {
        "experiment": "m2_window_term",
        "rung": kind,
        "section": section,
        "period": "valid",
        "category": cfg["data"]["category"],
        "config_hash": key,
        "config": config,
        "dataset": {"repo": REPO, "revision": REVISION},
        "checkpoint": name,
        "checkpoint_sha256_16": file_digest(path),
        "window": {
            "days": days,
            "beta": beta,
            "chosen": selection is not None,
            **({} if width is None else {"beams": width}),
        },
        **({"selection": selection} if selection else {}),
        **block(tuned),
        "own": block(own),
        **({} if plain is None else {"without_term": block(plain)}),
        "hardware": hardware(device),
        # Computed where the scoring runs: a container holds the code it was launched with.
        "code_digest": code_digest(*RECORD_CODE),
        **provenance(cfg, seed=seed),
    }


OWN_TOLERANCE = 1e-5  # between a run's record and its list scored again at β = 0


def _largest_difference(name: str, theirs: dict, ours: dict, other: str, differs: str) -> float:
    """The largest difference between two records' metrics of one list, over all, seen and
    unseen cases (another GPU can move a few cases of millions). Refused, in the words given,
    when they hold other metrics or differ by more than OWN_TOLERANCE."""
    largest = 0.0
    for part in ("all", "seen", "unseen"):
        if set(theirs[part]) != set(ours[part]):
            raise ValueError(f"{name}: {other} for {part} cases")
        for k in ours[part]:
            a, b = float(theirs[part][k]), float(ours[part][k])
            if math.isnan(a) and math.isnan(b):  # a part without cases
                continue
            if not abs(a - b) <= OWN_TOLERANCE:
                raise ValueError(f"{name}: {differs} in {part} {k}: {b} against {a}")
            largest = max(largest, abs(a - b))
    return largest


def check_window_scores(cfg: dict, record: dict) -> float:
    """What a record of `window_scores` must agree with before it is written, each refused with
    its reason; returns the largest difference between the list at β = 0 and the run's record.

    - The run's validation record is here, and the scored file is the checkpoint that record
      describes (its digest): a model that is not the one the run kept is not recorded under
      the run's name.
    - The list at β = 0 repeats the run's metrics, over all, seen and unseen cases, to within
      OWN_TOLERANCE (another GPU can move a few cases of millions).
    - A seed other than 0 was scored at the β its seed 0 chose, and a decoder's with the beam
      width its seed 0 chose.
    - Seed 0's record does not replace one whose β or beam width another seed's record follows:
      those seeds would be left at a choice that is no longer seed 0's."""
    section, seed = record["section"], int(record["seed"])
    name = f"{record['rung']}-{record['config_hash']}-seed{seed}"
    if record["config_hash"] != rung_config(cfg, section)[0]:
        raise ValueError(f"{name} is not a record of this configuration's {section!r}")
    run = Path(cfg["paths"]["results_dir"]) / "valid" / f"{name}.json"
    if not run.exists():
        raise FileNotFoundError(f"{name}: no validation record {run}: write the run's first")
    run_record = json.loads(run.read_text())
    if run_record.get("checkpoint_sha256_16") != record["checkpoint_sha256_16"]:
        raise RuntimeError(f"{name}: the scored file is not the checkpoint its run recorded")
    largest = _largest_difference(
        name, run_record["metrics"], record["own"]["metrics"],
        "the run's record holds other metrics",
        "the list at beta 0 differs from the run's record",
    )  # fmt: skip
    if seed != 0:
        chosen = seed0_beta(cfg, section)
        if record["window"]["chosen"] or float(record["window"]["beta"]) != chosen:
            raise ValueError(f"{name}: scored at another beta than the {chosen:g} seed 0 chose")
        width = seed0_beams(cfg, section)
        if width is not None and int(record["window"]["beams"]) != width:
            raise ValueError(f"{name}: decoded with another beam width than the {width} of seed 0")
    else:
        if not record["window"]["chosen"]:
            raise ValueError(f"{name}: seed 0 chooses its beta")
        mine = (float(record["window"]["beta"]), record["window"].get("beams"))
        for path in follower_records(cfg, section):
            theirs = json.loads(path.read_text())["window"]
            if (float(theirs["beta"]), theirs.get("beams")) != mine:
                raise ValueError(
                    f"{name}: {path.name} follows another beta or beam width of seed 0: "
                    "remove it and score that seed again"
                )
    return largest


def write_window_scores(cfg: dict, record: dict) -> Path:
    """A record of `window_scores` to <results_dir>/window/, once `check_window_scores` has
    passed; its largest difference from the run's record is kept as "own_against_run"."""
    record = {**record, "own_against_run": check_window_scores(cfg, record)}
    return write_result(_window_record_path(cfg, record["section"], int(record["seed"])), record)


def check_window_slices(cfg: dict, record: dict) -> float:
    """What an error analysis of a list with the window's term (`sasrec_slices` or
    `genret_slices` with `beta`) must agree with before it is written, each refused with its
    reason; returns the largest difference between its metrics and those of the seed's record of
    that list (`window_scores`).

    - That record is here, and the analysed file is the checkpoint it scored (its digest).
    - The window, the weight and, for a decoder, the beam width are the ones it was scored at.
    - The analysed list repeats its metrics, over all, seen and unseen cases, to within
      OWN_TOLERANCE: the breakdown is then one of the list that is reported."""
    section, seed = record["section"], int(record["seed"])
    name = f"{record['rung']}-{record['config_hash']}-seed{seed}"
    if record["config_hash"] != rung_config(cfg, section)[0]:
        raise ValueError(f"{name} is not an analysis of this configuration's {section!r}")
    if "window" not in record:
        raise ValueError(f"{name}: the analysis is of the run's own list, not of one with the term")
    path = _window_record_path(cfg, section, seed)
    if not path.exists():
        raise FileNotFoundError(f"{name}: no record of its list with the term at {path}")
    scored = json.loads(path.read_text())
    if scored["checkpoint_sha256_16"] != record["checkpoint_sha256_16"]:
        raise RuntimeError(f"{name}: the analysed file is not the checkpoint that was scored")
    for k in ("days", "beta", "beams"):
        mine, theirs = record["window"].get(k), scored["window"].get(k)
        if mine != theirs:
            raise ValueError(f"{name}: analysed at {k} {mine}, scored at {k} {theirs}")
    return _largest_difference(
        name, scored["metrics"], record["metrics"],
        "its record with the term holds other metrics",
        "the analysed list differs from its record with the term",
    )  # fmt: skip


def write_window_slices(cfg: dict, record: dict) -> Path:
    """An error analysis of a list with the window's term to <results_dir>/slices/, once
    `check_window_slices` has passed; its largest difference from the seed's record of that list
    is kept as "against_window_record"."""
    record = {**record, "against_window_record": check_window_slices(cfg, record)}
    return write_result(slices_record_path(cfg, record), record)


def _no_prior_on_the_test_period(cfg: dict) -> None:
    """The test paths score a content tower without its prior. Until they score it (8.11-g), a
    configuration with one is refused, before anything of the test period is read."""
    if cfg["content"].get("prior_betas") is not None:
        raise NotImplementedError("the test step does not score a content tower's prior yet")


def run_content_test(
    cfg: dict,
    checkpoint_dir: Path,
    device: str = "cpu",
    allow_heldout: bool = False,
    expect: dict | None = None,
) -> dict:
    """The content two-tower's last step (8.3-i, 8.8-g): the frozen configuration, all its seeds,
    on the test period, once. On the ladder the rung is "two_tower" (8.4); the result also names
    the configuration's validation hash. `expect`, required: {"final": its validation hash}, as
    for run_genret_test."""
    if not allow_heldout:
        raise HeldoutAccessError("the test period is evaluated only with allow_heldout=True")
    _no_prior_on_the_test_period(cfg)
    valid_key, config = rung_config(cfg, "content")
    _require_expected(content_test_plan(cfg), expect)
    check_allowed(cfg, "two_tower", "final", config_hash("two_tower", config))
    _require_finished(cfg, "content", checkpoint_dir, _towers_finished)
    vectors = load_embeddings(cfg)
    text = torch.from_numpy(vectors.astype(np.float32)).to(device)
    fns, used = {}, {}
    for seed in [int(s) for s in cfg["content"]["seeds"]]:
        path = Path(checkpoint_dir) / checkpoint_name(cfg, "content", seed)
        model = content.load_best(cfg["content"], path, device, vectors)
        fns[str(seed)] = content.scorer(model, text, device)
        used[str(seed)] = {"file": path.name, "sha256_16": file_digest(path)}
    extra = {"checkpoints": used, "valid_config_hash": valid_key}
    return evaluate_test(cfg, "two_tower", "final", config, fns, True, device, extra)


# The final test step of a category with no published number (Home_and_Kitchen, 8.3-i kind 2,
# 8.9-a): every rung's frozen configuration, its key on the ladder, scored on a Modal GPU.
FINAL_SECTIONS = ("popularity", "covisit", "sasrec", "content", "genret")
TEST_RUNG = {"popularity": "popularity", "covisit": "covisit", "sasrec": "sasrec",
             "content": "two_tower", "genret": "generative",
             TEXT_NEIGHBOURS: TEXT_NEIGHBOURS}  # fmt: skip
UNTRAINED = ("popularity", "covisit", TEXT_NEIGHBOURS)  # nothing fitted: no seed, no checkpoint


def final_test_plan(cfg: dict) -> dict[str, str]:
    """What the final test step evaluates: each rung's frozen configuration, by section, with
    its validation hash, and where the final step makes the reads of 8.11-f
    (gvcr.m2.heldout.extra_reads_allowed) the untrained text-neighbour list as a reference
    line. There is no reference-size evaluation on a category without a published number
    (8.3-i)."""
    line = (TEXT_NEIGHBOURS,) if heldout.extra_reads_allowed(cfg) else ()
    return {s: rung_config(cfg, s)[0] for s in (*FINAL_SECTIONS, *line)}


def seed0_prior_beta(cfg: dict, section: str) -> float:
    """The β a content configuration's seed 0 kept, from its validation record: what its other
    seeds are reported at and what its reported list adds (8.11-e). Refused when that record is
    not here, holds no prior, or reports seed 0 at another β than the one it kept."""
    key = rung_config(cfg, section)[0]
    path = Path(cfg["paths"]["results_dir"]) / "valid" / f"content-{key}-seed0.json"
    if not path.exists():
        raise FileNotFoundError(f"no validation record of seed 0 at {path}: its run comes first")
    prior = json.loads(path.read_text()).get("prior") or {}
    if "beta" not in prior or "best_beta" not in prior:
        raise ValueError(f"{path.name} holds no prior that its run kept")
    if float(prior["beta"]) != float(prior["best_beta"]):
        raise ValueError(f"{path.name} reports seed 0 at another beta than the one it kept")
    return float(prior["best_beta"])


def reported_scoring(cfg: dict, section: str) -> dict:
    """What a configuration's reported list adds to its model's scores, as its seed 0 chose it
    on validation: read from the validation records, where they are kept, and never typed
    (8.11-e, 8.11-j, 8.11-d). Every listed seed must have been validated with it. Refused
    otherwise, with the reason. Empty for a rung with nothing trained and for a model whose
    reported list is its own.

    - The content two-tower with a prior: {"prior": {"days", "beta"}}, the β its seed 0 kept
      (`seed0_prior_beta`); every listed seed's record reports at it.
    - SASRec and the decoder: {"window": {"days", "beta"}}, for a decoder with "beams": the
      weight of the window's term, and the beam width, of seed 0's record with the term; every
      listed seed has such a record at them, of the checkpoint its validation record describes.
      Without a record of seed 0 the list is the model's own, except where the final step makes
      the reads of 8.11-j (`gvcr.m2.heldout.extra_reads_allowed`): there every trained rung's
      seed 0 has chosen, and a missing record is refused instead of read as "no term"."""
    if section in UNTRAINED:
        return {}
    seeds, kind = [int(s) for s in cfg[section]["seeds"]], family(section)
    key, folder = rung_config(cfg, section)[0], Path(cfg["paths"]["results_dir"])
    days = int(cfg["popularity"]["days"])
    if kind == "content":
        if cfg[section].get("prior_betas") is None:
            return {}
        beta = seed0_prior_beta(cfg, section)
        for seed in seeds:
            path = folder / "valid" / f"content-{key}-seed{seed}.json"
            if not path.exists():
                raise FileNotFoundError(f"no validation record {path}")
            prior = json.loads(path.read_text()).get("prior") or {}
            if prior.get("beta") is None or prior.get("days") is None:
                raise ValueError(f"{path.name} holds no prior")
            if float(prior["beta"]) != beta or int(prior["days"]) != days:
                raise ValueError(f"{path.name} reports at another beta or window than seed 0's")
        return {"prior": {"days": days, "beta": beta}}
    zero = _window_record_path(cfg, section, 0)
    if not zero.exists():
        if heldout.extra_reads_allowed(cfg):
            raise FileNotFoundError(
                f"no record of the weight of the window's term that seed 0 of [{section}] chose "
                f"at {zero}: score seed 0 with the term first (8.11-j)"
            )
        return {}
    beta, beams = seed0_beta(cfg, section), seed0_beams(cfg, section)
    window = {"days": days, "beta": beta, **({} if beams is None else {"beams": beams})}
    digests = validated_digests(cfg, section)
    for seed in seeds:
        path = _window_record_path(cfg, section, seed)
        if not path.exists():
            raise FileNotFoundError(f"no record of seed {seed}'s list with the term at {path}")
        record = json.loads(path.read_text())
        mine = {k: record["window"].get(k) for k in ("days", "beta", "beams")}
        if mine != {k: window.get(k) for k in ("days", "beta", "beams")}:
            raise ValueError(f"{path.name} was scored at another window, weight or beam width")
        if record["checkpoint_sha256_16"] != digests[checkpoint_name(cfg, section, seed)]:
            raise RuntimeError(f"{path.name} is not of the checkpoint its run recorded")
    return {"window": window}


def planned_scoring(cfg: dict, plan: dict) -> dict:
    """`reported_scoring` of every section of a final step's plan that adds something."""
    return {s: added for s in plan if (added := reported_scoring(cfg, s))}


def well_formed_scoring(cfg: dict, sections: list[str], scoring: dict | None) -> dict:
    """What each scored section's reported list adds, as a scoring is told it (`scoring`, by
    section; a section it does not name adds nothing). The scoring cannot read the validation
    records, which are not where it runs: it refuses only what cannot be meant. A prior is the
    content two-tower's, at a β its run kept a pass for, and a tower trained with one is not
    scored without; the window's term is SASRec's and the decoder's; a beam width is the
    decoder's, and a decoder's term names one; the window is the popularity rung's."""
    scoring = dict(scoring or {})
    unknown = sorted(set(scoring) - {s for s in sections if s not in UNTRAINED})
    if unknown:
        raise ValueError(f"nothing is added to the scores of {unknown}: not trained, or not scored")
    days = int(cfg["popularity"]["days"])
    for section in sections:
        if section in UNTRAINED:
            continue
        added, kind = scoring.get(section) or {}, family(section)
        with_prior = kind == "content" and cfg[section].get("prior_betas") is not None
        if not added:
            if with_prior:
                raise ValueError(f"[{section}] trained with a prior: name the beta it is scored at")
            scoring.pop(section, None)
            continue
        wanted = "prior" if kind == "content" else "window"
        if list(added) != [wanted] or not with_prior and kind == "content":
            raise ValueError(f"[{section}] takes a {wanted} and nothing else: {added}")
        term = added[wanted]
        keys = {"days", "beta", "beams"} if kind == "genret" else {"days", "beta"}
        if set(term) != keys or int(term["days"]) != days or not float(term["beta"]) >= 0:
            raise ValueError(f"[{section}]: {term} is not a {wanted} of {days} days with {keys}")
        if kind == "content" and float(term["beta"]) not in map(float, cfg[section]["prior_betas"]):
            raise ValueError(f"[{section}] kept no pass at beta {term['beta']}")
        if kind == "genret" and int(term["beams"]) < 1:
            raise ValueError(f"[{section}]: a beam holds at least one item")
    return scoring


def final_evaluations(cfg: dict, plan: dict, scoring: dict) -> list[tuple[str, str, str, dict]]:
    """Every evaluation the final step makes, in the plan's order: the section, its rung and
    role in the held-out log, and the configuration that log entry holds (8.3-i). `scoring`:
    what each section's reported list adds to its model's scores (`planned_scoring`). A section
    that adds something is evaluated twice: its list as reported, whose configuration names
    what is added ("final"), and the same models' list with a weight of 0 ("without_term":
    SASRec's and the decoder's lists without the window's term, the decoder's at the same beam
    width; the content two-tower's pass kept on content alone). At a weight of 0 the two are one
    list, evaluated once. The untrained list is a reference line."""
    out = []
    for section in plan:
        rung, config = TEST_RUNG[section], rung_config(cfg, section)[1]
        if section == TEXT_NEIGHBOURS:
            out.append((section, rung, "reference_line", config))
            continue
        added = scoring.get(section)
        if not added:
            out.append((section, rung, "final", config))
            continue
        ((kind, term),) = added.items()
        out.append((section, rung, "final", {**config, "scoring": added}))
        if term["beta"] != 0.0:
            plain = {kind: {**term, "beta": 0.0}}
            out.append((section, rung, "without_term", {**config, "scoring": plain}))
    return out


def validated_digests(cfg: dict, section: str) -> dict[str, str]:
    """Each listed seed's checkpoint name and the digest its validation record gives it; refused
    when a seed was validated and is not listed, or a listed seed has no record (8.3-i: every
    seed together)."""
    key, folder = rung_config(cfg, section)[0], Path(cfg["paths"]["results_dir"]) / "valid"
    stem = f"{family(section)}-{key}-seed"
    validated = {int(p.stem[len(stem) :]) for p in folder.glob(f"{stem}*.json")}
    listed = [int(s) for s in cfg[section]["seeds"]]
    unlisted = sorted(validated - set(listed))
    if unlisted:
        raise RuntimeError(f"seeds {unlisted} of {key} were validated but are not listed")
    out = {}
    for seed in listed:
        record = folder / f"{stem}{seed}.json"
        if not record.exists():
            raise FileNotFoundError(f"no validation record {record}")
        out[checkpoint_name(cfg, section, seed)] = json.loads(record.read_text())[
            "checkpoint_sha256_16"
        ]
    return out


def score_final_tests(
    cfg: dict,
    sections: list[str],
    digests: dict[str, str],
    checkpoint_dir: Path,
    device: str,
    allow_heldout: bool = False,
    scoring: dict | None = None,
) -> dict:
    """The scoring part of the final test step, with no log: the caller
    (gvcr.m2.launch.test_remote) checks before and records after, and logs the launch first.
    Before any test-period row is read, every checkpoint is checked (its training finished, and
    it is the file its validation record describes, `digests`) and every scoring function is
    built; then each section is scored on every test case, every seed, with the matrix-product
    precision it trained with.

    `scoring`: what each section's reported list adds to its model's scores, as the caller read
    it from the validation records (`planned_scoring`; here only `well_formed_scoring` is asked
    of it). Such a section is scored as that list ("per_seed") and with a weight of 0
    ("without_term"), as `final_evaluations` names the two:

    - SASRec: its scores with the window's term at the frozen weight, and its own. Two scorings:
      a case with nothing to read is ranked by popularity and takes no term.
    - The decoder: decoded once with the frozen beam width; the listed items take the term
      before they are ranked, and the same beams without it are the second list.
    - The content two-tower: the pass kept at the frozen β with its prior at that β, and the
      pass kept on content alone without a prior."""
    if not allow_heldout:
        raise HeldoutAccessError("the test period is evaluated only with allow_heldout=True")
    added = well_formed_scoring(cfg, sections, scoring)  # refused first, if not well formed
    for section in sections:
        if section in UNTRAINED:
            continue
        done = _decoder_finished if family(section) == "genret" else _towers_finished
        for seed in [int(s) for s in cfg[section]["seeds"]]:
            name = checkpoint_name(cfg, section, seed)
            path = Path(checkpoint_dir) / name
            if not path.exists():
                raise FileNotFoundError(f"checkpoint missing: {name}")
            state = torch.load(path, map_location="cpu", weights_only=False)["state"]
            if not done(state, cfg[section]):
                raise RuntimeError(f"{name}: training did not finish")
            if file_digest(path) != digests.get(name):
                raise RuntimeError(f"{name} is not the checkpoint its validation record describes")
    ev = cfg["eval"]
    cap, ks = int(ev["history_cap"]), [int(k) for k in ev["ks"]]
    tr = training(load_dataset(cfg), cap)
    start = int(cfg["split"]["valid_start_ms"])

    def two_scorings(final, plain, chunk: int):
        """A seed's two lists from two scoring functions; `plain` None: the final list alone."""

        def run(ds, cs) -> dict:
            out = {"final": evaluate(final, ds, cs, ks, chunk, device)}
            if plain is not None:
                out["without_term"] = evaluate(plain, ds, cs, ks, chunk, device)
            return out

        return run

    def one_decoding(fn, offsets: torch.Tensor, chunk: int):
        """A decoder seed's two lists from one beam search: the term's row, and a row of 0."""

        def run(ds, cs) -> dict:
            plain, final = evaluate_offsets(fn, ds, cs, ks, chunk, offsets, device)
            return {"final": final, "without_term": plain}

        return run

    built = {}
    for section in sections:  # every scoring function, before the test period is read
        runs, used, chunk = {}, {}, int(ev["case_chunk"])
        named = added.get(section, {})
        if section in UNTRAINED:
            runs["-"] = two_scorings(_scorer(cfg, section, tr, device), None, chunk)
            built[section] = runs, used
            continue
        c, kind = cfg[section], family(section)
        window = named.get("window")
        if window is not None:
            term = window_term(tr, int(window["days"]), start)
        if kind == "content":
            vectors = load_embeddings(cfg)
            text = torch.from_numpy(vectors.astype(np.float32)).to(device)
            prior, prior_t = content_prior(cfg, section, tr), None
            if prior is not None:
                prior_t = torch.from_numpy(prior.astype(np.float32)).to(device)
        for seed in [int(s) for s in c["seeds"]]:
            path = Path(checkpoint_dir) / checkpoint_name(cfg, section, seed)
            used[str(seed)] = {"file": path.name, "sha256_16": file_digest(path)}
            if kind == "sasrec":
                model, vocab = sasrec.load_best(c, ev, tr, path, device)
                fallback = _popularity(cfg, tr)
                plain = sasrec.scorer(model, vocab, fallback, device)
                if window is None:
                    runs[str(seed)] = two_scorings(plain, None, chunk)
                    continue
                shifted = float(window["beta"]) * term
                final = _sasrec_term_scorer(model, vocab, fallback, device, shifted)
                runs[str(seed)] = two_scorings(final, plain if window["beta"] else None, chunk)
            elif kind == "content":
                if not named:
                    fn = content.scorer(content.load_best(c, path, device, vectors), text, device)
                    runs[str(seed)] = two_scorings(fn, None, chunk)
                    continue
                beta = float(named["prior"]["beta"])
                tower = (c, path, vectors, text, prior_t, device)
                final = _content_prior_scorer(*tower, beta)
                alone = _content_prior_scorer(*tower, 0.0) if beta else None
                runs[str(seed)] = two_scorings(final, alone, chunk)
            else:
                own = int(c["beams"])
                width = own if window is None else int(window["beams"])
                fn, beyond = genret_test_scorer(path, width, device)
                used[str(seed)]["items_beyond_the_model"] = beyond
                # A wider beam decodes fewer cases at once: no more beams in memory than the run's.
                chunk = max(1, min(int(c["eval_chunk"]), int(c["eval_chunk"]) * own // width))
                if window is None or not window["beta"]:
                    runs[str(seed)] = two_scorings(fn, None, chunk)
                    continue
                term_t = torch.from_numpy(term.astype(np.float32)).to(device)
                offsets = torch.stack([0.0 * term_t, float(window["beta"]) * term_t])
                runs[str(seed)] = one_decoding(fn, offsets, chunk)
        built[section] = runs, used
    ds = load_dataset(cfg, allow_heldout=True)
    cs = cases(ds, "test", cap)
    out = {}
    for section in sections:
        runs, used = built[section]
        precision = cfg.get(section, {}).get("matmul_precision", "highest")
        torch.set_float32_matmul_precision(str(precision))
        lists = {s: run(ds, cs) for s, run in runs.items()}
        out[section] = {"per_seed": {s: m["final"] for s, m in lists.items()}, "checkpoints": used}
        if any("without_term" in m for m in lists.values()):
            out[section]["without_term"] = {s: m["without_term"] for s, m in lists.items()}
    return {"sections": out, "hardware": hardware(device)}


def score_launched_tests(
    cfg: dict,
    plan: dict,
    digests: dict[str, str],
    scoring: dict | None,
    checkpoint_dir: Path,
    device: str,
) -> dict:
    """The final test step as its container runs it (gvcr.m2.modal_app.test_scores). Before any
    read, the configuration there must be the one the caller planned, each section's validation
    hash (`plan`). `scoring` is what each section's reported list adds to its scores, as the
    caller read it from the validation records, which the container does not have. Then
    `score_final_tests`."""
    if final_test_plan(cfg) != plan:
        raise RuntimeError(f"the configuration here is not the plan {plan}")
    return score_final_tests(
        cfg, list(plan), digests, checkpoint_dir, device, allow_heldout=True, scoring=scoring
    )
