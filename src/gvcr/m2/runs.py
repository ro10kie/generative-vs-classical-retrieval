"""Run functions of milestone 2's first three rungs: what scripts/m2_*.py and notebooks/m2_*
call. Each writes a result file with its configuration, seed and commit (CLAUDE.md, section 7):
validation results to <results_dir>/valid/, test-period results only through gvcr.m2.heldout.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.config import config_hash, load_config
from gvcr.m2 import genret_train, sasrec
from gvcr.m2.baselines import (
    covisitation,
    covisitation_scorer,
    popularity,
    popularity_scorer,
)
from gvcr.m2.download import ENCODER, REPO, REVISION
from gvcr.m2.harness import (
    HeldoutAccessError,
    cases,
    catalogue,
    error_slices,
    evaluate,
    load_dataset,
    training,
)
from gvcr.m2.heldout import check_allowed, evaluate_test
from gvcr.m2.text import load_embeddings
from gvcr.m2.tokenizer import semantic_ids
from gvcr.provenance import code_digest, file_digest, provenance, write_result

SASREC_SECTIONS = ("sasrec_reference", "sasrec")
GENRET_SECTIONS = ("genret_reference", "genret")
# Which seeds run, where, and how many cases are decoded at once are not the configuration.
NOT_PART_OF_A_MODEL = {"seeds", "gpu", "eval_chunk"}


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


def _write_valid(cfg: dict, rung: str, payload: dict, seed: int | None = None) -> Path:
    key, config = rung_config(cfg, rung)
    name = f"{rung.replace('_reference', '')}-{key}" + (f"-seed{seed}" if seed is not None else "")
    record = {
        "experiment": "m2_valid",
        "rung": rung.replace("_reference", ""),
        "period": "valid",
        "category": cfg["data"]["category"],
        "config_hash": key,
        "config": config,
        "dataset": {"repo": REPO, "revision": REVISION},
        **payload,
        "code_digest": code_digest(
            "m2/harness",
            "m2/baselines",
            "m2/sasrec",
            "m2/runs",
            "m2/tokenizer",
            "m2/genret",
            "m2/beam",
            "m2/genret_train",
            "m2/text",
        ),
        **provenance(cfg, seed=seed),
    }
    if "hardware" not in record:  # a run on this machine; a remote run records its own
        record["hardware"] = {"device": "cpu", "machine": record["environment"]["machine"]}
    return write_result(Path(cfg["paths"]["results_dir"]) / "valid" / f"{name}.json", record)


def _popularity(cfg: dict, tr) -> np.ndarray:
    return popularity(tr, int(cfg["popularity"]["days"]), int(cfg["split"]["valid_start_ms"]))


def _scorer(cfg: dict, rung: str, tr):
    pop = _popularity(cfg, tr)
    if rung == "popularity":
        return popularity_scorer(pop)
    c = cfg["covisit"]
    nb = covisitation(tr, int(c["window"]), float(c["distance_decay"]), int(c["top_k"]))
    return covisitation_scorer(nb, float(c["recency_decay"]), pop)


def run_baseline_valid(cfg: dict, rung: str, slices: bool = False) -> Path:
    """Popularity or co-visitation on the validation cases, as configured."""
    ev = cfg["eval"]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    tr = training(ds, cap)
    cs = cases(ds, "valid", cap)
    out = evaluate(_scorer(cfg, rung, tr), ds, cs, ks, chunk, return_ranks=slices)
    payload = {"metrics": {k: v for k, v in out.items() if k != "ranks"}}
    if slices:
        payload["slices"] = error_slices(out["ranks"], ds, cs, ks)
    return _write_valid(cfg, rung, payload)


def run_baseline_test(cfg: dict, rung: str, allow_heldout: bool = False) -> dict:
    """The final configuration of popularity or co-visitation on the test period (8.3-i)."""
    _, config = rung_config(cfg, rung)
    tr = training(load_dataset(cfg), int(cfg["eval"]["history_cap"]))
    return evaluate_test(
        cfg, rung, "final", config, {"-": _scorer(cfg, rung, tr)}, allow_heldout=allow_heldout
    )


def checkpoint_name(cfg: dict, section: str, seed: int) -> str:
    key, _ = rung_config(cfg, section)
    family = "genret" if section in GENRET_SECTIONS else "sasrec"
    return f"{family}-{key}-seed{seed}.pt"


def genret_codes(cfg: dict, section: str, seed: int, ds=None) -> tuple[np.ndarray, dict]:
    """Every item's semantic ID from the seed's tokenizer, fitted on the items with a training
    row; the validation catalogue is numbered first (8.8-b)."""
    c = cfg[section]
    ds = ds or load_dataset(cfg)
    return semantic_ids(
        load_embeddings(cfg),
        ds.item_seen,
        catalogue(ds, "valid"),
        int(c["levels"]),
        int(c["codebook"]),
        seed,
        int(c["kmeans_iter"]),
    )


def train_genret_valid(
    cfg: dict, section: str, seed: int, device: str, checkpoint_dir: Path, after_checkpoint=None
) -> dict:
    """Fit the seed's tokenizer, train one seed of a generative configuration ("genret_reference"
    or "genret") and select it on validation; the caller writes the record."""
    ev = cfg["eval"]
    cap = int(ev["history_cap"])
    ds = load_dataset(cfg)
    codes, tokenizer_stats = genret_codes(cfg, section, seed, ds)
    out = genret_train.train(
        cfg[section],
        ev,
        codes,
        training(ds, cap).examples,
        ds,
        cases(ds, "valid", cap),
        np.flatnonzero(catalogue(ds, "valid")),
        seed,
        device,
        Path(checkpoint_dir) / checkpoint_name(cfg, section, seed),
        after_checkpoint,
    )
    return {
        "section": section,
        "checkpoint": checkpoint_name(cfg, section, seed),
        "hardware": hardware(device),
        "tokenizer": tokenizer_stats,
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
    out = sasrec.train(
        cfg[section],
        ev,
        tr,
        ds,
        cases(ds, "valid", cap),
        seed,
        device,
        Path(checkpoint_dir) / checkpoint_name(cfg, section, seed),
        _popularity(cfg, tr),
        after_checkpoint,
    )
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


def sasrec_slices(cfg: dict, section: str, seed: int, checkpoint_dir: Path, device: str) -> dict:
    """Error analysis of one trained seed on the validation cases (8.3-e), from its checkpoint,
    written to <results_dir>/slices/. Its metrics are those of the training run's best epoch,
    computed again here (on another device, they may differ in the last digits)."""
    ev = cfg["eval"]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    tr = training(ds, cap)
    cs = cases(ds, "valid", cap)
    name = checkpoint_name(cfg, section, seed)
    model, vocab = sasrec.load_best(cfg[section], ev, tr, Path(checkpoint_dir) / name, device)
    fn = sasrec.scorer(model, vocab, _popularity(cfg, tr), device)
    out = evaluate(fn, ds, cs, ks, chunk, device, return_ranks=True)
    key, config = rung_config(cfg, section)
    record = {
        "experiment": "m2_valid_slices",
        "rung": "sasrec",
        "period": "valid",
        "config_hash": key,
        "config": config,
        "checkpoint": name,
        "metrics": {k: v for k, v in out.items() if k != "ranks"},
        "slices": error_slices(out["ranks"], ds, cs, ks),
        "hardware": hardware(device),
        **provenance(cfg, seed=seed),
    }
    write_result(
        Path(cfg["paths"]["results_dir"]) / "slices" / f"sasrec-{key}-seed{seed}.json", record
    )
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
