"""Launch two-tower jobs on Modal and write their result files here, with this checkout's commit.
Front ends: scripts/run_two_tower.py and notebooks m1_04 / m1_05.

Variants (docs/design.md, section 6.1-b): base = in-batch only; logq = + logQ; mixed = + uniform
negatives; full = both, all with 8,192 uniform negatives and a session's own targets among its
in-batch negatives, as in the ablation; final = the configuration file as frozen (full with
32,768 and a session's own targets left out of its in-batch negatives, 6.1-f).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from gvcr.config import _merge, config_hash, load_config
from gvcr.paths import Paths
from gvcr.provenance import git_state, write_result
from gvcr.runs import TOWER_SECTIONS

VARIANTS = {
    "base": {"logq": False, "n_uniform": 0, "reject_session_targets": False},
    "logq": {"logq": True, "n_uniform": 0, "reject_session_targets": False},
    "mixed": {"logq": False, "n_uniform": 8192, "reject_session_targets": False},
    "full": {"logq": True, "n_uniform": 8192, "reject_session_targets": False},
    "final": {},
}
ABLATION = ["base", "logq", "mixed", "full"]


def variant_overrides(name: str, extra: dict | None = None) -> dict:
    """Overrides for a variant; `extra` (for example --set) wins over the variant's settings."""
    return _merge({"two_tower": VARIANTS[name]}, extra or {})


def wait_for(call):
    """The spawned call's result. A dropped connection to Modal is retried: the remote run
    keeps going, and giving up here would lose its result."""
    while True:
        try:
            return call.get()
        except modal.exception.ConnectionError as e:
            print(f"connection to Modal lost ({e}); polling again in 30 s", flush=True)
            time.sleep(30)


def build_sequences(config: str, extra: dict | None = None) -> dict:
    """Build every click-sequence cache on a Modal CPU container."""
    from gvcr.modal_app import app, remote

    with app.run():
        return remote.remote("tower_sequences", config, {"_git": git_state(), **(extra or {})})


def make_topk(config: str, mode: str, extra: dict | None = None) -> dict:
    """Two-tower top lists for the GBDT's sessions ("valid" or "kaggle"), on a Modal GPU."""
    from gvcr.modal_app import app, tower_topk

    with app.run():
        return tower_topk.remote(config, {"_git": git_state(), **(extra or {})}, mode)


def train_and_score(
    config: str,
    variants: list[str],
    seeds: list[int] | None = None,
    extra: dict | None = None,
    data: str = "valid",
    gpu: str | None = None,
) -> list[Path]:
    """One Modal GPU job per (variant, seed), in parallel. data "valid": train on the
    validation split's training weeks, score the validation week, write
    results/<split>/valid/two_tower-<config>-seed<k>.json; "full": train the frozen
    configuration on all four weeks, write results/<split>/train/<checkpoint>.json."""
    from gvcr.modal_app import app, train_tower

    if data == "full" and variants != ["final"]:
        raise ValueError("four-week training is for the frozen configuration only")
    state = git_state()  # recorded once, before the runs
    jobs = []
    for name in variants:
        overrides = variant_overrides(name, extra)
        cfg = load_config(config, overrides=overrides)
        for seed in seeds if seeds is not None else list(cfg["two_tower"]["seeds"]):
            jobs.append((name, seed, cfg, overrides, gpu or cfg["two_tower"]["gpu"]))
    paths = []
    with app.run():
        calls = [
            (
                name,
                seed,
                cfg,
                train_tower.with_options(gpu=g).spawn(config, {**o, "_git": state}, seed, data),
            )
            for name, seed, cfg, o, g in jobs
        ]
        for name, seed, cfg, call in calls:
            out = wait_for(call)
            out["config_source"] = cfg["_source"]
            results = Paths.from_config(cfg).results
            if data == "full":
                path = results / "train" / out["checkpoint"].replace(".pt", ".json")
                write_result(path, out)
                print(f"{name} seed {seed}: losses {out['epoch_losses']} -> {path}")
            else:
                key = config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS})
                path = results / "valid" / f"two_tower-{key}-seed{seed}.json"
                write_result(path, out)
                recall = {d: round(m["recall"], 4) for d, m in out["metrics"].items()}
                print(f"{name} seed {seed}: {json.dumps(recall)} -> {path}")
            paths.append(path)
    return paths


def score_test_week(config: str, extra: dict | None = None, allow_heldout: bool = False) -> Path:
    """The one test-week evaluation of the frozen configuration's four-week models
    (docs/design.md, 4.5), on a Modal GPU. Guarded, and refused once the rung has a test-week
    result; the use is logged here."""
    from gvcr.heldout import HeldoutAccessError, log_use, require
    from gvcr.modal_app import app, tower_test

    require(allow_heldout, "score_test_week")
    overridden = set(extra or {}) - {"_git"}
    if overridden:  # the configuration file as frozen; paths too, or the check below moves
        raise ValueError(f"the test-week evaluation takes no overrides ({sorted(overridden)})")
    cfg = load_config(config, overrides=extra or {})
    done = sorted((Paths.from_config(cfg).results / "test").glob("two_tower-*.json"))
    if done:  # a configuration frozen after that evaluation gets no test-week number
        raise HeldoutAccessError(
            f"the two-tower rung has had its test-week evaluation ({done[0].name}); the test "
            "week is scored once per rung (docs/design.md, 4.5)"
        )
    state = git_state()
    with app.run():
        out = tower_test.remote(config, {"_git": state, **(extra or {})}, allow_heldout=True)
    out["config_source"] = cfg["_source"]
    path = Paths.from_config(cfg).results / "test" / f"two_tower-{out['config_hash']}.json"
    write_result(path, out)
    log_use(
        {**cfg, "_git": state},
        "two_tower_test_week",
        {"result": str(path), "metrics": out["metrics"], "checkpoints": out["checkpoints"]},
    )
    print(json.dumps(out["metrics"], indent=1))
    return path


# ---- Front-end entry points: the smoke sample runs locally, the full data on Modal ----


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def prepare_sequences(config: str, smoke: bool = False) -> dict:
    """Click-sequence caches: locally for the smoke sample, on Modal otherwise."""
    if not smoke:
        return build_sequences(config)
    from gvcr.runs import tower_sequences

    cfg = load_config(config, smoke=True)
    return {w: len(tower_sequences(cfg, w)) for w in ("valid_train", "valid_eval")}


def run_validation(
    config: str,
    variants: list[str],
    seeds: list[int] | None = None,
    smoke: bool = False,
    extra: dict | None = None,
) -> list[Path]:
    """Train and score variants on the validation split: on Modal GPUs, or for the smoke sample
    locally (writing results under the smoke results folder, never reported). `extra`: further
    overrides, as --set gives them."""
    if not smoke:
        return train_and_score(config, variants, seeds, extra)
    from gvcr.runs import run_two_tower_valid

    paths = []
    for name in variants:
        cfg = load_config(config, smoke=True, overrides=variant_overrides(name, extra))
        p = Paths.from_config(cfg)
        for seed in seeds if seeds is not None else list(cfg["two_tower"]["seeds"]):
            out = run_two_tower_valid(cfg, seed, _device(), p.data / "checkpoints")
            key = config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS})
            paths.append(
                write_result(p.results / "valid" / f"two_tower-{key}-seed{seed}.json", out)
            )
    return paths


def run_ann(config: str, smoke: bool = False, checkpoint: Path | None = None) -> Path:
    """HNSW against exact search on the local CPU (gvcr.runs.run_ann_valid), on a validation
    checkpoint copied from the volume (or, for the smoke sample, trained by run_validation)."""
    from gvcr.modal_app import VOLUME
    from gvcr.runs import run_ann_valid, tower_checkpoint_name

    cfg = load_config(config, smoke=smoke)
    p = Paths.from_config(cfg)
    name = tower_checkpoint_name(cfg, int(cfg["ann"]["model_seed"]))
    ckpt = checkpoint or p.data / "checkpoints" / name
    if not ckpt.exists():
        raise FileNotFoundError(
            f"{ckpt} is missing; copy it from the volume first:\n"
            f"    uv run modal volume get {VOLUME} /checkpoints/{name} {ckpt}"
        )
    out = run_ann_valid(cfg, ckpt)
    return write_result(p.results / "valid" / f"ann-{out['config_hash']}.json", out)


def run_click_slices(
    config: str,
    smoke: bool = False,
    variant: str = "final",
    seeds: list[int] | None = None,
    checkpoint: Path | None = None,
    extra: dict | None = None,
) -> list[Path]:
    """Click recall by kind of target on the local CPU (gvcr.runs.run_click_slices_valid), one
    result file per seed, on validation checkpoints copied from the volume (or, for the smoke
    sample, trained by run_validation). `checkpoint` names one file directly, for a model stored
    under another name; it needs `variant` to give that model's settings and exactly one seed.
    `extra`: further overrides, as --set gives them."""
    from gvcr.modal_app import VOLUME
    from gvcr.runs import run_click_slices_valid, tower_checkpoint_name

    cfg = load_config(config, smoke=smoke, overrides=variant_overrides(variant, extra))
    p = Paths.from_config(cfg)
    seeds = seeds if seeds is not None else list(cfg["two_tower"]["seeds"])
    if checkpoint is not None and len(seeds) != 1:
        raise ValueError("a checkpoint file is one model: give its one seed")
    files = {
        seed: checkpoint or p.data / "checkpoints" / tower_checkpoint_name(cfg, seed)
        for seed in seeds
    }
    missing = [f for f in files.values() if not f.exists()]
    if missing:
        commands = "\n".join(
            f"    uv run modal volume get {VOLUME} /checkpoints/{f.name} {f}" for f in missing
        )
        raise FileNotFoundError(
            f"checkpoints missing; copy them from the volume first:\n{commands}\n"
            "A model trained before checkpoints were named by their training settings is stored "
            "under the `checkpoint` name in its result file: pass that file as the checkpoint."
        )
    paths = []
    for seed, ckpt in files.items():
        out = run_click_slices_valid(cfg, ckpt, seed)
        name = f"click_slices-{out['config_hash']}-seed{seed}.json"
        paths.append(write_result(p.results / "valid" / name, out))
    return paths
