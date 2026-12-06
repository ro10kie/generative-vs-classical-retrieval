"""Launch SASRec runs on Modal and write their result files here, with this checkout's commit.
Front ends: scripts/m2_sasrec.py and notebooks/m2_03_sasrec.ipynb.

Every (variant, seed) is its own GPU container, all in parallel. A variant is a set of overrides
of the configuration's SASRec section; the empty variant is the section as written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from gvcr.config import load_config
from gvcr.m2.runs import train_sasrec_valid, write_sasrec_valid
from gvcr.provenance import git_state


def wait_for(call):
    """The spawned call's result. A dropped connection to Modal is retried: the remote run
    keeps going, and giving up here would lose its result."""
    while True:
        try:
            return call.get()
        except modal.exception.ConnectionError as e:
            print(f"connection to Modal lost ({e}); polling again in 30 s", flush=True)
            time.sleep(30)


def run_valid(
    config: str,
    section: str,
    variants: list[dict],
    seeds: list[int] | None = None,
    smoke: bool = False,
    gpu: str | None = None,
) -> list[Path]:
    """Train and score every variant and seed on the validation cases: on Modal GPUs, or for the
    smoke stand-in on the local CPU (numbers never reported)."""
    jobs = []
    for variant in variants:
        cfg = load_config(config, smoke=smoke, overrides={section: variant} if variant else None)
        for seed in seeds if seeds is not None else [int(s) for s in cfg[section]["seeds"]]:
            jobs.append((variant, seed, cfg))
    paths = []
    if smoke:
        for variant, seed, cfg in jobs:
            out = train_sasrec_valid(
                cfg, section, seed, "cpu", Path(cfg["paths"]["data_dir"]) / "checkpoints"
            )
            paths.append(write_sasrec_valid(cfg, section, seed, out))
        return paths

    from gvcr.m2.modal_app import app, train_sasrec

    state = git_state()
    with app.run():
        calls = []
        for variant, seed, cfg in jobs:
            fn = train_sasrec.with_options(gpu=gpu or cfg[section]["gpu"])
            overrides = {"_git": state, **({section: variant} if variant else {})}
            calls.append((variant, seed, cfg, fn.spawn(config, overrides, section, seed)))
        failed = []
        for variant, seed, cfg, call in calls:
            try:
                out = wait_for(call)
            # A remote run can fail with any exception; one failure must not stop the others,
            # which leaving the app would.
            except Exception as e:  # noqa: BLE001
                failed.append(f"{json.dumps(variant)} seed {seed}: {type(e).__name__}: {e}")
                print(f"FAILED {failed[-1]}", flush=True)
                continue
            path = write_sasrec_valid({**cfg, "_git": state}, section, seed, out)
            m = out["metrics"]["all"]
            print(
                f"{json.dumps(variant)} seed {seed}: epoch {out['best_epoch']} of {out['epochs']}, "
                f"ndcg@10 {m['ndcg@10']:.4f} recall@50 {m['recall@50']:.4f} -> {path}",
                flush=True,
            )
            paths.append(path)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(calls)} runs failed: {failed}")
    return paths
