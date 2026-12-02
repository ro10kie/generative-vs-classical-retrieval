"""Modal front end: run package functions on a large CPU container (docs/design.md, section 6.0).

    uv run modal run src/gvcr/modal_app.py::upload          # once: show the upload commands
    uv run python scripts/run_gbdt.py valid --modal         # calls `remote` below

The container runs the same package code as local runs, with the configuration's data folder
pointed at the `gvcr-data` volume. Git is not available in the container, so the caller records
its own commit and passes it in; result files are written by the caller, locally.
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "gvcr"
VOLUME = "gvcr-data"
REMOTE_DATA = "/data"
CPU = 16.0  # physical cores
MEMORY_MB = 131_072
TIMEOUT_S = 6 * 3600

REPO = Path(__file__).resolve().parents[2]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO), extra_options="--no-dev")
    .add_local_dir(str(REPO / "configs"), "/root/configs")
    .add_local_python_source("gvcr")
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
app = modal.App(APP_NAME, image=image)


@app.function(cpu=CPU, memory=MEMORY_MB, timeout=TIMEOUT_S, volumes={REMOTE_DATA: volume})
def remote(task: str, config: str, overrides: dict, dev: bool = False) -> dict:
    """Run one task with the configuration at `config` (a path under configs/)."""
    import os

    from gvcr import runs
    from gvcr.config import load_config

    os.chdir("/root")
    overrides = {
        **overrides,
        "paths": {"data_dir": REMOTE_DATA, "results_dir": f"{REMOTE_DATA}/results"},
    }
    cfg = load_config(config, overrides=overrides)
    try:
        if task == "candidate_recall":
            return runs.run_candidate_recall(cfg, dev=dev)
        if task == "gbdt_valid":
            return runs.run_gbdt_valid(cfg, dev=dev, write=False)
        if task == "tower_sequences":
            which = ("valid_train", "valid_eval", "full_train", "valid_visible", "kaggle_test")
            return {w: len(runs.tower_sequences(cfg, w)) for w in which}
        if task == "gbdt_kaggle":
            # The record is made at the start, in the container (environment, start time), with
            # the git state the caller passed in.
            record = runs.gbdt_submission_record(cfg)
            path = runs.make_gbdt_submission(cfg, write_sidecar=False)
            return {"path": str(path), "record": record}
        raise ValueError(f"unknown task {task}")
    finally:
        volume.commit()  # keep caches built in this run


@app.function(gpu="L40S", cpu=4.0, memory=24_576, timeout=TIMEOUT_S, volumes={REMOTE_DATA: volume})
def train_tower(config: str, overrides: dict, seed: int, data: str = "valid") -> dict:
    """Train and score one two-tower run on a GPU (the GPU type is chosen by the caller with
    `train_tower.with_options(gpu=...)`): "valid" trains on the validation split's training
    weeks and scores the validation week; "full" trains on all four weeks only. Checkpoints go
    to the volume after every write, so a preempted run resumes where it stopped."""
    import os

    from gvcr import runs
    from gvcr.config import load_config

    os.chdir("/root")
    volume.reload()
    overrides = {
        **overrides,
        "paths": {"data_dir": REMOTE_DATA, "results_dir": f"{REMOTE_DATA}/results"},
    }
    cfg = load_config(config, overrides=overrides)
    ckpt_dir = Path(REMOTE_DATA) / "checkpoints"
    if data == "full":
        return runs.run_two_tower_full_train(
            cfg, seed, "cuda", ckpt_dir, after_checkpoint=volume.commit
        )
    return runs.run_two_tower_valid(cfg, seed, "cuda", ckpt_dir, after_checkpoint=volume.commit)


@app.function(gpu="L40S", cpu=4.0, memory=24_576, timeout=TIMEOUT_S, volumes={REMOTE_DATA: volume})
def tower_test(config: str, overrides: dict, allow_heldout: bool = False) -> dict:
    """The one test-week evaluation of the four-week models (gvcr.runs.run_two_tower_test). The
    test week must have been copied to the volume for it; the caller logs the use locally."""
    import os

    from gvcr import runs
    from gvcr.config import load_config

    os.chdir("/root")
    volume.reload()
    overrides = {
        **overrides,
        "paths": {"data_dir": REMOTE_DATA, "results_dir": f"{REMOTE_DATA}/results"},
    }
    cfg = load_config(config, overrides=overrides)
    try:
        return runs.run_two_tower_test(
            cfg, "cuda", Path(REMOTE_DATA) / "checkpoints", allow_heldout=allow_heldout
        )
    finally:
        volume.commit()


@app.function(gpu="L40S", cpu=4.0, memory=24_576, timeout=TIMEOUT_S, volumes={REMOTE_DATA: volume})
def tower_topk(config: str, overrides: dict, mode: str) -> dict:
    """Two-tower top lists for the GBDT's sessions ("valid" or "kaggle"), written to the
    volume's cache for the GBDT runs on CPU containers."""
    import os

    from gvcr import runs
    from gvcr.config import load_config

    os.chdir("/root")
    volume.reload()
    overrides = {
        **overrides,
        "paths": {"data_dir": REMOTE_DATA, "results_dir": f"{REMOTE_DATA}/results"},
    }
    cfg = load_config(config, overrides=overrides)
    try:
        return runs.run_tower_topk(cfg, mode, "cuda", Path(REMOTE_DATA) / "checkpoints")
    finally:
        volume.commit()


@app.local_entrypoint()
def upload() -> None:
    """Print the commands that copy the processed data to the volume (run them yourself; they
    upload about 3 GB). The held-out test week is not among them: it was copied once, logged, for the one test-week evaluation (docs/design.md, 4.5)."""
    files = ["processed/train.parquet", "processed/kaggle_test.parquet", "processed/stats.json"]
    files += [
        f"processed/valid/{n}.parquet"
        for n in ("train", "valid_full", "valid_visible", "valid_labels")
    ]
    for f in files:
        print(f"uv run modal volume put {VOLUME} data/{f} /{f}")
