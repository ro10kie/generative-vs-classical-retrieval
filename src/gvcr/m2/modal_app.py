"""Modal front end of milestone 2: SASRec training on a GPU (docs/design.md, 8.4).

    uv run modal run src/gvcr/m2/modal_app.py::upload   # prints the upload command; run it once
    uv run python scripts/m2_sasrec.py valid ...         # spawns `train_sasrec` below

The container runs the same package code as local runs, with the configuration's data folder
pointed at <volume>/m2. Git is not available in the container, so the caller passes its commit in
and writes the result files locally. Checkpoints are committed to the volume after every epoch,
so a preempted run resumes where it stopped.
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "gvcr-m2"
VOLUME = "gvcr-data"  # shared with milestone 1, which keeps its files at the volume's root
REMOTE = "/data"
REMOTE_M2 = f"{REMOTE}/m2"
TIMEOUT_S = 3 * 3600

REPO = Path(__file__).resolve().parents[3]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(REPO), extra_options="--no-dev")
    .add_local_dir(str(REPO / "configs"), "/root/configs")
    .add_local_python_source("gvcr")
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
app = modal.App(APP_NAME, image=image)


def remote_overrides(overrides: dict) -> dict:
    return {**overrides, "paths": {"data_dir": REMOTE_M2, "results_dir": f"{REMOTE_M2}/results"}}


@app.function(gpu="L4", cpu=2.0, memory=8192, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def train_sasrec(config: str, overrides: dict, section: str, seed: int) -> dict:
    """Train one seed of a SASRec configuration and score the validation cases after every
    epoch (gvcr.m2.runs.train_sasrec_valid). The GPU type is set by the caller with
    `train_sasrec.with_options(gpu=...)`."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.runs import train_sasrec_valid

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    return train_sasrec_valid(
        cfg, section, seed, "cuda", Path(REMOTE_M2) / "checkpoints", after_checkpoint=volume.commit
    )


@app.local_entrypoint()
def upload(category: str = "Video_Games") -> None:
    """Print the command that copies the processed tables of a category to the volume (a few
    MB; run it yourself). The split files and the metadata are not uploaded."""
    src = f"data/m2/processed/{category}"
    print(f"uv run modal volume put {VOLUME} {src} /m2/processed/{category}")
