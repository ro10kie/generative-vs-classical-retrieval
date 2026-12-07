"""Modal front end of milestone 2: SASRec, generative-retriever and content two-tower training on
a GPU (docs/design.md, 8.4 and 8.8).

    uv run modal run src/gvcr/m2/modal_app.py::upload   # prints the upload command; run it once
    uv run python scripts/m2_sasrec.py valid ...         # spawns `train_sasrec` below
    uv run python scripts/m2_genret.py valid ...         # spawns `train_genret`
    uv run python scripts/m2_content.py valid ...        # spawns `train_content`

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


@app.function(gpu="H100", cpu=2.0, memory=8192, timeout=TIMEOUT_S, volumes={REMOTE: volume})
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


@app.function(gpu="H100", cpu=4.0, memory=16384, timeout=6 * 3600, volumes={REMOTE: volume})
def train_genret(config: str, overrides: dict, section: str, seed: int) -> dict:
    """Fit one seed's tokenizer, train the decoder and select it on validation
    (gvcr.m2.runs.train_genret_valid); the GPU type is set by the caller."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.runs import train_genret_valid

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    return train_genret_valid(
        cfg, section, seed, "cuda", Path(REMOTE_M2) / "checkpoints", after_checkpoint=volume.commit
    )


@app.function(gpu="H100", cpu=4.0, memory=16384, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def train_content(config: str, overrides: dict, section: str, seed: int) -> dict:
    """Train one seed of the content two-tower and select it on validation
    (gvcr.m2.runs.train_content_valid); the GPU type is set by the caller."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.runs import train_content_valid

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    return train_content_valid(
        cfg, section, seed, "cuda", Path(REMOTE_M2) / "checkpoints", after_checkpoint=volume.commit
    )


@app.local_entrypoint()
def upload(category: str = "Video_Games") -> None:
    """Print the commands that copy what training reads to the volume: the processed tables and
    the item text vectors (about 90 MB on Video_Games). The split files, the metadata and the
    user table are not uploaded."""
    for name in ("interactions.parquet", "items.parquet", "conversion.json", "item_text_emb.npy"):
        src = f"data/m2/processed/{category}/{name}"
        print(f"uv run modal volume put {VOLUME} {src} /m2/processed/{category}/{name}")
