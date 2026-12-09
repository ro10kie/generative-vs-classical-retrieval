"""Modal front end of milestone 2: SASRec, generative-retriever and content two-tower training on
a GPU (docs/design.md, 8.4 and 8.8), and the data steps of a category that does not fit the
laptop (8.9-a).

    uv run modal run src/gvcr/m2/modal_app.py::upload   # prints the upload command; run it once
    uv run python scripts/m2_prepare.py --modal ...      # calls `prepare_data` below
    uv run python scripts/m2_embed.py --modal ...        # calls `embed_data`
    uv run python scripts/m2_sasrec.py valid ...         # spawns `train_sasrec`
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
    # hnswlib is built from source here, by default for the CPU of the machine that builds the
    # image (-march=native), which need not be the CPU it runs on. It is built for x86-64-v3
    # (AVX2, FMA) instead, which current x86 server CPUs run; the timing campaign records the
    # CPU's flags with its rows (checkpoint 4's ANN rows, 8.12-d).
    # setuptools compiles C++ with CXXFLAGS (not CFLAGS), which replace the interpreter's own
    # flags: hence -DNDEBUG -O3 restated.
    .env({"HNSWLIB_NO_NATIVE": "1", "CXXFLAGS": "-DNDEBUG -O3 -march=x86-64-v3"})
    .uv_sync(str(REPO), extra_options="--no-dev")
    .add_local_dir(str(REPO / "configs"), "/root/configs")
    .add_local_python_source("gvcr")
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
app = modal.App(APP_NAME, image=image)


def remote_overrides(overrides: dict, subdir: str = "") -> dict:
    """The configuration's folders pointed at the volume; `subdir`, a folder of its own there
    (a check that must not touch what training reads)."""
    data = f"{REMOTE_M2}/{subdir}" if subdir else REMOTE_M2
    return {**overrides, "paths": {"data_dir": data, "results_dir": f"{data}/results"}}


@app.function(cpu=16.0, memory=131072, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def prepare_data(config: str, overrides: dict, subdir: str = "") -> dict:
    """Download the category's pinned split and metadata files into the volume, then convert,
    check and count them (gvcr.m2.prepare.prepare), with memory the laptop lacks (8.9-a). Returns
    the record, for the caller to write, and the reads of the test period for counts, for the
    caller to log here (8.3-i)."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.download import download_category
    from gvcr.m2.prepare import prepare

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides, subdir))
    fetched = download_category(Path(cfg["paths"]["data_dir"]), cfg["data"]["category"])
    volume.commit()
    reads: list[str] = []
    record = prepare(cfg, log=reads.append)
    volume.commit()
    return {"record": record, "test_period_reads": reads, "files": fetched}


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def embed_data(config: str, overrides: dict, subdir: str = "") -> dict:
    """Encode every item's text on a GPU, in float32 without TF32 (gvcr.m2.text.embed_items),
    into the volume, after `prepare_data`. Returns the record, for the caller to write."""
    import os

    import torch

    from gvcr.config import load_config
    from gvcr.m2.download import ENCODER, download_model
    from gvcr.m2.text import embed_items

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides, subdir))
    download_model(Path(cfg["paths"]["data_dir"]), ENCODER)
    torch.set_float32_matmul_precision("highest")  # float32 products, as on the laptop CPU
    torch.backends.cudnn.allow_tf32 = False
    record = embed_items(cfg, device="cuda")
    volume.commit()
    return {**record, "gpu": torch.cuda.get_device_name(), "matmul_precision": "highest"}


@app.function(cpu=16.0, memory=49152, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def fit_codes(config: str, overrides: dict, section: str, seed: int, device: str = "cpu") -> dict:
    """Fit one seed's tokenizer of a generative configuration on a CPU container and keep its
    semantic IDs on the volume (gvcr.m2.runs.genret_codes), where that seed's training runs read
    them. Returns how the validation catalogue's codes fill the code space. An RQ-VAE is trained
    on `device`: the caller adds a GPU with `with_options` and passes "cuda"."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.harness import catalogue, load_dataset
    from gvcr.m2.runs import collision_groups, genret_codes

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    ds = load_dataset(cfg)
    codes, stats = genret_codes(cfg, section, seed, ds, device)  # an RQ-VAE trains on `device`
    volume.commit()
    return {**stats, "collision_group_sizes": collision_groups(codes, catalogue(ds, "valid"))}


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def baseline_valid(
    config: str, overrides: dict, rung: str, slices: bool = False, on_tenth: bool = False
) -> dict:
    """Popularity or co-visitation on the validation cases, ranked on a GPU: a category whose
    catalogue the laptop cannot rank in reasonable time (8.9-a). Returns the record's payload
    (gvcr.m2.runs.baseline_valid_payload); the caller writes it."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.runs import baseline_valid_payload

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    return baseline_valid_payload(cfg, rung, slices, "cuda", on_tenth)


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def slices_valid(
    config: str,
    overrides: dict,
    section: str,
    seed: int,
    beta: float | None = None,
    beams: int | None = None,
) -> dict:
    """The error analysis of one trained seed on all validation cases (8.3-e), from its
    checkpoint on the volume, on a GPU with the matrix-product precision it trained with
    (gvcr.m2.runs: sasrec_slices, genret_slices, content_slices). `beta`, and for a decoder
    `beams`: the analysis of the list with the window's term instead of the run's own (8.11-j,
    8.11-d), as the configuration's seed 0 chose them. Returns the record; the caller checks and
    writes it."""
    import os

    import torch

    from gvcr.config import load_config
    from gvcr.m2.runs import content_slices, family, genret_slices, sasrec_slices

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    torch.set_float32_matmul_precision(str(cfg[section].get("matmul_precision", "highest")))
    fn = {"sasrec": sasrec_slices, "genret": genret_slices, "content": content_slices}
    term = {k: v for k, v in (("beta", beta), ("beams", beams)) if v is not None}
    return fn[family(section)](cfg, section, seed, Path(REMOTE_M2) / "checkpoints", "cuda", **term)


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=TIMEOUT_S, volumes={REMOTE: volume})
def prior_valid(
    config: str, overrides: dict, section: str, seed: int, betas: list[float], untrained: bool
) -> dict:
    """One list scored on all validation cases with the prior at every β (8.11-e, stage 0;
    gvcr.m2.runs.prior_sweep). Returns the record; the caller writes it."""
    import os

    import torch

    from gvcr.config import load_config
    from gvcr.m2.runs import prior_sweep

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    # The untrained list is scored as its own record is (gvcr.m2.modal_app.baseline_valid).
    precision = "highest" if untrained else cfg[section].get("matmul_precision", "highest")
    torch.set_float32_matmul_precision(str(precision))
    return prior_sweep(cfg, section, seed, Path(REMOTE_M2) / "checkpoints", "cuda", betas,
                       untrained)  # fmt: skip


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=6 * 3600, volumes={REMOTE: volume})
def window_valid(
    config: str,
    overrides: dict,
    section: str,
    seed: int,
    beta: float | None,
    beam_widths: list[int] | None = None,
    beams: int | None = None,
    not_apart: float | None = None,
) -> dict:
    """A kept SASRec or decoder model's lists with the window's term (8.11-j;
    gvcr.m2.runs.window_scores), from its checkpoint on the volume, on a GPU with the
    matrix-product precision it trained with. `beam_widths`, `beams`, `not_apart`: the decoder's
    beam width (8.11-d), chosen by seed 0 and given to the others. Returns the record; the
    caller checks and writes it. A copy is kept on the volume, unchecked
    (results/window_kept/): a caller that ended before the call returned can still check and
    write it (gvcr.m2.runs.write_window_scores), without scoring again."""
    import json
    import os

    import torch

    from gvcr.config import load_config
    from gvcr.m2.runs import window_scores

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    torch.set_float32_matmul_precision(str(cfg[section].get("matmul_precision", "highest")))
    record = window_scores(
        cfg, section, seed, Path(REMOTE_M2) / "checkpoints", "cuda", beta=beta,
        beam_widths=beam_widths, beams=beams,
        **({} if not_apart is None else {"not_apart": not_apart}),
    )  # fmt: skip
    try:  # the copy is a convenience: failing to keep it must not cost the scoring
        kept = Path(REMOTE_M2) / "results" / "window_kept"
        kept.mkdir(parents=True, exist_ok=True)
        name = f"{record['rung']}-{record['config_hash']}-seed{seed}.json"
        (kept / name).write_text(json.dumps(record))
        volume.commit()
    except Exception as e:  # noqa: BLE001
        print(f"the record was not kept on the volume: {type(e).__name__}: {e}", flush=True)
    return record


@app.function(gpu="H100", cpu=8.0, memory=131072, timeout=6 * 3600, volumes={REMOTE: volume})
def test_scores(
    config: str,
    overrides: dict,
    plan: dict,
    digests: dict,
    launch_id: str,
    scoring: dict | None = None,
) -> dict:
    """The scoring part of the final test step on a GPU (gvcr.m2.runs.score_final_tests), for a
    caller that has run every guard, logged the launch, and records and logs the results
    (gvcr.m2.launch.test_remote). `scoring`: what each section's reported list adds to its
    model's scores, as the caller read it from the validation records
    (gvcr.m2.runs.planned_scoring), which are not on the volume. The scores are also kept on
    the volume with the launch, its plan, its scoring and its commit (`kept_scores`), so that a
    caller that stopped can record them."""
    import json
    import os

    from gvcr.config import load_config
    from gvcr.m2.runs import score_launched_tests

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    # Before any read: the image holds the configuration planned.
    out = score_launched_tests(cfg, plan, digests, scoring, Path(REMOTE_M2) / "checkpoints", "cuda")
    keep = {"launch_id": launch_id, "plan": plan, "scoring": scoring or {},
            "git": overrides["_git"], **out}  # fmt: skip
    try:  # the copy is for a caller that stopped: failing to keep it must not cost the scoring
        path = Path(cfg["paths"]["results_dir"]) / "test_scores" / f"{launch_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(keep, default=str))
        volume.commit()
    except Exception as e:  # noqa: BLE001
        print(f"the scores were not kept on the volume: {type(e).__name__}: {e}", flush=True)
    return keep


@app.function(cpu=1.0, memory=2048, timeout=600, volumes={REMOTE: volume})
def kept_scores(launch_id: str) -> dict | None:
    """The scores a launch of the final test step kept on the volume, or None if it has not
    finished (or failed)."""
    import json

    volume.reload()
    path = Path(REMOTE_M2) / "results" / "test_scores" / f"{launch_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


@app.function(gpu="H100!", cpu=(8.0, 8.0), memory=65536, timeout=4 * 3600, volumes={REMOTE: volume})
def latency_campaign(
    config: str,
    overrides: dict,
    scoring: dict,
    digests: dict,
    launch_id: str,
    headline: bool = False,
    ann_ef: int | None = None,
) -> dict:
    """Checkpoint 4's timing campaign in one container (gvcr.m2.latency.run_campaign), on the
    validation cases, from the checkpoints on the volume. The caller sets the GPU, the cores and
    the memory from `[latency]` (`with_options`); "H100!" keeps Modal from running an H100
    request on an H200, and a (request, limit) pair of cores caps the CPU at what is paid for.
    A copy of the record is kept on the volume (results/latency_kept/), so that a caller that
    stopped can still write it (`kept_latency`)."""
    import json
    import os

    from gvcr.config import load_config
    from gvcr.m2.latency import run_campaign

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    record = run_campaign(cfg, Path(REMOTE_M2) / "checkpoints", "cuda", scoring, digests,
                          headline=headline, ann_ef=ann_ef)  # fmt: skip
    record |= {"launch_id": launch_id, "git": overrides["_git"]}
    try:  # the copy is for a caller that stopped: failing to keep it must not cost the record
        path = Path(cfg["paths"]["results_dir"]) / "latency_kept" / f"{launch_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, default=float))
        volume.commit()
    except Exception as e:  # noqa: BLE001
        print(f"the record was not kept on the volume: {type(e).__name__}: {e}", flush=True)
    return record


@app.function(gpu="H100!", cpu=(8.0, 8.0), memory=65536, timeout=3600, volumes={REMOTE: volume})
def latency_profile(
    config: str, overrides: dict, scoring: dict, digests: dict, rungs: list
) -> dict:
    """The profile of decoding (gvcr.m2.latency.run_profile, 8.12-e): where each rung spends a
    batch, on the GPU the caller sets; with `rungs` ["compare"], one step of the optimisation
    instead (gvcr.m2.latency.run_compare). Returns the record; the caller writes it."""
    import os

    from gvcr.config import load_config
    from gvcr.m2.latency import run_profile

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    if rungs == ["compare"]:  # one step of the optimisation: rung 2 against rung 1
        from gvcr.m2.latency import run_compare

        return run_compare(cfg, Path(REMOTE_M2) / "checkpoints", scoring, digests)
    return run_profile(cfg, Path(REMOTE_M2) / "checkpoints", scoring, digests, rungs)


@app.function(cpu=4.0, memory=8192, timeout=4 * 3600, volumes={REMOTE: volume})
def download_images(config: str, overrides: dict, urls: list, items: list | None = None) -> dict:
    """Fetch the main images of `items` (default all) into the volume and keep the manifest
    there (gvcr.m2.images, 8.12-g); returns the manifest. `urls`: every item's main image's
    address, read from the metadata by the caller."""
    import json
    import os

    from gvcr.config import load_config
    from gvcr.m2 import images

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    manifest = images.download_images(urls, images.images_root(cfg), items)
    if items is None:  # the whole download: its manifest is what the encoding reads
        (images.images_root(cfg) / "manifest.json").write_text(json.dumps(manifest))
    volume.commit()
    return manifest


@app.function(gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={REMOTE: volume})
def embed_images(config: str, overrides: dict) -> dict:
    """Download the pinned CLIP files into the volume, then encode every item's main image
    (gvcr.m2.images.embed_images, 8.12-g) from the download's manifest; the vectors are kept on
    the volume. Decoding and resizing the pictures runs on the cores; the GPU encodes them."""
    import json
    import os

    import torch

    from gvcr.config import load_config
    from gvcr.m2 import images
    from gvcr.m2.download import IMAGE_ENCODER, download_model

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides(overrides))
    fetched = download_model(Path(cfg["paths"]["data_dir"]), IMAGE_ENCODER)
    volume.commit()
    manifest = json.loads((images.images_root(cfg) / "manifest.json").read_text())
    torch.set_float32_matmul_precision("highest")  # float32 products, as the text vectors
    record = images.embed_images(cfg, manifest, device="cuda")
    volume.commit()
    return {**record, "model_files": fetched, "gpu": torch.cuda.get_device_name(),
            "matmul_precision": "highest"}  # fmt: skip


@app.function(cpu=1.0, memory=2048, timeout=600, volumes={REMOTE: volume})
def kept_latency(launch_id: str) -> dict | None:
    """The record a timing campaign kept on the volume, or None if it has not finished."""
    import json

    volume.reload()
    path = Path(REMOTE_M2) / "results" / "latency_kept" / f"{launch_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


@app.function(gpu="H100", cpu=4.0, memory=32768, timeout=6 * 3600, volumes={REMOTE: volume})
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


@app.function(gpu="H100", cpu=4.0, memory=65536, timeout=6 * 3600, volumes={REMOTE: volume})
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


@app.function(gpu="H100", cpu=4.0, memory=32768, timeout=6 * 3600, volumes={REMOTE: volume})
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
