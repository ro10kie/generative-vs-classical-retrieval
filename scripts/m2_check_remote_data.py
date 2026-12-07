"""A check of the data path on Modal (docs/design.md, 8.9-a), not an experiment: run on
Video_Games in a folder of its own on the volume (/m2/verify), so nothing that training reads is
touched, does it give what the laptop gave?

- the record's checks and counts against results/m2/dataset/Video_Games.json;
- the three tables' contents against data/m2/processed/Video_Games/;
- the text vectors encoded on the GPU in float32 against the laptop's (on the volume since
  checkpoint 2), and the semantic IDs of the decoder's tokenizer (seed 0) from each.

It writes no result file. Its reads of the test period for counts are logged (8.3-i).

    uv run python scripts/m2_check_remote_data.py
"""

import hashlib
import json
from pathlib import Path

import modal
import polars as pl

from gvcr.m2.launch import embed_remote, prepare_remote
from gvcr.m2.modal_app import REMOTE, image, remote_overrides, volume

SUBDIR = "verify"
CATEGORY = "Video_Games"
TABLES = ("interactions", "items", "users")

app = modal.App("gvcr-m2-check", image=image)


def table_digest(path: Path) -> str:
    """The table's content as CSV text, hashed: the same on any platform."""
    return hashlib.sha256(pl.read_parquet(path).write_csv().encode()).hexdigest()[:16]


@app.function(cpu=4.0, memory=16384, timeout=1800, volumes={REMOTE: volume})
def compare_remote() -> dict:
    import os

    import numpy as np

    from gvcr.config import load_config
    from gvcr.m2.runs import genret_codes
    from gvcr.m2.text import load_embeddings

    os.chdir("/root")
    volume.reload()
    main = load_config("configs/m2.toml", overrides=remote_overrides({}))
    check = load_config("configs/m2.toml", overrides=remote_overrides({}, SUBDIR))
    processed = Path(check["paths"]["data_dir"]) / "processed" / CATEGORY
    digests = {t: table_digest(processed / f"{t}.parquet") for t in TABLES}
    cpu, gpu = load_embeddings(main), load_embeddings(check)
    cosine = (cpu * gpu).sum(1) / np.linalg.norm(cpu, axis=1) / np.linalg.norm(gpu, axis=1)
    codes_cpu, _ = genret_codes(main, "genret", 0)
    codes_gpu, _ = genret_codes(check, "genret", 0)
    return {
        "tables": digests,
        "vectors_bitwise_equal": bool(np.array_equal(cpu, gpu)),
        "vectors_max_abs_difference": float(np.abs(cpu - gpu).max()),
        "vectors_min_cosine": float(cosine.min()),
        "items_with_other_semantic_id_seed0": int((codes_cpu != codes_gpu).any(1).sum()),
        "items": len(cpu),
    }


def main() -> None:
    local = json.loads(Path(f"results/m2/dataset/{CATEGORY}.json").read_text())
    remote = prepare_remote("configs/m2.toml", subdir=SUBDIR)["record"]
    same = {
        "checks_failed_rows": remote["conversion"]["checks_failed_rows"]
        == local["conversion"]["checks_failed_rows"],
        "site_comparison": remote["conversion"]["site_comparison"]
        == local["conversion"]["site_comparison"],
        **{k: remote[k] == local[k] for k in ("case_counts", "history_check", "item_text")},
        "specgr_comparison": remote["specgr_comparison"] == local["specgr_comparison"],
    }
    order = {k: abs(remote["item_order"][k] - local["item_order"][k]) for k in local["item_order"]}
    embedded = embed_remote("configs/m2.toml", subdir=SUBDIR)
    known = json.loads(Path(f"results/m2/embeddings/{CATEGORY}.json").read_text())
    text_same = {
        k: embedded[k] == known[k]
        for k in ("items", "empty_texts", "tokens_mean", "texts_cut_at_max_seq_length")
    }
    with app.run():
        compared = compare_remote.remote()
    processed = Path("data/m2/processed") / CATEGORY
    tables = {t: compared["tables"][t] == table_digest(processed / f"{t}.parquet") for t in TABLES}
    print(json.dumps({
        "record_equal": same,
        "item_order_abs_difference": order,
        "tables_equal": tables,
        "item_text_equal": text_same,
        "gpu": embedded["gpu"],
        "encoding_seconds": embedded["seconds"],
        **{k: v for k, v in compared.items() if k != "tables"},
    }, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
