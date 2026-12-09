"""The images of the image ablation (docs/design.md, 8.12-g): download each item's main image
into the data volume and encode it with CLIP ViT-B/32, on Modal.

    uv run python scripts/m2_images.py probe [--n 50]   # a seeded draw of items: file sizes
    uv run python scripts/m2_images.py download         # every item's main image (CPU container)
    uv run python scripts/m2_images.py embed            # the image vectors (GPU container)

The addresses are read here from the metadata (data/m2/hf/raw/meta_categories/...). probe fetches
the images of --n items drawn with seed 0 and estimates the whole download from their sizes;
download fetches all of them (files already there are kept) and keeps the manifest on the
volume; embed downloads the pinned CLIP files and writes the vectors next to the text vectors
there. Each writes a summary record to <results_dir>/images/; the manifest, the files and the
vectors stay on the volume.
Logic: gvcr.m2.images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.config import load_config
from gvcr.m2.data import M2Paths
from gvcr.m2.images import main_image_urls
from gvcr.m2.launch import clean_state, wait_for
from gvcr.m2.modal_app import app, download_images, embed_images
from gvcr.provenance import provenance, write_result

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["probe", "download", "embed"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--n", type=int, default=50, help="probe: how many items")
args = parser.parse_args()

cfg = load_config(args.config)
paths = M2Paths.from_config(cfg)
category = cfg["data"]["category"]
state = clean_state()
cfg = {**cfg, "_git": state}

if args.mode in ("probe", "download"):
    urls = main_image_urls(paths.meta_file, pl.read_parquet(paths.items).sort("item"))
    have = [i for i, u in enumerate(urls) if u]
    items = None
    if args.mode == "probe":
        items = sorted(np.random.default_rng(0).choice(have, args.n, replace=False).tolist())
    with app.run():
        manifest = wait_for(download_images.spawn(args.config, {"_git": state}, urls, items))
    sizes = [f["bytes"] for f in manifest["files"]]
    summary = {
        "experiment": "m2_images", "category": category, "mode": args.mode,
        "items": len(urls), "with_main_image": len(have),
        "no_main_image": manifest["no_main_image"], "fetched": len(sizes),
        "failed": manifest["failed"], "bytes": manifest["bytes"],
        "mean_bytes": float(np.mean(sizes)) if sizes else None,
        "estimated_total_bytes": float(np.mean(sizes)) * len(have) if sizes else None,
        "seconds": manifest["seconds"], "workers": manifest["workers"],
    }  # fmt: skip
else:
    with app.run():
        summary = {"experiment": "m2_images", "category": category, "mode": "embed",
                   **wait_for(embed_images.spawn(args.config, {"_git": state}))}  # fmt: skip
out = Path(cfg["paths"]["results_dir"]) / "images" / f"{category}-{args.mode}.json"
print(write_result(out, {**summary, **provenance(cfg, seed=None)}))
print(json.dumps({k: v for k, v in summary.items() if k not in ("no_main_image", "failed",
                                                                  "undecodable")}, indent=1))  # fmt: skip
