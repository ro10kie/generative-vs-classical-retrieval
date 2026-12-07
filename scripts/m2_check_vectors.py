"""A check of a category's stored item text vectors (docs/design.md, 8.8-a), not an experiment:
is row i of item_text_emb.npy the encoding of item i's text? For a fixed random sample of items,
their text is built again from the metadata and encoded again with the pinned sentence-t5-base,
one item at a time, in a Modal container, and compared with the stored rows: the cosine of each
item's stored vector with its own new vector, and with the other sampled items' new vectors. It
writes no result file and reads no interaction.

    uv run python scripts/m2_check_vectors.py --config configs/m2_home_and_kitchen.toml
"""

import argparse
import json

import modal

from gvcr.m2.modal_app import REMOTE, image, remote_overrides, volume

app = modal.App("gvcr-m2-check", image=image)


@app.function(cpu=8.0, memory=65536, timeout=3600, volumes={REMOTE: volume})
def check(config: str, n: int) -> dict:
    import os

    import numpy as np
    import polars as pl
    import torch
    from sentence_transformers import SentenceTransformer

    from gvcr.config import load_config
    from gvcr.m2.data import M2Paths
    from gvcr.m2.download import ENCODER, model_dir
    from gvcr.m2.text import item_texts, load_embeddings

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides({}))
    paths = M2Paths.from_config(cfg)
    items = pl.read_parquet(paths.items).sort("item")
    stored = load_embeddings(cfg)
    texts = item_texts(paths.meta_file, items)
    sample = np.random.default_rng(0).choice(len(texts), size=n, replace=False)
    model = SentenceTransformer(
        str(model_dir(paths.data, ENCODER)), device="cpu", model_kwargs={"dtype": torch.float32}
    )
    fresh = np.stack([model.encode([texts[i]], convert_to_numpy=True)[0] for i in sample])
    own = (stored[sample] * fresh).sum(1)  # both unit vectors
    others = stored[sample] @ fresh.T
    np.fill_diagonal(others, np.nan)
    return {
        "items": len(texts),
        "stored_rows": len(stored),
        "sample": int(n),
        "cosine_with_own_text_min": float(own.min()),
        "cosine_with_own_text_mean": float(own.mean()),
        "cosine_with_other_sampled_texts_max": float(np.nanmax(others)),
        "own_text_is_the_nearest_of_the_sample": int((np.nanargmax(np.where(
            np.isnan(others), own[:, None], others), axis=1) == np.arange(n)).sum()),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m2_home_and_kitchen.toml")
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    with app.run():
        print(json.dumps(check.remote(args.config, args.n), indent=1))


if __name__ == "__main__":
    main()
