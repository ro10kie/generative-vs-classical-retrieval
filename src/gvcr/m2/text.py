"""Item text and its embeddings (docs/design.md, 8.8-a).

An item's text is built as SpecGR builds it (dataset/process_datasets.py of Jamesding000/SpecGR
at f0ded88, read and described here, not copied): the fields title, features, categories and
description, in that order. A field that is a list becomes its cleaned elements joined by ", "
and closed by "."; a non-empty string is cleaned; an empty list or a missing field gives nothing.
Each field is followed by one space. Cleaning unescapes HTML entities, strips the ends, removes
HTML tags, turns tabs and line breaks into spaces, collapses runs of spaces and replaces every
non-ASCII character by a space.

The text is encoded by sentence-t5-base, pinned in gvcr.m2.download and loaded from its local
folder (inputs cut at 256 tokens; unit-length 768-dimensional vectors). The vectors are stored in
<data_dir>/processed/<category>/item_text_emb.npy, row i for item index i; they are data and are
not committed (8.2).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.m2.data import M2Paths
from gvcr.m2.download import ENCODER, model_dir
from gvcr.provenance import provenance, write_result

FIELDS = ("title", "features", "categories", "description")


def clean(text: str) -> str:
    text = html.unescape(text).strip()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[\n\t]", " ", text)
    text = re.sub(r" +", " ", text)
    return re.sub(r"[^\x00-\x7F]", " ", text)


def field_text(value) -> str:
    if isinstance(value, list):
        return ", ".join(clean(v) for v in value) + "." if value else ""
    if value is None:
        return ""
    return clean(str(value))


def item_text(record: dict) -> str:
    return "".join(field_text(record.get(name)) + " " for name in FIELDS)


def item_texts(meta_file: Path, items: pl.DataFrame) -> list[str]:
    """The text of every item of the item table, in item-index order."""
    schema = {
        "parent_asin": pl.String,
        "title": pl.String,
        "features": pl.List(pl.String),
        "description": pl.List(pl.String),
        "categories": pl.List(pl.String),
    }
    meta = pl.read_ndjson(meta_file, schema=schema).unique("parent_asin", keep="first")
    joined = items.sort("item").join(meta, on="parent_asin", how="left", maintain_order="left")
    return [item_text(r) for r in joined.select(*FIELDS).iter_rows(named=True)]


def embeddings_path(paths: M2Paths) -> Path:
    return paths.processed / "item_text_emb.npy"


def encode_by_period(encode, texts: list[str], first_period: np.ndarray) -> np.ndarray:
    """Vectors of `texts`, each period's items (by their first period) encoded in calls of their
    own (8.8-i): an encoder pads a batch to its longest text, which moves a vector in its last
    float32 digits, so an item's vector must not depend on items first seen in a later period.
    `encode(list of texts) -> array` encodes one group."""
    parts = {}
    for p in np.unique(first_period):
        idx = np.flatnonzero(first_period == p)
        parts[int(p)] = (idx, np.asarray(encode([texts[i] for i in idx]), dtype=np.float32))
    dim = next(iter(parts.values()))[1].shape[1]
    out = np.empty((len(texts), dim), dtype=np.float32)
    for idx, vectors in parts.values():
        out[idx] = vectors
    return out


def embed_items(cfg: dict, device: str = "cpu", batch_size: int = 64) -> dict:
    """Build every item's text, encode it, each period's items apart (`encode_by_period`), store
    the vectors, and write a record of how (<results_dir>/embeddings/<category>.json: encoder,
    text lengths, the vectors' digest)."""
    from sentence_transformers import SentenceTransformer

    paths = M2Paths.from_config(cfg)
    items = pl.read_parquet(paths.items).sort("item")
    texts = item_texts(paths.meta_file, items)
    import torch

    # float32 explicitly: the checkpoint's configuration names float16, which recent versions of
    # transformers load as such; SpecGR's vectors were computed in float32.
    model = SentenceTransformer(
        str(model_dir(paths.data, ENCODER)), device=device, model_kwargs={"dtype": torch.float32}
    )
    tokens = model.tokenizer(texts, add_special_tokens=True)["input_ids"]
    t0 = time.time()

    def encode(group: list[str]) -> np.ndarray:
        return model.encode(
            group, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
        )

    vectors = encode_by_period(encode, texts, items["first_period"].to_numpy())
    seconds = time.time() - t0
    np.save(embeddings_path(paths), vectors)
    lengths = np.array([len(t) for t in tokens])
    record = {
        "experiment": "m2_embeddings",
        "category": paths.category,
        "encoder": ENCODER,
        "max_seq_length": model.max_seq_length,
        "items": len(texts),
        "dimensions": int(vectors.shape[1]),
        "empty_texts": int(sum(not t.strip() for t in texts)),
        "tokens_mean": float(lengths.mean()),
        "tokens_median": float(np.median(lengths)),
        "texts_cut_at_max_seq_length": int((lengths > model.max_seq_length).sum()),
        "norms_min_max": [float(np.linalg.norm(vectors, axis=1).min()),
                          float(np.linalg.norm(vectors, axis=1).max())],
        "vectors_sha256_16": hashlib.sha256(vectors.tobytes()).hexdigest()[:16],
        "encoded_apart_by_first_period": True,
        "device": device,
        "dtype": str(next(model.parameters()).dtype),
        "seconds": round(seconds, 1),
        **provenance(cfg, seed=None),
    }  # fmt: skip
    write_result(paths.results / "embeddings" / f"{paths.category}.json", record)
    return record


def load_embeddings(cfg: dict) -> np.ndarray:
    return np.load(embeddings_path(M2Paths.from_config(cfg)))


def describe(record: dict) -> str:
    return json.dumps({k: record[k] for k in record if k not in ("environment",)}, indent=1)
