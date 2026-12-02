"""Export the frozen two-tower model for the C++ online path (serving/; docs/design.md, 6.4).

Writes, into <data>/serving/<checkpoint name>/:

- the model's arrays as raw little-endian float32, row-major: the item embedding table (the GRU's
  input), the GRU weights in PyTorch's gate order (reset, update, new), the output projection;
- the HNSW index over the normalised item vectors, in hnswlib's own format (gvcr.ann);
- manifest.json: array names, files and shapes, model sizes, the checkpoint, settings, provenance;
- parity.jsonl: a seeded sample of validation sessions (their last clicks, as aids) with the
  offline session vector, the exact top k and the HNSW top k, for the C++ parity check.

Item index = aid + 1 (0 is padding), as offline; the service takes and returns aids.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from gvcr.ann import AnnParams, build_index, search
from gvcr.paths import Paths
from gvcr.provenance import code_digest, file_digest, provenance
from gvcr.runs import load_tower, tower_checkpoint_name, tower_sequences
from gvcr.sequences import Sequences

ARRAYS = {  # file stem -> state_dict key
    "item_embedding": "item.weight",
    "gru_w_ih": "gru.weight_ih_l0",
    "gru_w_hh": "gru.weight_hh_l0",
    "gru_b_ih": "gru.bias_ih_l0",
    "gru_b_hh": "gru.bias_hh_l0",
    "out_w": "out.weight",
    "out_b": "out.bias",
}


def _write_f32(path: Path, array: np.ndarray) -> None:
    np.ascontiguousarray(array, dtype="<f4").tofile(path)


def parity_sample(cfg: dict, seq: Sequences) -> Sequences:
    sc = cfg["serving"]
    n = min(int(sc["parity_sessions"]), len(seq))
    rows = np.sort(np.random.default_rng(int(sc["parity_seed"])).choice(len(seq), n, replace=False))
    return Sequences(seq.sessions[rows], seq.items[rows], seq.ts[rows], seq.lengths[rows])


@torch.no_grad()
def export_serving(cfg: dict, checkpoint_dir: Path | None = None) -> Path:
    sc, k = cfg["serving"], int(cfg["eval"]["k"])
    p = Paths.from_config(cfg)
    seed, data = int(sc["model_seed"]), str(sc["model_data"])
    name = tower_checkpoint_name(cfg, seed, data)
    ckpt = (checkpoint_dir or p.data / "checkpoints") / name
    model = load_tower(cfg, ckpt, seed)
    out = p.data / "serving" / name.removesuffix(".pt")
    out.mkdir(parents=True, exist_ok=True)

    state = model.state_dict()
    arrays = {}
    for stem, key in ARRAYS.items():
        value = state[key].numpy()
        _write_f32(out / f"{stem}.f32", value)
        arrays[stem] = {"file": f"{stem}.f32", "shape": list(value.shape), "dtype": "float32<"}

    vectors = model.item_vectors().numpy()
    ann = AnnParams.from_config(cfg["ann"])
    t = time.time()
    index = build_index(vectors, ann)
    seconds_build = time.time() - t
    index.save_index(str(out / "index.hnsw"))

    # Parity fixture: each sampled session's last clicks, queried after its last click.
    sample = parity_sample(cfg, tower_sequences(cfg, "valid_eval"))
    items = torch.from_numpy(sample.items)
    last = torch.from_numpy(sample.lengths.astype(np.int64) - 1)
    queries = model.session_states(items)[torch.arange(len(sample)), last]
    scores = queries @ model.item_vectors().T
    scores[:, 0] = float("-inf")
    exact = scores.topk(k, dim=1).indices.numpy()
    approx = search(index, queries.numpy(), k, int(sc["ef_search"]), threads=1)
    with (out / "parity.jsonl").open("w") as f:
        for i in range(len(sample)):
            clicks = sample.items[i, : sample.lengths[i]].astype(np.int64) - 1
            row = {
                "session": int(sample.sessions[i]),
                "clicks": clicks.tolist(),
                "vector": queries[i].tolist(),
                "exact": (exact[i].astype(np.int64) - 1).tolist(),
                "ann": (approx[i].astype(np.int64) - 1).tolist(),
            }
            f.write(json.dumps(row) + "\n")

    tc = cfg["two_tower"]
    manifest = {
        "checkpoint": name,
        "n_items": int(vectors.shape[0]),  # index slots, aid + 1; slot 0 is padding
        "dim": int(tc["dim"]),
        "hidden": int(tc["hidden"]),
        "window": int(tc["window"]),
        "k": k,
        "ef_search": int(sc["ef_search"]),
        "arrays": arrays,
        "index": {
            "file": "index.hnsw",
            "space": "ip",
            "m": ann.m,
            "ef_construction": ann.ef_construction,
            "seconds_build": round(seconds_build, 1),
        },
        "parity": {"file": "parity.jsonl", "sessions": len(sample)},
        "config": {"two_tower": tc, "ann": cfg["ann"], "serving": sc},
        "data_stats_digest": file_digest(p.stats),
        "code_digest": code_digest("serving_export", "two_tower", "ann", "sequences"),
        **provenance(cfg, seed=seed),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return out
