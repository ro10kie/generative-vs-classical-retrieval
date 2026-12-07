"""A check of the content two-tower's validation scoring (docs/design.md, 8.8-i), not an
experiment: on an H100 with TF32, as in training, are the validation catalogue's scores the same
with and without the items first seen in the test period in the item table? Training scored every
item and masked the others; here each checkpoint is scored both ways, and the item vectors, the
scores of the first chunk of cases (4,096) and the validation metrics over all cases are compared
bitwise, and the metrics over the whole item table with the training record's. It writes no
result file; it reads the checkpoints on the volume.

    uv run modal run scripts/m2_check_content_scoring.py
"""

import modal

from gvcr.m2.modal_app import REMOTE, REMOTE_M2, image, remote_overrides, volume

app = modal.App("gvcr-m2-check", image=image)


@app.function(gpu="H100", cpu=4.0, memory=32768, timeout=1800, volumes={REMOTE: volume})
def check(names: list[str]) -> list[dict]:
    import os
    from pathlib import Path

    import numpy as np
    import torch

    from gvcr.config import load_config
    from gvcr.m2 import content
    from gvcr.m2.harness import cases, catalogue, evaluate, load_dataset
    from gvcr.m2.text import load_embeddings

    os.chdir("/root")
    cfg = load_config("configs/m2.toml", overrides=remote_overrides({}))
    c = cfg["content"]
    torch.set_float32_matmul_precision(str(c["matmul_precision"]))  # as content.train sets it
    ev = cfg["eval"]
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    ds = load_dataset(cfg)
    cs = cases(ds, "valid", cap)
    vectors = load_embeddings(cfg)
    text = torch.from_numpy(vectors.astype(np.float32)).to("cuda")
    keep = np.flatnonzero(catalogue(ds, "valid"))
    remap = np.full(len(vectors), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    keep_t = torch.from_numpy(keep).to("cuda")
    text_cut = text[keep_t].contiguous()
    real = cs.history >= 0
    assert (remap[cs.history[real]] >= 0).all(), "a validation history holds a later item"
    out = []
    for name in names:
        path = Path(REMOTE_M2) / "checkpoints" / name
        model = content.load_best(c, path, "cuda", vectors)
        full = content.scorer(model, text, "cuda")

        @torch.no_grad()
        def cut(history, hist_len, model=model):
            model.eval()
            items = model.item_vectors(text_cut)
            idx = np.where(history >= 0, remap[np.where(history >= 0, history, 0)], 0)
            h = torch.from_numpy(idx).to("cuda")
            n = torch.from_numpy(hist_len.astype(np.int64)).to("cuda")
            s = model.queries(items[h], n) @ items.T
            scores = torch.full((len(history), len(vectors)), float("-inf"), device="cuda")
            scores[:, keep_t] = s
            return scores

        with torch.no_grad():
            iv_full = model.item_vectors(text)[keep_t]
            iv_cut = model.item_vectors(text_cut)
            h0, n0 = cs.history[:chunk], cs.hist_len[:chunk]
            s_full = full(h0, n0)[:, keep_t]
            s_cut = cut(h0, n0)[:, keep_t]
        m_full = evaluate(full, ds, cs, ks, chunk, "cuda")
        m_cut = evaluate(cut, ds, cs, ks, chunk, "cuda")
        drop = ("random_line",)
        out.append(
            {
                "checkpoint": name,
                "item_vectors_bitwise_equal": bool(torch.equal(iv_full, iv_cut)),
                "item_vectors_max_abs_diff": float((iv_full - iv_cut).abs().max()),
                "scores_first_chunk_bitwise_equal": bool(torch.equal(s_full, s_cut)),
                "scores_first_chunk_max_abs_diff": float((s_full - s_cut).abs().max()),
                "metrics_equal": {k: v for k, v in m_full.items() if k not in drop}
                == {k: v for k, v in m_cut.items() if k not in drop},
                "full": {k: m_full["all"][k] for k in ("ndcg@10", "recall@50")},
                "cut": {k: m_cut["all"][k] for k in ("ndcg@10", "recall@50")},
                "gpu": torch.cuda.get_device_name(),
            }
        )
    return out


@app.local_entrypoint()
def main():
    """Prints each checkpoint's comparison, and whether its metrics over the whole item table
    equal its training record's (results/m2/valid/), that is, whether the scoring here is the
    training's."""
    import json
    from pathlib import Path

    names = [f"content-{h}-seed{s}.pt" for h in ("ff8ebcd2df", "db916bcf8c") for s in (0, 1, 2)]
    for row in check.remote(names):
        record = json.loads(Path(f"results/m2/valid/{row['checkpoint'][:-3]}.json").read_text())
        recorded = {k: record["metrics"]["all"][k] for k in row["full"]}
        print(json.dumps({**row, "full_equals_training_record": row["full"] == recorded}))
