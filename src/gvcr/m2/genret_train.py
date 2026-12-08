"""Training of the semantic-ID decoder (docs/design.md, 8.8-c and 8.8-d).

One example per training example: the codes of its history (the last 20 items, oldest first) in,
the target's codes out. AdamW with a linear warm-up and a cosine decay to zero at `max_steps`,
batches drawn from a shuffle of the examples that depends on (seed, pass) only. Every
`eval_every` steps the model's lists for the validation cases come from beam search constrained to
the validation catalogue, and the harness scores them; the step with the best validation NDCG@10
is kept, and training stops after `patience` evaluations without a better one, or at `max_steps`.

The vocabulary (8.8-b, 8.8-i). Each of the first `levels` code positions has `codebook` codes, and
the collision position a fixed `collision_codes` and one more, reserved: an item whose collision
code lies beyond them (one numbered late in a large group) reads as the reserved code in a history
and cannot be generated. The model's shape, and with it its initialisation, depends on the
configuration only, not on which items exist. Every item of the validation catalogue must fit.

A seed fixes the tokenizer's k-means and the decoder's initialisation and batches (8.8-c). The
checkpoint, written after every evaluation, holds the semantic IDs, the model, the optimiser, the
schedule, the random-number states and the best weights, and lists which training code trained
which steps; a run resumes from it only with the same training code.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from gvcr.m2.beam import Trie, as_scores, beam_search
from gvcr.m2.genret import SemanticDecoder, Shape
from gvcr.m2.harness import Cases, Dataset, evaluate
from gvcr.provenance import code_digest, file_digest

TRAINING_CODE = ("m2/genret_train", "m2/genret", "m2/beam", "m2/harness", "m2/tokenizer")


def shape(c: dict, codes: np.ndarray, max_items: int, first_pass: np.ndarray) -> Shape:
    """The model's shape: `codebook` codes at each of the first `levels` positions, and
    `collision_codes` and one reserved code at the collision position. `codes` and `first_pass`
    (the validation catalogue's items) only serve to check that every item of the catalogue
    fits; they do not change the shape."""
    if "collision_codes" not in c:
        raise ValueError("collision_codes must be set (8.8-i)")
    levels, collision = int(c["levels"]), int(c["collision_codes"])
    needed = int(codes[first_pass, levels].max()) + 1
    if needed > collision:
        raise ValueError(f"the validation catalogue needs {needed} collision codes, "
                         f"collision_codes is {collision}")  # fmt: skip
    sizes = (int(c["codebook"]),) * levels + (collision + 1,)  # + the reserved code
    dec_layers = c.get("dec_layers")  # left out: as many as the encoder's
    if dec_layers is not None and not 1 <= int(dec_layers) != int(c["layers"]):
        raise ValueError("dec_layers is at least 1; leave it out when it equals layers")
    return Shape(sizes, int(c["width"]), int(c["layers"]), int(c["heads"]), int(c["head_dim"]),
                 int(c["ff"]), float(c["dropout"]), max_items,
                 None if dec_layers is None else int(dec_layers))  # fmt: skip


def readable_codes(codes: np.ndarray, sizes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The codes the model reads: a collision code beyond the model's becomes the reserved code
    (the last one). Returns them and the items whose code was replaced, which no list may hold."""
    reserved = sizes[-1] - 1
    beyond = codes[:, -1] >= reserved
    out = codes.copy()
    out[beyond, -1] = reserved
    return out, beyond


def history_codes(codes: torch.Tensor, history: np.ndarray) -> torch.Tensor:
    """[b, cap, L] codes of the history items (rows past the history's length are code 0, and
    are masked by the model)."""
    h = torch.from_numpy(np.where(history >= 0, history, 0)).to(codes.device)
    return codes[h]


def scorer(model: SemanticDecoder, codes: torch.Tensor, trie: Trie, beams: int, n_items: int):
    """The harness's scoring function: the beam-search list, every other item at -inf."""

    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        n = torch.from_numpy(hist_len.astype(np.int64)).to(codes.device)
        items, scores = beam_search(model, history_codes(codes, history), n, trie, beams)
        return as_scores(items, scores, n_items)

    return score


def _lr_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train(
    c: dict,
    ev: dict,
    codes_np: np.ndarray,
    train_cases: Cases,
    ds: Dataset,
    valid: Cases,
    valid_items: np.ndarray,
    seed: int,
    device: str,
    checkpoint: Path,
    after_checkpoint: Callable[[], None] | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Train one seed on the training examples and select on the validation cases."""
    cap, ks = int(ev["history_cap"]), [int(k) for k in ev["ks"]]
    chunk = int(c["eval_chunk"])
    s = shape(c, codes_np, cap, valid_items)
    codes = torch.from_numpy(readable_codes(codes_np, s.sizes)[0]).to(device)
    trie = Trie.build(codes_np, valid_items, s.sizes).to(device)
    hist = torch.from_numpy(np.where(train_cases.history >= 0, train_cases.history, 0)).to(device)
    n_hist = torch.from_numpy(train_cases.hist_len.astype(np.int64)).to(device)
    target = torch.from_numpy(train_cases.target.astype(np.int64)).to(device)

    # "highest" keeps float32 matrix products; "high" lets them use TF32 on GPUs that have it.
    torch.set_float32_matmul_precision(str(c.get("matmul_precision", "highest")))
    torch.manual_seed(seed)
    model = SemanticDecoder(s).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(c["lr"]),
                            weight_decay=float(c["weight_decay"]))  # fmt: skip
    warmup, total = int(c["warmup"]), int(c["max_steps"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: _lr_factor(st, warmup, total))
    state = {"step": 0, "best": -1.0, "best_step": 0, "bad": 0, "curve": [], "best_state": None}
    digest = code_digest(*TRAINING_CODE)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not np.array_equal(saved["codes"], codes_np):
            raise RuntimeError(f"{checkpoint} holds other semantic IDs")
        state = saved["state"]
        finished = state["step"] >= total or state["bad"] >= int(c["patience"])
        if not finished and state["segments"][-1]["code_digest"] != digest:
            raise RuntimeError(f"{checkpoint} was trained by other training code")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        torch.set_rng_state(saved["rng_cpu"])
        if device == "cuda" and saved.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(saved["rng_cuda"])
        log(f"resumed after step {state['step']}")
    resumed_after = state["step"]
    running = state["step"] < total and state["bad"] < int(c["patience"])
    if running:
        state.setdefault("segments", []).append(
            {"from_step": state["step"] + 1, "to_step": None, "code_digest": digest}
        )
    n, batch, every = len(target), int(c["batch_size"]), int(c["eval_every"])
    gen = torch.Generator(device="cpu")
    order_epoch, order = -1, None
    t0 = time.time()
    while state["step"] < total and state["bad"] < int(c["patience"]):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for _ in range(every):
            step = state["step"]
            epoch, at = divmod(step * batch, n)
            if epoch != order_epoch:  # a pass's order depends on (seed, pass) only
                gen.manual_seed(seed * 1_000_003 + epoch)
                order, order_epoch = torch.randperm(n, generator=gen).to(device), epoch
            idx = order[at : at + batch]
            loss = model.loss(codes[hist[idx]], n_hist[idx], codes[target[idx]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach()
            state["step"] += 1
            if state["step"] >= total:
                break
        fn = scorer(model, codes, trie, int(c["beams"]), ds.n_items)
        metrics = evaluate(fn, ds, valid, ks, chunk, device)
        value = metrics["all"][ev["select"]]
        state["curve"].append({"step": state["step"], "loss": float(loss_sum) / every,
                               ev["select"]: value})  # fmt: skip
        if value > state["best"]:
            state.update(best=value, best_step=state["step"], bad=0, best_metrics=metrics)
            state["best_state"] = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            state["bad"] += 1
        state["segments"][-1]["to_step"] = state["step"]
        log(f"seed {seed} step {state['step']}: loss {float(loss_sum) / every:.4f} "
            f"{ev['select']} {value:.4f}")  # fmt: skip
        tmp = checkpoint.with_name(checkpoint.name + ".tmp")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "codes": codes_np,
                "shape": s,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "state": state,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
            },
            tmp,
        )
        tmp.replace(checkpoint)
        if after_checkpoint:
            after_checkpoint()
    return {
        "best_step": state["best_step"],
        "steps": state["step"],
        "stopped": "patience" if state["bad"] >= int(c["patience"]) else "max_steps",
        "metrics": state["best_metrics"],
        "curve": state["curve"],
        "seconds_this_run": round(time.time() - t0, 1),
        "resumed_after_step": resumed_after,
        "segments": state.get("segments"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "sizes": list(s.sizes),
        "checkpoint_sha256_16": file_digest(checkpoint) if checkpoint.exists() else None,
    }


def load_best(checkpoint: Path, device: str) -> tuple[SemanticDecoder, np.ndarray]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = SemanticDecoder(saved["shape"]).to(device)
    model.load_state_dict(saved["state"]["best_state"])
    return model.eval(), saved["codes"]
