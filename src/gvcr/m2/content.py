"""The content two-tower of milestone 2: M1's two-tower with an item tower over text
(docs/design.md, 8.8-f; M1: 6.1, 6.2, and gvcr.two_tower).

Towers. The item tower is an MLP over an item's frozen sentence-t5 vector, the same input for
every item, with or without a training row (8.3-e). The query tower is M1's one-layer GRU, here
over the item-tower vectors of a case's history (the last 20 items, oldest first); the query is
its output after the last history item. Both outputs are normalised; scores are cosines.

Objective (M1's frozen configuration, 6.1-d and 6.1-f). One example per training example (8.3-b).
A softmax at temperature 0.05 over two kinds of candidates: the batch's distinct targets, with
logQ (minus log of the batch's positions times the item's share of the training rows) and
without a user's other targets that reached the batch only through that user's own examples;
and uniform negatives drawn from the items with a training row (8.3-c), a candidate equal to the
example's own target masked. When the uniform draws would be at least as many as those items,
every such item is taken once instead (a full softmax over them, 8.8-f), and no logQ is needed.
The in-batch candidates then count each of their items a second time; the variant `in_batch =
false` drops them and is plain cross-entropy over the items with a training row (8.8-f).

The logQ correction uses each item's add-one share of the training rows among the items with a
training row only (8.8-i), so that it does not depend on which items appear in later periods. A
user's first row is counted although it is never a target (8.8-f).

Variants of the correction (`logq`, 8.10). Left out, the objective is the one above: an in-batch
candidate, the positive included, is corrected by the in-batch sampler alone, and a uniform
candidate by the uniform sampler alone. "mixture" has the form of mixed negative sampling (Yang
et al. 2020, equation 5): the positive's logit is not corrected, and every other candidate,
in-batch or uniform, has the log of one count subtracted. The paper does not say how that count
is scaled. Here it is the number of times the item is expected in the whole candidate list: its
chance of being one of the batch's distinct targets, 1 - (1 - p)^P for a batch of P examples,
plus its expected number among the uniform draws, n_uniform over the items with a training row
(1 when every such item is taken once). With that scale the corrected negatives estimate the
full softmax's sum over the other items, each item's term divided by the number of times the item
is expected in the list; a chance per draw would not give that. P counts the example itself,
which overstates the in-batch chance by a factor of at most P / (P - 1). "none": no correction.
With `n_uniform = 0` the batch's distinct targets are the only candidates.

A prior at scoring (`prior_betas`, 8.11-e; left out: none). An item's score is then its cosine
over the temperature plus β times a prior the caller gives: the log of the item's add-one share
of the popularity rung's window, by one formula for every item (8.3-e as amended). The prior
plays no part in the loss. It pairs with training on relevance alone (`n_uniform = 0`,
`logq = "none"`): that loss is the corrected in-batch softmax of "cosine over temperature plus
log share", so β = 1 is close to the model the training fits, and β = 0 is the tower on content
alone. Every pass is scored at each β of `prior_betas` from one scoring of the cases, and each β
keeps its own best pass.

The query's skip (`query_skip`, 8.11-e; left out: off). The query is then the GRU's output plus
the tower vector of the last history item, and the GRU's output layer starts at zero, so that
the untrained tower lists the neighbours of that item.

Training follows gvcr.m2.sasrec: Adam, an evaluation on the validation cases after every pass,
the pass with the best validation NDCG@10 kept, a stop after `patience` passes without a better
one, a checkpoint after every pass that records which training code trained which passes and the
digest of the text vectors it read.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from gvcr.m2.harness import Cases, Dataset, Training, evaluate, evaluate_offsets
from gvcr.provenance import code_digest, file_digest

TRAINING_CODE = ("m2/content", "m2/harness")
LOGQ_MODES = ("mixture", "none")  # values of `logq`; left out: the correction per sampler


class ContentTwoTower(nn.Module):
    def __init__(self, text_dim: int, c: dict):
        super().__init__()
        dim, hidden = int(c["dim"]), int(c["hidden"])
        self.item_mlp = nn.Sequential(
            nn.Linear(text_dim, int(c["item_hidden"])),
            nn.ReLU(),
            nn.Linear(int(c["item_hidden"]), dim),
        )
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, dim)
        self.query_skip = bool(c.get("query_skip", False))
        if self.query_skip:  # the query starts as the last history item's vector
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def item_vectors(self, text: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_mlp(text), dim=-1)

    def queries(self, history_vectors: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """history_vectors [b, cap, dim] left-aligned; the GRU's output after the last item,
        with `query_skip` plus that item's vector."""
        h, _ = self.gru(history_vectors)
        rows = torch.arange(len(h), device=h.device)
        out = self.out(h[rows, lengths - 1])
        if self.query_skip:
            out = out + history_vectors[rows, lengths - 1]
        return F.normalize(out, dim=-1)


def log_shares(counts: np.ndarray) -> np.ndarray:
    """Log of each item's add-one share of the training rows, the shares summing to one over
    the items with a training row (counts > 0); other items get the same formula, unused."""
    return np.log((counts + 1.0) / (counts[counts > 0] + 1.0).sum())


def log_prior(window_counts: np.ndarray) -> np.ndarray:
    """The prior of 8.11-e: the log of each item's add-one share of the popularity rung's
    window. One formula for every item; an item without a row in the window gets its lowest
    value. The shares sum to one over the items with a row in the window, so that no value
    depends on how many items the later periods add (as `log_shares`, 8.8-i)."""
    return np.log((window_counts + 1.0) / (window_counts[window_counts > 0] + 1.0).sum())


def beta_key(beta: float) -> str:
    return f"{float(beta):g}"


def prior_betas(c: dict) -> list[float] | None:
    """The βs a configuration scores with, checked; None without a prior. 0, the tower on
    content alone, is always among them."""
    if c.get("prior_betas") is None:
        if c.get("prior_beta") is not None:
            raise ValueError("prior_beta needs prior_betas")
        return None
    betas = [float(b) for b in c["prior_betas"]]
    if not betas or betas[0] != 0.0 or any(a >= b for a, b in itertools.pairwise(betas)):
        raise ValueError("prior_betas must start at 0 and rise")  # one spelling, one hash
    if c.get("prior_beta") is not None and float(c["prior_beta"]) not in betas:
        raise ValueError("prior_beta must be one of prior_betas")
    return betas


def prior_offsets(c: dict, prior: torch.Tensor, betas: list[float]) -> torch.Tensor:
    """[len(betas), n_items]: what each β adds to an item's cosine. Ranking by cosine over
    temperature plus β times the prior is ranking by cosine plus β · temperature · prior."""
    scale = torch.tensor(betas, dtype=prior.dtype, device=prior.device) * float(c["temperature"])
    return scale[:, None] * prior[None, :]


def text_digest(text: np.ndarray) -> str:
    """Digest of the item text vectors a model reads (float32 bytes)."""
    return hashlib.sha256(np.ascontiguousarray(text, dtype=np.float32).tobytes()).hexdigest()[:16]


def own_user_only(users: torch.Tensor, target: torch.Tensor, n_candidates: int) -> torch.Tensor:
    """[P, U]: True where candidate u reached the batch only through example p's own user (all of
    its occurrences among the batch's targets are that user's), except p's own target (M1's rule,
    6.1-f, by occurrence)."""
    _, row = torch.unique(users, return_inverse=True)
    n_rows = int(row.max()) + 1
    counts = torch.bincount(row * n_candidates + target, minlength=n_rows * n_candidates)
    counts = counts.view(n_rows, n_candidates)
    only_here = counts == counts.sum(dim=0, keepdim=True)
    mask = only_here[row]
    mask[torch.arange(len(target), device=target.device), target] = False
    return mask


def logq_mode(c: dict) -> str | None:
    """The correction a configuration names, checked: None for the correction per sampler (the
    key left out, its only spelling, so that one objective has one configuration hash), or one
    of LOGQ_MODES."""
    mode = c.get("logq")
    if mode is not None and mode not in LOGQ_MODES:
        raise ValueError(f"logq must be one of {LOGQ_MODES}, or left out")
    if mode is not None and not c.get("in_batch", True):
        raise ValueError("in_batch = false is the full softmax alone: it takes no logq")
    if int(c["n_uniform"]) < 0:
        raise ValueError("n_uniform must not be negative")
    return mode


def loss(
    model: ContentTwoTower,
    text: torch.Tensor,
    history: torch.Tensor,
    lengths: torch.Tensor,
    positives: torch.Tensor,
    users: torch.Tensor,
    trained_items: torch.Tensor,
    log_p: torch.Tensor,
    c: dict,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean cross-entropy over a batch of examples. text [n_items, text_dim]; history [P, cap]
    item indices (padding: 0, masked by `lengths`); positives, users [P]; trained_items: the items
    with a training row, ascending; log_p [n_items]: log of each item's share of the training
    rows. With c["in_batch"] false, the full softmax alone: every item with a training row once,
    the target among them, no in-batch candidates, no logQ and no own-user rule. c["logq"]
    chooses how the candidates are corrected, and with c["n_uniform"] = 0 the batch's distinct
    targets are the only candidates (the module's docstring)."""
    mode = logq_mode(c)
    temp = float(c["temperature"])
    hist_vec = model.item_vectors(text[history])  # [P, cap, dim]
    q = model.queries(hist_vec, lengths)
    n_uniform = int(c["n_uniform"])
    if not c.get("in_batch", True):
        if n_uniform < len(trained_items):
            raise ValueError("in_batch = false is the full softmax: n_uniform must reach "
                             f"the {len(trained_items)} items with a training row")  # fmt: skip
        logits = q @ model.item_vectors(text[trained_items]).T / temp
        return F.cross_entropy(logits, torch.searchsorted(trained_items, positives))
    n_pos, n_trained = len(positives), len(trained_items)
    candidates, target = torch.unique(positives, return_inverse=True)
    raw = q @ model.item_vectors(text[candidates]).T / temp
    # The uniform candidates, and how often one item is expected among them.
    if n_uniform >= n_trained:
        uniform, u_count = trained_items, 1.0  # every item with a training row, once
    elif n_uniform > 0:
        pick = torch.randint(n_trained, (n_uniform,), generator=generator, device="cpu")
        uniform, u_count = trained_items[pick.to(trained_items.device)], n_uniform / n_trained
    else:
        uniform, u_count = None, 0.0  # the in-batch candidates alone
    if mode == "mixture":
        # An item's expected count in the whole candidate list: its chance of being one of the
        # batch's distinct targets, 1 - (1 - p)^P, plus its expected count among the uniform draws.
        in_batch = -torch.expm1(n_pos * torch.log1p(-log_p.double().exp()))
        log_count = torch.log(in_batch + u_count).to(raw.dtype)
    if mode is None:
        logits = raw - (math.log(n_pos) + log_p[candidates])[None, :]
    elif mode == "mixture":
        logits = raw - log_count[candidates][None, :]
        rows = torch.arange(n_pos, device=raw.device)
        logits[rows, target] = raw[rows, target]  # the positive itself is not corrected
    else:
        logits = raw
    logits = logits.masked_fill(own_user_only(users, target, len(candidates)), float("-inf"))
    parts = [logits]
    if uniform is not None:
        u_raw = q @ model.item_vectors(text[uniform]).T / temp
        if mode is None:
            u_logits = u_raw - math.log(u_count)
        elif mode == "mixture":
            u_logits = u_raw - log_count[uniform][None, :]
        else:
            u_logits = u_raw
        parts.append(u_logits.masked_fill(uniform[None, :] == positives[:, None], float("-inf")))
    return F.cross_entropy(torch.cat(parts, dim=1), target)


def scorer(
    model: ContentTwoTower, text: torch.Tensor, device: str, offset: torch.Tensor | None = None
) -> Callable:
    """Cosine of each case's query with every item of the item table, for the harness; plus
    `offset` [n_items], one row of `prior_offsets`, when the score has a prior."""

    @torch.no_grad()
    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        model.eval()
        items = model.item_vectors(text)
        h = torch.from_numpy(np.where(history >= 0, history, 0)).to(device)
        n = torch.from_numpy(hist_len.astype(np.int64)).to(device)
        cosine = model.queries(items[h], n) @ items.T
        return cosine if offset is None else cosine + offset[None, :]

    return score


def train(
    c: dict,
    ev: dict,
    text_np: np.ndarray,
    tr: Training,
    ds: Dataset,
    valid: Cases,
    seed: int,
    device: str,
    checkpoint: Path,
    after_checkpoint: Callable[[], None] | None = None,
    log: Callable[[str], None] = print,
    prior: np.ndarray | None = None,
) -> dict:
    """Train one seed on the training examples and select on the validation cases. `prior`
    [n_items] (`log_prior`) goes with c["prior_betas"]: every pass is then scored at each β, and
    each β keeps its own best pass."""
    ks, chunk, select = [int(k) for k in ev["ks"]], int(ev["case_chunk"]), ev["select"]
    betas = prior_betas(c)
    if (betas is None) != (prior is None):
        raise ValueError("a prior and prior_betas go together")
    torch.set_float32_matmul_precision(str(c.get("matmul_precision", "highest")))
    text = torch.from_numpy(text_np.astype(np.float32)).to(device)
    ex = tr.examples
    history = torch.from_numpy(np.where(ex.history >= 0, ex.history, 0)).to(device)
    lengths = torch.from_numpy(ex.hist_len.astype(np.int64)).to(device)
    positives = torch.from_numpy(ex.target.astype(np.int64)).to(device)
    users = torch.from_numpy(ex.user.astype(np.int64)).to(device)
    if c.get("logq_items") != "trained":
        raise ValueError('logq_items must be "trained" (8.8-i)')
    logq_mode(c)  # a wrong value stops the run before its first pass
    counts = np.bincount(tr.item, minlength=tr.n_items)
    trained_items = torch.from_numpy(np.flatnonzero(counts > 0)).to(device)
    log_p = torch.from_numpy(log_shares(counts)).float().to(device)  # add-one, as M1's rates
    vectors = text_digest(text_np)
    offsets = None
    if betas is not None:
        offsets = prior_offsets(c, torch.from_numpy(prior.astype(np.float32)).to(device), betas)

    torch.manual_seed(seed)
    model = ContentTwoTower(text.shape[1], c).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(c["lr"]))
    state = {"epoch": 0, "best": -1.0, "best_epoch": 0, "bad": 0, "curve": [], "best_state": None}
    digest = code_digest(*TRAINING_CODE)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = saved["state"]
        finished = state["epoch"] >= int(c["max_epochs"]) or state["bad"] >= int(c["patience"])
        if not finished and state["segments"][-1]["code_digest"] != digest:
            raise RuntimeError(f"{checkpoint} was trained by other training code")
        if saved.get("text_digest") != vectors:
            raise RuntimeError(f"{checkpoint} was trained on other text vectors")
        # A finished run selects nothing more; an unfinished one must go on with its prior.
        this_prior = None if prior is None else text_digest(prior)
        if not finished and saved.get("prior_digest") != this_prior:
            raise RuntimeError(f"{checkpoint} was selected with another prior")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["rng_cpu"])
        if device == "cuda" and saved.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(saved["rng_cuda"])
        log(f"resumed after epoch {state['epoch']}")
    resumed_after = state["epoch"]
    if state["epoch"] < int(c["max_epochs"]) and state["bad"] < int(c["patience"]):
        state.setdefault("segments", []).append(
            {"from_epoch": state["epoch"] + 1, "to_epoch": None, "code_digest": digest}
        )
    gen = torch.Generator(device="cpu")
    batch, n = int(c["batch_size"]), len(positives)
    t0 = time.time()
    while state["epoch"] < int(c["max_epochs"]) and state["bad"] < int(c["patience"]):
        model.train()
        gen.manual_seed(seed * 1_000_003 + state["epoch"])
        order = torch.randperm(n, generator=gen).to(device)
        total = torch.zeros((), device=device)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            value = loss(model, text, history[idx], lengths[idx], positives[idx], users[idx],
                         trained_items, log_p, c, gen)  # fmt: skip
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            total += value.detach() * len(idx)
        state["epoch"] += 1
        point = {"epoch": state["epoch"], "loss": float(total) / n}
        if betas is None:
            metrics = evaluate(scorer(model, text, device), ds, valid, ks, chunk, device)
            score = metrics["all"][select]
            improved = score > state["best"]
            if improved:
                state.update(best=score, best_epoch=state["epoch"], best_metrics=metrics)
                state["best_state"] = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
        else:
            # One scoring of the cases, ranked once per β; each β keeps its own best pass.
            results = evaluate_offsets(
                scorer(model, text, device), ds, valid, ks, chunk, offsets, device
            )
            scores = [m["all"][select] for m in results]
            kept, snapshot = state.setdefault("by_beta", {}), None
            for beta, metrics, value in zip(betas, results, scores, strict=True):
                entry = kept.setdefault(beta_key(beta), {"best": -1.0})
                if value > entry["best"]:
                    if snapshot is None:
                        snapshot = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                    entry.update(best=value, best_epoch=state["epoch"], best_metrics=metrics,
                                 best_state=snapshot)  # fmt: skip
            improved = snapshot is not None
            top = max(betas, key=lambda b: (kept[beta_key(b)]["best"], -b))  # ties: the smaller β
            entry = kept[beta_key(top)]
            state.update(best=entry["best"], best_epoch=entry["best_epoch"], best_beta=top,
                         best_metrics=entry["best_metrics"], best_state=entry["best_state"])  # fmt: skip
            score = max(scores)
            point["beta"] = betas[scores.index(score)]
            point["by_beta"] = {beta_key(b): v for b, v in zip(betas, scores, strict=True)}
        state["bad"] = 0 if improved else state["bad"] + 1
        state["curve"].append({**point, select: score})
        state["segments"][-1]["to_epoch"] = state["epoch"]
        log(f"seed {seed} epoch {state['epoch']}: loss {float(total) / n:.4f} {select} {score:.4f}"
            + (f" at beta {point['beta']:g}" if betas is not None else ""))  # fmt: skip
        tmp = checkpoint.with_name(checkpoint.name + ".tmp")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "state": state,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
                "text_dim": text.shape[1],
                "text_digest": vectors,
                "prior_digest": None if prior is None else text_digest(prior),
            },
            tmp,
        )
        tmp.replace(checkpoint)
        if after_checkpoint:
            after_checkpoint()
    with_prior = {}
    if betas is not None:
        with_prior["prior"] = {
            "betas": betas,
            "best_beta": state["best_beta"],
            "by_beta": {
                key: {"best_epoch": entry["best_epoch"], "metrics": entry["best_metrics"]}
                for key, entry in state["by_beta"].items()
            },
        }
    return {
        "text_digest": vectors,
        "best_epoch": state["best_epoch"],
        "epochs": state["epoch"],
        "stopped": "patience" if state["bad"] >= int(c["patience"]) else "max_epochs",
        "metrics": state["best_metrics"],
        **with_prior,
        "curve": state["curve"],
        "seconds_this_run": round(time.time() - t0, 1),
        "resumed_after_epoch": resumed_after,
        "segments": state.get("segments"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256_16": file_digest(checkpoint) if checkpoint.exists() else None,
    }


def load_best(
    c: dict,
    checkpoint: Path,
    device: str,
    text: np.ndarray | None = None,
    beta: float | None = None,
) -> ContentTwoTower:
    """The best pass's model; with `text`, the vectors it will score with, which must be the ones
    it was trained on (checkpoints written before the digest was kept are not checked). With
    `beta`, the best pass at that β of a run that scored with a prior; without, the best pass
    at its best β."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if text is not None and saved.get("text_digest") not in (None, text_digest(text)):
        raise RuntimeError(f"{checkpoint} was trained on other text vectors")
    state = saved["state"]
    if beta is not None:
        if beta_key(beta) not in state.get("by_beta", {}):
            raise KeyError(f"{checkpoint} kept no pass at beta {beta:g}")
        state = state["by_beta"][beta_key(beta)]
    model = ContentTwoTower(int(saved["text_dim"]), c).to(device)
    model.load_state_dict(state["best_state"])
    return model.eval()


def kept_beta(checkpoint: Path) -> float | None:
    """The β at which a run that scored with a prior did best on its selection cases; None for a
    run without a prior."""
    return torch.load(checkpoint, map_location="cpu", weights_only=False)["state"].get("best_beta")
