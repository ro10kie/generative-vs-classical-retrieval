"""SASRec trained with cross-entropy over the items that have a training row (docs/design.md, 8.4).

The model follows RecBole 1.2.1's SASRec (recbole/model/sequential_recommender/sasrec.py and
recbole/properties/model/SASRec.yaml, read 2026-12-06): item embeddings plus learned position
embeddings, LayerNorm and dropout on the input, post-LayerNorm Transformer blocks (multi-head
self-attention, then a two-layer GELU feed-forward, each followed by dropout, a residual and a
LayerNorm), the output at the last history item, and logits as its dot product with the same
item embeddings; weights drawn from N(0, 0.02). It differs in four ways:

- the vocabulary is the items with a training row; the padding row is not among the logits;
- the input is the harness's history (the last 20 items before the case, 8.3-b), from which
  items without a training row are skipped after the cut (8.4); a case left with no item is
  ranked by the popularity rung's list (8.4-a, option b);
- attention uses torch's scaled_dot_product_attention with a causal mask (histories are packed
  to the left, so no position attends to padding);
- one example per training example, every epoch (RecBole's sequential loader does the same);
- early stopping counts only a strictly better validation NDCG@10 as an improvement and stops
  after `patience` epochs without one; RecBole's `early_stopping` (recbole/utils/utils.py) also
  counts an equal value and stops after `stopping_step` + 1 such epochs.

Training checkpoints after every epoch and resumes from the checkpoint (CLAUDE.md, section 8).
The checkpoint records the digest of the training code for each stretch of epochs; an unfinished
run is not resumed with other training code, and the result lists the stretches.
Each epoch ends with the validation metrics; training stops after `patience` epochs without a
better validation NDCG@10, and the best epoch's weights are kept (8.3-f).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from gvcr.m2.harness import Cases, Dataset, Training, evaluate
from gvcr.provenance import code_digest, file_digest

# The model and loop, the early-stopping metric, and the popularity fallback inside that metric.
TRAINING_CODE = ("m2/sasrec", "m2/harness", "m2/baselines")


@dataclass(frozen=True)
class Vocab:
    """Model ids 1..n for the items with a training row, in item-index order; 0 is padding."""

    item_of: np.ndarray  # [n]: item index of model id k + 1
    model_of: np.ndarray  # [n_items]: model id of an item, 0 if it has no training row

    @classmethod
    def from_training(cls, tr: Training) -> Vocab:
        item_of = np.flatnonzero(np.bincount(tr.item, minlength=tr.n_items) > 0)
        model_of = np.zeros(tr.n_items, dtype=np.int64)
        model_of[item_of] = np.arange(1, len(item_of) + 1)
        return cls(item_of, model_of)

    def __len__(self) -> int:
        return len(self.item_of)


def encode(
    history: np.ndarray, hist_len: np.ndarray, vocab: Vocab
) -> tuple[np.ndarray, np.ndarray]:
    """Model ids of the history items, oldest first, items without a training row skipped and
    the rest packed to the left; 0 after the end. Lengths are at least 1 (a padding item)."""
    present = np.arange(history.shape[1])[None, :] < hist_len[:, None]
    ids = np.where(present, vocab.model_of[np.where(present, history, 0)], 0)
    order = np.argsort(ids == 0, axis=1, kind="stable")  # kept items first, in their order
    packed = np.take_along_axis(ids, order, axis=1)
    return packed, np.maximum((packed > 0).sum(1), 1)


class Block(nn.Module):
    def __init__(
        self, hidden: int, inner: int, heads: int, p_hidden: float, p_attn: float, eps: float
    ):
        super().__init__()
        self.heads, self.p_attn = heads, p_attn
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden, eps=eps)
        self.ff1 = nn.Linear(hidden, inner)
        self.ff2 = nn.Linear(inner, hidden)
        self.ln2 = nn.LayerNorm(hidden, eps=eps)
        self.drop = nn.Dropout(p_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, hidden = x.shape
        q, k, v = self.qkv(x).view(b, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.p_attn if self.training else 0.0
        )
        x = self.ln1(x + self.drop(self.out(a.transpose(1, 2).reshape(b, length, hidden))))
        return self.ln2(x + self.drop(self.ff2(F.gelu(self.ff1(x)))))


class SASRec(nn.Module):
    def __init__(self, n_items: int, max_len: int, c: dict):
        super().__init__()
        hidden, eps = int(c["hidden"]), float(c["layer_norm_eps"])
        self.item = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.position = nn.Embedding(max_len, hidden)
        self.ln = nn.LayerNorm(hidden, eps=eps)
        self.drop = nn.Dropout(float(c["dropout_hidden"]))
        self.blocks = nn.ModuleList(
            Block(hidden, int(c["inner"]), int(c["heads"]), float(c["dropout_hidden"]),
                  float(c["dropout_attn"]), eps)
            for _ in range(int(c["layers"]))
        )  # fmt: skip
        std = float(c["init_std"])
        for m in self.modules():
            if isinstance(m, nn.Linear | nn.Embedding):
                nn.init.normal_(m.weight, 0.0, std)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The output at each sequence's last item, [b, hidden]."""
        positions = torch.arange(seq.shape[1], device=seq.device)
        x = self.drop(self.ln(self.item(seq) + self.position(positions)[None]))
        for block in self.blocks:
            x = block(x)
        return x[torch.arange(len(seq), device=seq.device), lengths - 1]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Scores of the vocabulary's items (model ids 1..n), [b, n]."""
        return h @ self.item.weight[1:].T


def scorer(
    model: SASRec,
    vocab: Vocab,
    fallback: np.ndarray,
    device: str,
    offset: np.ndarray | None = None,
) -> Callable:
    """Scores over the item table for the harness: -inf for items without a training row. A
    case none of whose history items has a training row gets `fallback`, the popularity rung's
    scores (8.4-a, option b). `offset` [n_items] is added to the model's score of every item it
    scores (the window's term, 8.11-j); a case that gets the fallback does not take it."""
    item_of = torch.from_numpy(vocab.item_of).to(device)
    fallback_t = torch.from_numpy(fallback.astype(np.float32)).to(device)
    shift = None
    if offset is not None:
        if offset.shape != fallback.shape or not np.isfinite(offset[vocab.item_of]).all():
            raise ValueError("offset must hold a finite value for every item with a training row")
        shift = torch.from_numpy(offset[vocab.item_of].astype(np.float32)).to(device)

    @torch.no_grad()
    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        model.eval()
        seq, lengths = encode(history, hist_len, vocab)
        seq_t = torch.from_numpy(seq).to(device)
        h = model(seq_t, torch.from_numpy(lengths).to(device))
        out = torch.full((len(seq), len(fallback)), -math.inf, device=device)
        logits = model.logits(h)
        out[:, item_of] = logits if shift is None else logits + shift
        empty = ~(seq_t > 0).any(1)
        out[empty] = fallback_t
        return out

    return score


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(
    c: dict,
    ev: dict,
    tr: Training,
    ds: Dataset,
    valid: Cases,
    seed: int,
    device: str,
    checkpoint: Path,
    fallback: np.ndarray,
    after_checkpoint: Callable[[], None] | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Train one seed; returns the best epoch's validation metrics and the training curve. The
    checkpoint file holds the latest epoch and the best weights; it is resumed if present.
    `fallback`: the popularity scores for cases with nothing to read (see `scorer`)."""
    # Set here and not left as found: another rung trained in this process may have changed it.
    torch.set_float32_matmul_precision(str(c.get("matmul_precision", "highest")))
    vocab = Vocab.from_training(tr)
    cap, ks, chunk = int(ev["history_cap"]), [int(k) for k in ev["ks"]], int(ev["case_chunk"])
    select = ev["select"]
    seq, lengths = encode(tr.examples.history, tr.examples.hist_len, vocab)
    seq_t = torch.from_numpy(seq).to(device)
    len_t = torch.from_numpy(lengths).to(device)
    target_t = torch.from_numpy(vocab.model_of[tr.examples.target] - 1).to(device)
    if (target_t < 0).any() or (len_t != torch.from_numpy(tr.examples.hist_len).to(device)).any():
        raise RuntimeError("a training example holds an item without a training row")

    _set_seed(seed)
    model = SASRec(len(vocab), cap, c).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=float(c["lr"]), weight_decay=float(c["weight_decay"])
    )
    state = {"epoch": 0, "best": -1.0, "best_epoch": 0, "bad": 0, "curve": [], "best_state": None}
    if checkpoint.exists():
        # Loaded to the CPU: the random-number states must stay CPU byte tensors, and the
        # weights and optimizer state are copied to the model's device by load_state_dict.
        saved = load_checkpoint(checkpoint)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        state = saved["state"]
        finished = state["epoch"] >= int(c["max_epochs"]) or state["bad"] >= int(c["patience"])
        written_by = (state.get("segments") or [{}])[-1].get("code_digest")
        if not finished and written_by != code_digest(*TRAINING_CODE):
            raise RuntimeError(
                f"{checkpoint} was trained by other training code ({written_by}); delete it to "
                "train this configuration again"
            )
        torch.set_rng_state(saved["rng_cpu"])
        if device == "cuda" and saved.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(saved["rng_cuda"])
        log(f"resumed after epoch {state['epoch']}")
    resumed_after = state["epoch"]
    if state["epoch"] < int(c["max_epochs"]) and state["bad"] < int(c["patience"]):
        segments = state.setdefault("segments", [])
        segments.append(
            {
                "from_epoch": state["epoch"] + 1,
                "to_epoch": None,
                "code_digest": code_digest(*TRAINING_CODE),
            }
        )
    gen = torch.Generator(device="cpu")
    batch, n = int(c["batch_size"]), len(seq)
    t0 = time.time()
    while state["epoch"] < int(c["max_epochs"]) and state["bad"] < int(c["patience"]):
        model.train()
        # The shuffle of epoch e depends on (seed, e) only, so a resumed run shuffles as an
        # uninterrupted one would.
        gen.manual_seed(seed * 1_000_003 + state["epoch"])
        order = torch.randperm(n, generator=gen).to(device)
        total_t = torch.zeros((), device=device)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            loss = F.cross_entropy(model.logits(model(seq_t[idx], len_t[idx])), target_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_t += loss.detach() * len(idx)  # summed on the device: no sync per step
        total = float(total_t)
        state["epoch"] += 1
        segments[-1]["to_epoch"] = state["epoch"]
        metrics = evaluate(scorer(model, vocab, fallback, device), ds, valid, ks, chunk, device)
        value = metrics["all"][select]
        state["curve"].append({"epoch": state["epoch"], "loss": total / n, select: value})
        if value > state["best"]:
            state.update(best=value, best_epoch=state["epoch"], bad=0, best_metrics=metrics)
            state["best_state"] = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            state["bad"] += 1
        log(f"seed {seed} epoch {state['epoch']}: loss {total / n:.4f} {select} {value:.4f}")
        tmp = checkpoint.with_name(checkpoint.name + ".tmp")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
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
        "best_epoch": state["best_epoch"],
        "epochs": state["epoch"],
        "stopped": "patience" if state["bad"] >= int(c["patience"]) else "max_epochs",
        "metrics": state["best_metrics"],
        "curve": state["curve"],
        "seconds_this_run": round(time.time() - t0, 1),
        "resumed_after_epoch": resumed_after,  # 0: trained in one go
        # epochs trained by each version of the training code; None for a checkpoint written
        # before stretches were recorded
        "segments": state.get("segments"),
        "checkpoint_sha256_16": file_digest(checkpoint) if checkpoint.exists() else None,
        "vocab_items": len(vocab),
    }


def load_best(
    c: dict, ev: dict, tr: Training, checkpoint: Path, device: str
) -> tuple[SASRec, Vocab]:
    """The best epoch's model from a finished run's checkpoint."""
    vocab = Vocab.from_training(tr)
    model = SASRec(len(vocab), int(ev["history_cap"]), c).to(device)
    model.load_state_dict(load_checkpoint(checkpoint)["state"]["best_state"])
    return model.eval(), vocab


def load_checkpoint(checkpoint: Path) -> dict:
    """A checkpoint written by `train`, every tensor on the CPU."""
    return torch.load(checkpoint, map_location="cpu", weights_only=False)
