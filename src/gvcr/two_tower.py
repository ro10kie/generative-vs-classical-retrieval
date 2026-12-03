"""Two-tower retriever: session tower, sampled-softmax objective and training loop
(docs/design.md, sections 6.1 and 6.2).

Item tower: an embedding table over item indices (aid + 1; 0 is padding). Session tower: the
session's click embeddings through a one-layer GRU and a linear projection. Both sides are
L2-normalised; a score is their cosine divided by a temperature.

Objective, per target position, softmax over the true next item and a set of negatives:

- in-batch: every distinct target item in the batch is a candidate for every position;
- uniform (when n_uniform > 0): items drawn uniformly from the catalogue, shared by the batch;
- logQ (when enabled): each candidate's logit is reduced by the log of how often the sampler is
  expected to put it into the batch. In-batch candidates arrive in proportion to their training
  click frequency p_i, so log(P * p_i) for P target positions; uniform ones log(K / (N - 1)).
  Without it, popular items are pushed down simply for being frequent negatives.
- a uniform negative equal to the position's true item is masked out.
- reject_session_targets (off by default; docs/design.md, 6.1-f): an in-batch candidate whose
  every occurrence among the batch's targets is in the position's own session is not one of
  its negatives; an item that another session of the batch also has as a target stays.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from gvcr.sequences import Sequences


@dataclass(frozen=True)
class TowerParams:
    dim: int = 128
    hidden: int = 256
    temperature: float = 0.05
    logq: bool = True
    n_uniform: int = 8192
    reject_session_targets: bool = False
    epochs: int = 3
    batch_sessions: int = 512
    lr: float = 1e-3
    grad_clip: float = 1.0
    checkpoint_every: int = 2000  # steps
    seed: int = 0

    @classmethod
    def from_config(cls, section: dict, seed: int) -> TowerParams:
        names = {f for f in cls.__dataclass_fields__ if f != "seed"}
        return cls(**{k: section[k] for k in names if k in section}, seed=seed)


class TwoTower(nn.Module):
    def __init__(self, n_items: int, dim: int, hidden: int):
        super().__init__()
        self.item = nn.Embedding(n_items, dim, padding_idx=0)
        nn.init.normal_(self.item.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, dim)

    def session_states(self, items: torch.Tensor) -> torch.Tensor:
        """Session vectors after every position: [B, T, dim], normalised. Position j only
        depends on items 0 .. j (the GRU is causal); right padding never reaches real positions."""
        h, _ = self.gru(self.item(items))
        return F.normalize(self.out(h), dim=-1)

    def empty_session(self) -> torch.Tensor:
        """The session vector before any click (GRU state zero): normalised output bias."""
        return F.normalize(self.out.bias, dim=-1)

    def item_vectors(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Normalised item vectors: all of them, or those of `ids` only."""
        weight = self.item.weight if ids is None else self.item(ids)
        return F.normalize(weight, dim=-1)


def log_sampling_rates(counts: np.ndarray) -> torch.Tensor:
    """log p_i of each item under the in-batch sampler: training target frequency, add-one
    smoothed so unseen items have a finite rate."""
    counts = counts.astype(np.float64) + 1.0
    return torch.from_numpy(np.log(counts / counts.sum())).float()


def own_session_only(
    sessions: torch.Tensor, target: torch.Tensor, n_candidates: int
) -> torch.Tensor:
    """[P, U]: True where in-batch candidate u reached the batch only through position p's own
    session (all of the item's occurrences among the batch's targets are in that session), except
    p's own true item. sessions: [P] the batch row of each position; target: [P] the candidate
    index of each position's true item."""
    n_sessions = int(sessions.max()) + 1
    counts = torch.bincount(
        sessions * n_candidates + target, minlength=n_sessions * n_candidates
    ).view(n_sessions, n_candidates)  # occurrences of each candidate in each session
    only_here = counts == counts.sum(dim=0, keepdim=True)  # False where the session has none
    mask = only_here[sessions]
    mask[torch.arange(len(target), device=target.device), target] = False
    return mask


def sampled_softmax_loss(
    queries: torch.Tensor,
    positives: torch.Tensor,
    model: TwoTower,
    log_p: torch.Tensor,
    p: TowerParams,
    generator: torch.Generator | None = None,
    sessions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean cross-entropy over P positions. queries: [P, dim] normalised; positives: [P];
    sessions: [P] the batch row of each position, needed with reject_session_targets."""
    n_items = model.item.num_embeddings
    candidates, target = torch.unique(positives, return_inverse=True)
    logits = queries @ model.item_vectors(candidates).T / p.temperature  # [P, U]
    if p.logq:
        logits = logits - (math.log(len(positives)) + log_p[candidates])[None, :]
    if p.reject_session_targets:
        if sessions is None:
            raise ValueError("reject_session_targets needs the session of every position")
        own = own_session_only(sessions, target, len(candidates))
        logits = logits.masked_fill(own, float("-inf"))
    parts = [logits]
    if p.n_uniform:
        uniform = torch.randint(
            1, n_items, (p.n_uniform,), device=queries.device, generator=generator
        )
        u_logits = queries @ model.item_vectors(uniform).T / p.temperature  # [P, K]
        if p.logq:
            u_logits = u_logits - math.log(p.n_uniform / (n_items - 1))
        u_logits = u_logits.masked_fill(uniform[None, :] == positives[:, None], float("-inf"))
        parts.append(u_logits)
    return F.cross_entropy(torch.cat(parts, dim=1).float(), target)


def batch_loss(
    model: TwoTower,
    items: torch.Tensor,
    log_p: torch.Tensor,
    p: TowerParams,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Loss for a batch of right-padded sequences [B, T]: position j predicts item j + 1."""
    inputs, targets = items[:, :-1], items[:, 1:]
    mask = targets != 0
    rows = torch.arange(items.shape[0], device=items.device)[:, None].expand_as(targets)
    autocast = items.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        states = model.session_states(inputs)
    queries = F.normalize(states[mask].float(), dim=-1)
    return sampled_softmax_loss(
        queries, targets[mask], model, log_p, p, generator, sessions=rows[mask]
    )


def _save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(
    seq: Sequences,
    n_items: int,
    counts: np.ndarray,
    p: TowerParams,
    device: str,
    checkpoint: Path | None = None,
    log=print,
    after_checkpoint=None,
) -> tuple[TwoTower, list[float]]:
    """Train from scratch, or resume from `checkpoint` if it exists. Batches are a fixed,
    seeded permutation per epoch and the uniform-negative generator is reseeded per step, so a
    resumed run takes the same steps as an uninterrupted one. Returns the model and the mean
    loss of each completed epoch. `after_checkpoint` is called after every checkpoint write
    (for example to commit a network volume, so a restarted container sees it)."""
    torch.manual_seed(p.seed)
    model = TwoTower(n_items, p.dim, p.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p.lr)
    log_p = log_sampling_rates(counts).to(device)
    epoch, step, epoch_losses, running = 0, 0, [], []
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        # Compared as TowerParams: a setting added later reads as its default in older checkpoints.
        if TowerParams(**state["params"]) != p:
            raise ValueError(f"{checkpoint} was written with different parameters")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        epoch, step = state["epoch"], state["step"]
        epoch_losses, running = state["epoch_losses"], state["running"]
        log(f"resumed at epoch {epoch} step {step}")

    n_batches = math.ceil(len(seq) / p.batch_sessions)
    generator = torch.Generator(device=device)
    model.train()
    while epoch < p.epochs:
        order = np.random.default_rng([p.seed, epoch]).permutation(len(seq))
        while step < n_batches:
            rows = np.sort(order[step * p.batch_sessions : (step + 1) * p.batch_sessions])
            items = torch.from_numpy(seq.items[rows]).to(device)
            generator.manual_seed(p.seed * 1_000_003 + epoch * 100_003 + step)
            loss = batch_loss(model, items, log_p, p, generator)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), p.grad_clip)
            opt.step()
            running.append(loss.item())
            step += 1
            if step % 500 == 0:
                log(f"epoch {epoch} step {step}/{n_batches} loss {np.mean(running[-500:]):.4f}")
            if checkpoint is not None and step % p.checkpoint_every == 0:
                _save(checkpoint, _state(model, opt, p, epoch, step, epoch_losses, running))
                if after_checkpoint:
                    after_checkpoint()
        epoch_losses.append(float(np.mean(running)))
        epoch, step, running = epoch + 1, 0, []
        if checkpoint is not None:
            _save(checkpoint, _state(model, opt, p, epoch, step, epoch_losses, running))
            if after_checkpoint:
                after_checkpoint()
    model.eval()
    return model, epoch_losses


def _state(model, opt, p, epoch, step, epoch_losses, running) -> dict:
    return {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "params": asdict(p),
        "epoch": epoch,
        "step": step,
        "epoch_losses": epoch_losses,
        "running": running,
    }
