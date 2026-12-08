"""Popularity and co-visitation, the first two rungs of milestone 2's ladder (docs/design.md, 8.4).

Both are computed once from every training row, rows with an empty history included (8.3-h).
Neither can recommend an item without a training row: such an item scores -inf, below every
item the rung can score (8.3-d).

Also a reference that is no rung of the ladder (8.10): the items nearest in frozen text vectors
to a case's most recent history item, with nothing fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from gvcr.m2.harness import Training

MS_PER_DAY = 86_400_000


def has_training_rows(tr: Training) -> np.ndarray:
    return np.bincount(tr.item, minlength=tr.n_items) > 0


def window_counts(tr: Training, days: int, valid_start_ms: int) -> np.ndarray:
    """Each item's training rows in the last `days` days before the first cut-off (0: all
    training rows), as float64; 0 for an item with none."""
    in_window = tr.ts >= valid_start_ms - days * MS_PER_DAY if days else np.ones(len(tr.ts), bool)
    return np.bincount(tr.item[in_window], minlength=tr.n_items).astype(np.float64)


def window_term(tr: Training, days: int, valid_start_ms: int) -> np.ndarray:
    """The term of 8.11-j that SASRec's and the decoder's scores may take, for every item of the
    table: the log of the item's add-one count in the popularity rung's window over its add-one
    count in the whole training period, which is the difference of the two add-one log shares
    less a constant that moves no rank. At most 0: 0 for an item whose training rows all lie in
    the window and for an item without any, and lower the more of an item's rows are older."""
    in_window, in_all = window_counts(tr, days, valid_start_ms), window_counts(tr, 0, 0)
    return np.log((in_window + 1.0) / (in_all + 1.0))


def popularity(tr: Training, days: int, valid_start_ms: int) -> np.ndarray:
    """`window_counts`, with -inf for an item without training rows."""
    counts = window_counts(tr, days, valid_start_ms)
    counts[~has_training_rows(tr)] = -np.inf
    return counts


def popularity_scorer(scores: np.ndarray, device: str = "cpu"):
    """The same list for every case; on `device` (Home_and_Kitchen's 763.6K items are ranked on
    a GPU, 8.9-a)."""
    row = torch.from_numpy(scores).to(device)

    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        return row.expand(len(history), -1)

    return score


@dataclass(frozen=True)
class Neighbours:
    """Each item's co-visitation neighbours, heaviest first: those of item i are
    indices[indptr[i]:indptr[i + 1]], with the weights at the same places."""

    indptr: np.ndarray  # int64 [n_items + 1]
    indices: np.ndarray  # int32
    weights: np.ndarray  # float64


def covisitation(tr: Training, window: int, distance_decay: float, top_k: int) -> Neighbours:
    """For items i and j at most `window` positions apart in a user's training rows, j after i,
    the pair (i, j) gains distance_decay ** (distance - 1). Weights are summed over users, and
    the `top_k` heaviest j are kept for each i (equal weights: the smaller j first)."""
    n = tr.n_items
    keys, gains = [], []
    for d in range(1, window + 1):
        same_user = tr.user[d:] == tr.user[:-d]
        first, then = tr.item[:-d][same_user], tr.item[d:][same_user]
        keys.append(first.astype(np.int64) * n + then)
        gains.append(np.full(len(first), distance_decay ** (d - 1)))
    key, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    weight = np.bincount(inverse, weights=np.concatenate(gains))
    first, then = key // n, key % n
    order = np.lexsort((then, -weight, first))
    first, then, weight = first[order], then[order], weight[order]
    group_start = np.searchsorted(first, first, side="left")
    keep = np.arange(len(first)) - group_start < top_k
    first, then, weight = first[keep], then[keep], weight[keep]
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(first, minlength=n))
    return Neighbours(indptr, then.astype(np.int32), weight)


def covisitation_scorer(
    nb: Neighbours, recency_decay: float, fill: np.ndarray, device: str = "cpu"
):
    """A case's score for item j is the sum over its history items h of
    recency_decay ** r * weight(h, j), where r = 0 for the most recent item. Items with a
    positive score come first, by score; the rest follow in the order of `fill` (popularity
    counts, -inf for items without training rows), so a list is never left to the item index.
    The fill is mapped into [-1, 0) rather than the scores shifted up: a score from an old history
    item can be below float64's resolution at 1.0 (0.03 ** 11 is about 2e-17). On a GPU the
    scores are summed with deterministic accumulation, in the same order as on the CPU."""
    finite = np.isfinite(fill)
    below = np.where(finite, fill / (fill[finite].max() + 1.0) - 1.0, -np.inf)  # in [-1, 0)
    fill_t = torch.from_numpy(below).to(device)

    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        b, cap = history.shape
        slot = np.arange(cap)[None, :]
        present = slot < hist_len[:, None]
        case, slot_of = np.nonzero(present)
        h = history[case, slot_of]
        recency = recency_decay ** (hist_len[case] - 1 - slot_of)
        start, count = nb.indptr[h], nb.indptr[h + 1] - nb.indptr[h]
        total = int(count.sum())
        offset = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
        at = np.repeat(start, count) + offset
        cov = torch.zeros((b, len(fill)), dtype=torch.float64, device=device)
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)  # a GPU's atomic adds would vary the order
        try:
            cov.index_put_(
                (
                    torch.from_numpy(np.repeat(case, count)).to(device),
                    torch.from_numpy(nb.indices[at].astype(np.int64)).to(device),
                ),
                torch.from_numpy(np.repeat(recency, count) * nb.weights[at]).to(device),
                accumulate=True,
            )
        finally:
            torch.use_deterministic_algorithms(deterministic)
        return torch.where(cov > 0, cov, fill_t.expand(b, -1))

    return score


def text_neighbours_scorer(text: np.ndarray, device: str = "cpu"):
    """A reference with nothing fitted (8.10): a case's score for an item is the cosine of the
    item's frozen text vector with that of the case's most recent history item. It reads no
    training row, so an item with or without one is scored alike; the history item itself comes
    first (history items are not removed, 8.3-f)."""
    vectors = torch.from_numpy(np.ascontiguousarray(text, dtype=np.float32)).to(device)
    vectors = vectors / vectors.norm(dim=1, keepdim=True)

    def score(history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        last = history[np.arange(len(history)), hist_len - 1].astype(np.int64)
        return vectors[torch.from_numpy(last).to(device)] @ vectors.T

    return score
