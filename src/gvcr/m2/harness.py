"""The evaluation harness of milestone 2 (docs/design.md, 8.3).

- Cases (8.3-b): every row of the period with a non-empty history; its history is the last
  `cap` items before it, of any period, oldest first. Training examples are built the same way
  from training rows.
- The catalogue (8.3-d): validation cases rank the items first seen before the test period; test
  cases rank every item.
- Seen and unseen (8.3-e): a case is seen when its target has a training row.
- Metrics (8.3-f): Recall@K and NDCG@K from the target's rank; equal scores are ordered by the
  item's index (a hash order, gvcr.m2.data); nothing is removed from a ranking; a target the rung
  gives -inf is not in its list, which counts as a miss at every K.
- The random line (8.3-d): what a list of K unseen items drawn at random would score.

A rung sees only a case's history (`ScoreFn`) and what it is fitted on (`Training`): never the
target, the item table, or when an item first occurs. The test period's rows are loaded only by
`load_dataset(cfg, allow_heldout=True)`, which gvcr.m2.heldout.evaluate_test and, for a step
scored on Modal, gvcr.m2.runs.score_final_tests call (8.3-i), and gvcr.m2.prepare for counts
without any prediction (8.3-i, step 1); without it the Dataset holds no test-period row, so no
case, history or count can come from that period.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from gvcr.m2.data import PERIODS, M2Paths

PERIOD_CODE = {name: code for code, name in enumerate(PERIODS)}

# history [b, cap] int32, oldest first, -1 after the last item; hist_len [b] int32
#   -> scores [b, n_items] over every item of the item table (float; -inf: not in the list)
ScoreFn = Callable[[np.ndarray, np.ndarray], "torch.Tensor | np.ndarray"]

MISS = np.iinfo(np.int64).max  # the rank of a target that is not in the rung's list


class HeldoutAccessError(RuntimeError):
    pass


@dataclass(frozen=True)
class Dataset:
    """The converted tables of one category as arrays. Rows are sorted by user and position,
    and every user's positions are 0, 1, ..., n - 1 (checked on load), so the row of a user's
    item at position p is the row at position 0 plus p. Without `heldout`, the test period's
    rows are left out; they are the last rows of their users, so the positions stay 0..n-1."""

    user: np.ndarray  # int32
    item: np.ndarray  # int32
    ts: np.ndarray  # int64
    pos: np.ndarray  # int32
    period: np.ndarray  # int8
    item_train_rows: np.ndarray  # int32 [n_items]
    item_first_period: np.ndarray  # int8 [n_items]
    heldout: bool = False  # whether the test period's rows are loaded

    @property
    def n_items(self) -> int:
        return len(self.item_train_rows)

    @property
    def item_seen(self) -> np.ndarray:
        return self.item_train_rows > 0


def check_layout(user: np.ndarray, pos: np.ndarray) -> None:
    """Rows sorted by user, positions 0..n-1 per user, nothing in between."""
    if len(user) == 0:
        raise ValueError("no rows")
    starts = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])
    # A row's position must be the number of rows since its user's first row.
    expected = np.arange(len(user)) - np.repeat(starts, np.diff(np.r_[starts, len(user)]))
    if np.any(user[1:] < user[:-1]) or not np.array_equal(pos, expected):
        raise ValueError("rows are not sorted by user with positions 0..n-1")


def load_dataset(cfg: dict, allow_heldout: bool = False) -> Dataset:
    """The category's tables; the test period's rows only with `allow_heldout` (8.3-i)."""
    paths = M2Paths.from_config(cfg)
    inter = pl.read_parquet(paths.interactions)
    if not allow_heldout:
        inter = inter.filter(pl.col("period") != PERIOD_CODE["test"])
    items = pl.read_parquet(paths.items).sort("item")
    if not np.array_equal(items["item"].to_numpy(), np.arange(items.height)):
        raise ValueError("items are not numbered 0..n-1")
    ds = Dataset(
        user=inter["user"].to_numpy().astype(np.int32),
        item=inter["item"].to_numpy().astype(np.int32),
        ts=inter["ts"].to_numpy().astype(np.int64),
        pos=inter["pos"].to_numpy().astype(np.int32),
        period=inter["period"].to_numpy().astype(np.int8),
        item_train_rows=items["train_rows"].to_numpy().astype(np.int32),
        item_first_period=items["first_period"].to_numpy().astype(np.int8),
        heldout=allow_heldout,
    )
    check_layout(ds.user, ds.pos)
    return ds


@dataclass(frozen=True)
class Cases:
    period: str
    row: np.ndarray  # int64: the case's row in the Dataset arrays
    user: np.ndarray  # int32
    ts: np.ndarray  # int64
    target: np.ndarray  # int32: the item of the case's row
    history: (
        np.ndarray
    )  # int32 [n, cap]: the last cap items before the case, oldest first, -1 after
    hist_len: np.ndarray  # int32: min(position, cap)
    full_len: np.ndarray  # int32: the position, i.e. the length of the history before the cut

    def __len__(self) -> int:
        return len(self.row)


def _build_cases(ds: Dataset, period: str, cap: int) -> Cases:
    if period == "test" and not ds.heldout:
        raise HeldoutAccessError(
            "the Dataset holds no test-period rows: load_dataset(cfg, allow_heldout=True) is "
            "called only by gvcr.m2.heldout.evaluate_test and for counts (8.3-i)"
        )
    rows = np.flatnonzero((ds.period == PERIOD_CODE[period]) & (ds.pos >= 1))
    full_len = ds.pos[rows]
    hist_len = np.minimum(full_len, cap).astype(np.int32)
    # The history's first item is hist_len rows before the case, in the same user's rows.
    offsets = np.arange(cap)
    inside = offsets[None, :] < hist_len[:, None]
    source = np.where(inside, (rows - hist_len)[:, None] + offsets[None, :], 0)
    history = np.where(inside, ds.item[source], -1).astype(np.int32)
    return Cases(
        period=period,
        row=rows,
        user=ds.user[rows],
        ts=ds.ts[rows],
        target=ds.item[rows],
        history=history,
        hist_len=hist_len,
        full_len=full_len.astype(np.int32),
    )


def cases(ds: Dataset, period: str, cap: int) -> Cases:
    """The cases of a period ("valid" or "test"), or the training examples ("train"). Test-period
    cases need a Dataset loaded with allow_heldout=True."""
    return _build_cases(ds, period, cap)


def tenth_users(user_ids: Sequence[str]) -> np.ndarray:
    """Per user index (user_ids in the users table's order): whether the user is in the fixed
    tenth of 8.3-j, the users whose user_id's SHA-256 is 0 modulo 10. It depends on the user's
    own id alone, not on which other users exist, in any period."""
    return np.fromiter(
        (int(hashlib.sha256(u.encode()).hexdigest(), 16) % 10 == 0 for u in user_ids),
        dtype=bool,
        count=len(user_ids),
    )


def load_tenth_users(cfg: dict) -> np.ndarray:
    """`tenth_users` of the configured category, by user index."""
    users = pl.read_parquet(M2Paths.from_config(cfg).users).sort("user")
    if not np.array_equal(users["user"].to_numpy(), np.arange(users.height)):
        raise ValueError("users are not numbered 0..n-1")
    return tenth_users(users["user_id"].to_list())


def development_tenth(cs: Cases, in_tenth: np.ndarray) -> Cases:
    """The fixed tenth of a period's cases that runs on a large category select on (8.3-j,
    8.9-d): the cases of the users `in_tenth` marks (`load_tenth_users`). A user's cases are kept
    or left out together."""
    keep = in_tenth[cs.user]
    if not keep.any():
        raise ValueError("the tenth holds no case")
    return Cases(
        period=cs.period, row=cs.row[keep], user=cs.user[keep], ts=cs.ts[keep],
        target=cs.target[keep], history=cs.history[keep], hist_len=cs.hist_len[keep],
        full_len=cs.full_len[keep],
    )  # fmt: skip


@dataclass(frozen=True)
class Training:
    """What a rung is fitted on (8.3-c, 8.3-h): every training row, its empty-history rows
    included, and the training examples (rows with a non-empty history, cut as a case's)."""

    n_items: int
    user: np.ndarray
    item: np.ndarray
    ts: np.ndarray
    pos: np.ndarray
    examples: Cases


def training(ds: Dataset, cap: int) -> Training:
    rows = ds.period == PERIOD_CODE["train"]
    return Training(
        n_items=ds.n_items,
        user=ds.user[rows],
        item=ds.item[rows],
        ts=ds.ts[rows],
        pos=ds.pos[rows],
        examples=_build_cases(ds, "train", cap),
    )


def catalogue(ds: Dataset, period: str) -> np.ndarray:
    """Items a case of the period ranks (8.3-d, option b): for validation, the items whose first
    interaction is before the test period; for test, every item."""
    if period == "valid":
        return ds.item_first_period <= PERIOD_CODE["valid"]
    if period == "test":
        return np.ones(ds.n_items, dtype=bool)
    raise ValueError(f"no catalogue for period {period!r}")


def target_ranks(
    scores: torch.Tensor, targets: torch.Tensor, in_catalogue: torch.Tensor
) -> torch.Tensor:
    """1-based rank of each case's target among the catalogue's items: 1 + the items scored
    higher + the items scored equal with a smaller index (8.3-f). Items outside the catalogue do
    not count. -inf marks an item that is not in the rung's list (one it cannot score, 8.3-d, or
    one a shorter list leaves out, 8.3-f): a target scored -inf gets MISS, a miss at every K.
    NaN and +inf are errors."""
    return _ranks(scores, targets, in_catalogue, _checked_before(scores, targets, in_catalogue))


def _checked_before(
    scores: torch.Tensor, targets: torch.Tensor, in_catalogue: torch.Tensor
) -> torch.Tensor:
    """`target_ranks`' checks of its input, and [cases, items] True where a catalogue item has a
    smaller index than the case's target: what a tie is broken by."""
    if scores.ndim != 2 or scores.shape[1] != in_catalogue.shape[0]:
        raise ValueError(f"scores {tuple(scores.shape)} for {in_catalogue.shape[0]} items")
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("scores hold NaN or +inf")
    if not bool(in_catalogue[targets].all()):
        raise ValueError("a target is outside the period's catalogue")
    index = torch.arange(scores.shape[1], device=scores.device)[None, :]
    return (index < targets[:, None]) & in_catalogue


def _ranks(
    scores: torch.Tensor, targets: torch.Tensor, in_catalogue: torch.Tensor, before: torch.Tensor
) -> torch.Tensor:
    target_score = scores.gather(1, targets[:, None].long())
    higher = (scores > target_score) & in_catalogue
    tied_before = (scores == target_score) & before
    rank = 1 + higher.sum(1) + tied_before.sum(1)
    return torch.where(torch.isneginf(target_score[:, 0]), MISS, rank)


def rank_cases(
    score_fn: ScoreFn,
    cs: Cases,
    in_catalogue: np.ndarray,
    chunk: int,
    device: str = "cpu",
) -> np.ndarray:
    """The target's rank for every case, scoring `chunk` cases at a time."""
    mask = torch.from_numpy(np.ascontiguousarray(in_catalogue)).to(device)
    ranks = np.empty(len(cs), dtype=np.int64)
    for start in range(0, len(cs), chunk):
        part = slice(start, start + chunk)
        scores = torch.as_tensor(score_fn(cs.history[part], cs.hist_len[part]), device=device)
        if not scores.is_floating_point():
            scores = scores.double()  # float32 and float64 are ranked as they come
        targets = torch.from_numpy(cs.target[part]).to(device)
        ranks[part] = target_ranks(scores, targets, mask).cpu().numpy()
    return ranks


def rank_cases_offsets(
    score_fn: ScoreFn,
    cs: Cases,
    in_catalogue: np.ndarray,
    chunk: int,
    offsets: torch.Tensor,
    device: str = "cpu",
) -> np.ndarray:
    """As `rank_cases`, once per row of `offsets` [n, n_items]: the target's rank when that row
    is added to every case's scores. A term that depends on the item alone then costs no second
    scoring. The rows are finite, so the scores are checked once. Returns [n, cases]."""
    mask = torch.from_numpy(np.ascontiguousarray(in_catalogue)).to(device)
    offsets = torch.as_tensor(offsets, device=device)
    if not bool(torch.isfinite(offsets).all()):
        raise ValueError("offsets must be finite")
    ranks = np.empty((len(offsets), len(cs)), dtype=np.int64)
    for start in range(0, len(cs), chunk):
        part = slice(start, start + chunk)
        scores = torch.as_tensor(score_fn(cs.history[part], cs.hist_len[part]), device=device)
        if not scores.is_floating_point():
            scores = scores.double()
        targets = torch.from_numpy(cs.target[part]).to(device)
        before = _checked_before(scores, targets, mask)
        for i, row in enumerate(offsets):
            shifted = scores + row.to(scores.dtype)[None, :]
            ranks[i, part] = _ranks(shifted, targets, mask, before).cpu().numpy()
    return ranks


def _block(ranks: np.ndarray, ks: list[int]) -> dict:
    out: dict = {"cases": int(ranks.size)}
    for k in ks:
        hit = ranks <= k
        gain = np.where(hit, 1.0 / np.log2(1.0 + ranks), 0.0)
        out[f"recall@{k}"] = float(hit.mean()) if ranks.size else math.nan
        out[f"ndcg@{k}"] = float(gain.mean()) if ranks.size else math.nan
    return out


def metrics(ranks: np.ndarray, seen: np.ndarray, ks: list[int]) -> dict:
    """Recall@K and NDCG@K over all cases, seen cases and unseen cases (8.3-e, 8.3-f)."""
    return {
        "all": _block(ranks, ks),
        "seen": _block(ranks[seen], ks),
        "unseen": _block(ranks[~seen], ks),
        "unseen_share": float((~seen).mean()) if seen.size else math.nan,
    }


def random_line(n_unseen_items: int, unseen_share: float, ks: list[int]) -> dict:
    """What a list of K items drawn at random from the catalogue's unseen items scores (8.3-d):
    on unseen cases each of the first min(K, U) ranks holds the target with probability 1 / U;
    on seen cases it scores nothing."""
    unseen, seen, every = {}, {}, {}
    for k in ks:
        top = min(k, n_unseen_items)
        recall = top / n_unseen_items if n_unseen_items else 0.0
        ndcg = (
            sum(1.0 / math.log2(1.0 + r) for r in range(1, top + 1)) / n_unseen_items
            if n_unseen_items
            else 0.0
        )
        unseen |= {f"recall@{k}": recall, f"ndcg@{k}": ndcg}
        seen |= {f"recall@{k}": 0.0, f"ndcg@{k}": 0.0}
        every |= {f"recall@{k}": unseen_share * recall, f"ndcg@{k}": unseen_share * ndcg}
    return {"unseen_items": n_unseen_items, "all": every, "seen": seen, "unseen": unseen}


def evaluate(
    score_fn: ScoreFn,
    ds: Dataset,
    cs: Cases,
    ks: list[int],
    chunk: int,
    device: str = "cpu",
    return_ranks: bool = False,
) -> dict:
    """Metrics of one rung on one period's cases, with the period's random line (and, with
    `return_ranks`, every case's rank under "ranks", for error_slices)."""
    in_catalogue = catalogue(ds, cs.period)
    ranks = rank_cases(score_fn, cs, in_catalogue, chunk, device)
    return _evaluated(ranks, ds, cs, in_catalogue, ks, return_ranks)


def _evaluated(
    ranks: np.ndarray, ds: Dataset, cs: Cases, in_catalogue: np.ndarray, ks: list[int],
    return_ranks: bool,
) -> dict:  # fmt: skip
    seen = ds.item_seen[cs.target]
    out = metrics(ranks, seen, ks)
    out["random_line"] = random_line(
        int((in_catalogue & ~ds.item_seen).sum()), out["unseen_share"], ks
    )
    out["catalogue_items"] = int(in_catalogue.sum())
    if return_ranks:
        out["ranks"] = ranks
    return out


def evaluate_offsets(
    score_fn: ScoreFn,
    ds: Dataset,
    cs: Cases,
    ks: list[int],
    chunk: int,
    offsets: torch.Tensor,
    device: str = "cpu",
    return_ranks: bool = False,
) -> list[dict]:
    """`evaluate`'s result once per row of `offsets` [n, n_items], each row added to every
    case's scores (`rank_cases_offsets`)."""
    in_catalogue = catalogue(ds, cs.period)
    ranks = rank_cases_offsets(score_fn, cs, in_catalogue, chunk, offsets, device)
    return [_evaluated(r, ds, cs, in_catalogue, ks, return_ranks) for r in ranks]


def unseen_in_history(ds: Dataset, cs: Cases) -> np.ndarray:
    """[n, cap] True where a history item (after the cut) has no training row."""
    present = np.arange(cs.history.shape[1])[None, :] < cs.hist_len[:, None]
    return present & ~ds.item_seen[np.where(present, cs.history, 0)]


def _labels(values: np.ndarray, bins: list[tuple[int, str]]) -> np.ndarray:
    """The label of the last bin whose lower end a value reaches."""
    out = np.full(len(values), bins[0][1], dtype=object)
    for low, label in bins:
        out[values >= low] = label
    return out


def error_slices(ranks: np.ndarray, ds: Dataset, cs: Cases, ks: list[int]) -> dict:
    """Metrics by slice of the cases, for the error analysis on validation (8.3-e): the
    target's training rows; the history's length (cases whose history the cap cut are "cut");
    and whether the cut history holds items without a training row (none, some, all)."""
    cap = cs.history.shape[1]
    length = _labels(cs.full_len, [(1, "1"), (2, "2-4"), (5, "5-9"), (10, f"10-{cap}")])
    length[cs.full_len > cap] = "cut"
    unseen = unseen_in_history(ds, cs).sum(1)
    slices = {
        "target_training_rows": (
            _labels(
                ds.item_train_rows[cs.target], [(0, "0"), (1, "1-4"), (5, "5-19"), (20, "20+")]
            ),
            ["0", "1-4", "5-19", "20+"],
        ),
        "history_length": (length, ["1", "2-4", "5-9", f"10-{cap}", "cut"]),
        "history_items_without_training_row": (
            np.where(unseen == cs.hist_len, "all", np.where(unseen > 0, "some", "none")),
            ["none", "some", "all"],
        ),
    }
    out: dict = {}
    for name, (labels, order) in slices.items():
        out[name] = {}
        for label in order:
            chosen = labels == label
            out[name][label] = {"share": float(chosen.mean()), **_block(ranks[chosen], ks)}
    return out


def case_counts(ds: Dataset, cap: int) -> dict:
    """Counts of 8.3-b and 8.3-g per period, without any prediction (8.3-i, step 1): rows,
    cases, rows dropped for an empty history, unseen targets, cases whose history the cap cuts,
    and cases whose history holds an item with the case's own timestamp. The test period is
    counted only in a Dataset loaded with allow_heldout=True."""
    out: dict = {"items": {}, "periods": {}}
    seen = ds.item_seen
    out["items"] = {
        "all": ds.n_items,
        "with_training_row": int(seen.sum()),
        "without_training_row": int((~seen).sum()),
        "valid_catalogue": int(catalogue(ds, "valid").sum()),
        "valid_catalogue_without_training_row": int((catalogue(ds, "valid") & ~seen).sum()),
    }
    for period in PERIODS if ds.heldout else PERIODS[:2]:
        cs = _build_cases(ds, period, cap)
        n_rows = int((ds.period == PERIOD_CODE[period]).sum())
        # The most recent history item is one row before the case; timestamps do not decrease
        # along a user's rows, so a history item with the case's timestamp is there if anywhere.
        same_ts = ds.ts[cs.row - 1] == cs.ts
        unseen_history = unseen_in_history(ds, cs).sum(1)
        block = {
            "rows": n_rows,
            "cases": len(cs),
            "dropped_empty_history": n_rows - len(cs),
            "cut_by_cap": int((cs.full_len > cap).sum()),
            "same_timestamp_in_history": int(same_ts.sum()),
            # after the cut; what an id-based rung has nothing for (8.4, 8.4-a)
            "history_some_items_without_training_row": int(
                ((unseen_history > 0) & (unseen_history < cs.hist_len)).sum()
            ),
            "history_only_items_without_training_row": int((unseen_history == cs.hist_len).sum()),
            "history_length_mean": float(cs.full_len.mean()),
            "history_length_median": float(np.median(cs.full_len)),
        }
        if period != "train":
            unseen = ~seen[cs.target]
            block["unseen_cases"] = int(unseen.sum())
            block["unseen_share"] = float(unseen.mean())
        out["periods"][period] = block
    return out
