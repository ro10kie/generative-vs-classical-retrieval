"""The timing campaign of checkpoint 4 (docs/design.md, 8.12): what decoding costs against the
content two-tower, on the same hardware, for the same validation cases.

What is timed. A request is a case's history (up to 20 item indices) in host memory; its answer
is the case's list of 50 item indices in host memory (8.12-c). Each path below turns a batch of
histories into a batch of such lists, and a row times that whole step, the copies to and from
the GPU included. The paths:

- `DecoderPath`: one of the three rungs of the beam search (8.12-e) at a beam width, and the
  reported list: with 200 beams the window's term at its weight is added to the listed items'
  scores and the first 50 kept (8.11-d, 8.11-j); with 50 beams the 50 beams are the list. With
  `half`, the model's layers run in bfloat16 (8.12-e, outside the claim of identical lists).
- `ExactPath`: the content two-tower on the GPU: the query, one product with the vectors of the
  catalogue's items, the prior, and the first 50 (8.12-d (a)).
- `CpuPath`: the same tower on the CPU, the query computed there, then its list by one of the
  ways of 8.12-d (decided 2026-12-09): an HNSW index over [item, prior] made of one length by
  one more coordinate, searched by Euclidean distance ("l2"); the items of the highest prior and
  a cosine index's first k' re-ranked exactly ("rerank"); the inner-product index over [item,
  prior] as first decided, given up ("ip", one row); and exact scoring with no index ("exact",
  a reference). Every CPU path returns its list ordered by the exact score.

How a row is timed (`time_row`). Three warm-up batches, then up to `max_batches` batches of the
sample, from its first case on, each timed with `time.perf_counter` and the device synchronised
before the start and before the stop. A row reports the median time of a batch, the 99th
percentile when it has at least 100 batches and otherwise its slowest batch, named as that, and
the cases a second over its batches. The campaign (`run_campaign`) times its grid three times, in
an order shuffled each time with a fixed seed, and reports each number as the median of the
three with their range. A batch that does not fit the GPU's memory is recorded as not fitting.

What is checked, on the first `check_cases` cases of the sample (8.12-d, 8.12-e): each rung's
search output against rung (1)'s, under TF32 and under float32 products; the half-precision
lists against rung (2)'s; each CPU configuration's lists against the exact lists; and Recall@50
and NDCG@10 of every list, read with the harness's rule for ties (8.3-f). After the grid, the
CPU configuration the cost comparison uses is chosen by the rule of 8.12-d (`choose_ann`). The
sample is of validation cases only: no row of the test period is read.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from gvcr.m2.beam import (
    GraphedSearch,
    Trie,
    beam_search,
    beam_search_checkpoint2,
    beam_search_no_cache,
)
from gvcr.m2.genret import SemanticDecoder
from gvcr.m2.harness import MISS, Dataset, cases, catalogue

LIST_SIZE = 50  # a request's answer: 50 item indices (8.12-c)
SEARCHES = {0: beam_search_no_cache, 1: beam_search_checkpoint2, 2: beam_search}  # 8.12-e
RUNG_NAMES = {0: "no cache", 1: "checkpoint 2", 2: "optimised"}


# --- The sample -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """Validation cases drawn without replacement, in the order drawn: the same for every row."""

    history: np.ndarray  # int32 [n, cap], -1 after the history
    hist_len: np.ndarray  # int32 [n]
    target: np.ndarray  # int32 [n], for the lists' metrics only; no timed path reads it
    seen: np.ndarray  # bool [n]: the target has a training row (8.3-e)
    case: np.ndarray  # int64 [n]: the case's index among the period's validation cases

    def __len__(self) -> int:
        return len(self.case)

    def part(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        return self.history[start:stop], self.hist_len[start:stop]


def sample_cases(ds: Dataset, cap: int, n: int, seed: int = 0) -> Sample:
    """`n` validation cases drawn with `seed`, kept in the order drawn, so that any first part of
    the sample is itself a random draw (8.12-c). Their histories are as the harness cuts them."""
    cs = cases(ds, "valid", cap)
    if n > len(cs):
        raise ValueError(f"a sample of {n} from {len(cs)} validation cases")
    pick = np.random.default_rng(seed).choice(len(cs), n, replace=False)
    return Sample(
        history=np.ascontiguousarray(cs.history[pick]),
        hist_len=np.ascontiguousarray(cs.hist_len[pick]),
        target=cs.target[pick],
        seen=ds.item_seen[cs.target[pick]],
        case=pick.astype(np.int64),
    )


# --- The paths ------------------------------------------------------------------------------


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


class DecoderPath:
    """A rung of the beam search and the list it reports (8.12-c): `beams` beams; with `term`
    [n_items] (the window's term times its weight, 8.11-j) added to the listed items' scores;
    then the first 50. `half`: the model's layers in bfloat16 (8.12-e). `graphed`: rung (2)
    replayed from a CUDA graph (gvcr.m2.beam.GraphedSearch, change 3) on a GPU; the same kernels,
    so the same lists as the search run directly."""

    def __init__(
        self,
        model: SemanticDecoder,
        codes: np.ndarray,
        catalogue_items: np.ndarray,
        rung: int,
        beams: int,
        term: np.ndarray | None,
        device: str,
        half: bool = False,
        trie: Trie | None = None,
        graphed: bool = False,
    ):
        self.model = copy.deepcopy(model).to(torch.bfloat16) if half else model
        self.model.eval()
        self.search, self.rung, self.beams, self.half = SEARCHES[rung], rung, beams, half
        self.device = device
        self.codes = torch.from_numpy(codes).to(device)
        self.trie = trie or Trie.build(codes, catalogue_items, model.s.sizes).to(device)
        self.term = None if term is None else torch.from_numpy(term.astype(np.float32)).to(device)
        self.width = min(beams, LIST_SIZE)  # a request's answer
        if graphed and rung != 2:
            raise ValueError("only rung (2) is replayed from a CUDA graph")
        self.graphed = (
            GraphedSearch(self.model, self.trie, beams) if graphed and device == "cuda" else None
        )

    @torch.no_grad()
    def search_output(self, history: np.ndarray, hist_len: np.ndarray):
        """The search's own output on the device: items [b, beams] (-1: none) and scores."""
        h = torch.from_numpy(np.where(history >= 0, history, 0)).to(self.device)
        n = torch.from_numpy(hist_len.astype(np.int64)).to(self.device)
        if self.graphed is not None:
            return self.graphed(self.codes[h], n)
        return self.search(self.model, self.codes[h], n, self.trie, self.beams)

    @torch.no_grad()
    def lists(self, history: np.ndarray, hist_len: np.ndarray) -> tuple[torch.Tensor, ...]:
        """The reported list on the device, before it is cut to 50: items and scores, best
        first; with the term, the listed items' scores with the term added."""
        items, scores = self.search_output(history, hist_len)
        scores = scores.float()
        if self.term is not None:
            scores = torch.where(items >= 0, scores + self.term[items.clamp_min(0)], -torch.inf)
            scores, order = scores.sort(dim=1, descending=True)
            items = items.gather(1, order)
        return items, scores

    def __call__(self, history: np.ndarray, hist_len: np.ndarray) -> np.ndarray:
        return self.lists(history, hist_len)[0][:, : self.width].cpu().numpy()  # best first


@dataclass
class TowerTable:
    """The content two-tower's item vectors of the catalogue, computed once, as an index holds
    them, with the prior's offset of each (8.12-d), and the map from an item index to its row."""

    vectors: np.ndarray  # float32 [catalogue, dim]
    offset: np.ndarray  # float32 [catalogue]: what the prior adds to the cosine
    items: np.ndarray  # int64 [catalogue]: the item index of each row
    row_of_item: np.ndarray  # int64 [n_items]: the row of an item, -1 outside the catalogue


def tower_table(tower, text: np.ndarray, offset: np.ndarray, in_catalogue: np.ndarray,
                device: str, chunk: int = 65536) -> TowerTable:  # fmt: skip
    """The tower's vectors of the catalogue's items; `offset` [n_items] is the prior's term."""
    items = np.flatnonzero(in_catalogue)
    out = []
    with torch.no_grad():
        for s in range(0, len(items), chunk):
            t = torch.from_numpy(text[items[s : s + chunk]].astype(np.float32)).to(device)
            out.append(tower.item_vectors(t).float().cpu().numpy())
    row = np.full(len(in_catalogue), -1, dtype=np.int64)
    row[items] = np.arange(len(items))
    return TowerTable(np.concatenate(out), offset[items].astype(np.float32), items, row)


def _rows(table: TowerTable, history: np.ndarray) -> np.ndarray:
    rows = table.row_of_item[np.where(history >= 0, history, 0)]
    if (rows[history >= 0] < 0).any():
        raise ValueError("a history item lies outside the catalogue")
    return np.where(history >= 0, rows, 0)


class ExactPath:
    """The content two-tower's exact scoring on the GPU (8.12-d (a)): the query, one product
    with every catalogue item's vector, the prior's offset, the first 50."""

    def __init__(self, tower, table: TowerTable, device: str):
        self.tower, self.table, self.device = tower.eval(), table, device
        self.vectors = torch.from_numpy(table.vectors).to(device)
        self.offset = torch.from_numpy(table.offset).to(device)
        self.items = torch.from_numpy(table.items).to(device)
        self.width = min(LIST_SIZE, len(table.items))

    @torch.no_grad()
    def scores(self, history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        """[b, catalogue]: cosine plus the prior's offset."""
        rows = torch.from_numpy(_rows(self.table, history)).to(self.device)
        n = torch.from_numpy(hist_len.astype(np.int64)).to(self.device)
        q = self.tower.queries(self.vectors[rows], n)
        return q @ self.vectors.T + self.offset[None, :]

    @torch.no_grad()
    def __call__(self, history: np.ndarray, hist_len: np.ndarray) -> np.ndarray:
        top = self.scores(history, hist_len).topk(self.width, dim=1).indices
        return self.items[top].cpu().numpy()


# The CPU paths of 8.12-d as decided on 2026-12-09: "l2", the vectors [item, prior] made of one
# length by one more coordinate (Bachrach et al. 2014, Theorem 1) in an L2 index; "rerank", the
# A items of the highest prior and a cosine index's first k' re-ranked exactly; "ip", the inner-
# product index over [item, prior] as first decided, given up (one row); "exact", exact scoring
# on the CPU with no index (a reference).


def index_vectors(table: TowerTable, kind: str) -> np.ndarray:
    """An index's vectors, row by row of the table. "ip": [v, o], so that <[q, 1], [v, o]> is
    the score q.v + o. "l2": [v, o, sqrt(phi^2 - |[v, o]|^2)], phi the largest |[v, o]|, all of
    length phi; for the query [q, 1, 0], |query - x|^2 = |q|^2 + 1 + phi^2 - 2 (q.v + o), so the
    nearest item has the highest score. "cos": the item vectors alone (unit length)."""
    if kind == "cos":
        return np.ascontiguousarray(table.vectors, dtype=np.float32)
    x = np.concatenate([table.vectors, table.offset[:, None]], 1).astype(np.float64)
    if kind == "ip":
        return np.ascontiguousarray(x, dtype=np.float32)
    if kind == "l2":
        norms2 = (x * x).sum(1)
        extra = np.sqrt(np.maximum(norms2.max() - norms2, 0.0))
        return np.ascontiguousarray(np.concatenate([x, extra[:, None]], 1), dtype=np.float32)
    raise ValueError(f"unknown index {kind!r}")


def build_index(table: TowerTable, kind: str, m: int, ef_construction: int, seed: int,
                threads: int):  # fmt: skip
    """An HNSW index (hnswlib) over `index_vectors(table, kind)`, labelled by the table's row:
    inner product for "ip" and "cos", squared Euclidean distance for "l2". Returns the index
    and its build time in seconds."""
    import hnswlib

    x = index_vectors(table, kind)
    index = hnswlib.Index(space="l2" if kind == "l2" else "ip", dim=x.shape[1])
    index.init_index(max_elements=len(x), ef_construction=ef_construction, M=m,
                     random_seed=seed)  # fmt: skip
    t = time.perf_counter()
    index.add_items(x, np.arange(len(x)), num_threads=threads)
    return index, time.perf_counter() - t


def ann_key(row: dict) -> str:
    """A CPU configuration's name: "ip ef2048", "l2 ef512", "rerank A5000 k100", "exact"."""
    if row["method"] in ("ip", "l2"):
        return f"{row['method']} ef{row['ef']}"
    if row["method"] == "rerank":
        return f"rerank A{row['static']} k{row['kprime']}"
    return "exact"


class CpuPath:
    """The content two-tower on the CPU (8.12-d): the query computed with `threads` threads,
    then one of the four ways to its list, searched with as many. `config` is a grid row's
    method and settings (`ann_key`); `indexes` the built indexes by kind."""

    def __init__(self, tower_cpu, table: TowerTable, config: dict, indexes: dict, threads: int):
        self.tower, self.table, self.threads = tower_cpu.eval(), table, threads
        self.method = config["method"]
        self.config = {k: config[k] for k in ("method", "ef", "static", "kprime") if k in config}
        self.vectors = torch.from_numpy(table.vectors)
        self.offset = torch.from_numpy(table.offset)
        self.width = min(LIST_SIZE, len(table.items))
        if self.method in ("ip", "l2"):
            self.index, self.ef = indexes[self.method], int(config["ef"])
        elif self.method == "rerank":
            self.index, self.kprime = indexes["cos"], int(config["kprime"])
            static = np.argsort(-table.offset, kind="stable")[: int(config["static"])]
            self.static = torch.from_numpy(static)
            self.in_static = torch.zeros(len(table.items), dtype=torch.bool)
            self.in_static[self.static] = True
            self.static_vectors = self.vectors[self.static].contiguous()
            self.static_offset = self.offset[self.static]
        elif self.method != "exact":
            raise ValueError(f"unknown method {self.method!r}")

    @torch.no_grad()
    def queries(self, history: np.ndarray, hist_len: np.ndarray) -> torch.Tensor:
        if torch.get_num_threads() != self.threads:  # a row's warm-up batch sets it, once
            torch.set_num_threads(self.threads)
        rows = torch.from_numpy(_rows(self.table, history))
        return self.tower.queries(self.vectors[rows], torch.from_numpy(hist_len.astype(np.int64)))

    def _search(self, query: np.ndarray, k: int, ef: int) -> torch.Tensor:
        self.index.set_ef(ef)  # hnswlib searches with max(ef, k)
        rows, _ = self.index.knn_query(query, k=k, num_threads=self.threads)
        return torch.from_numpy(rows.astype(np.int64))

    @torch.no_grad()
    def labelled(self, history: np.ndarray, hist_len: np.ndarray) -> tuple[np.ndarray, ...]:
        """The table rows of the list, best first, and their scores (cosine plus the prior)."""
        q = self.queries(history, hist_len)
        ones = torch.ones((len(q), 1))
        if self.method == "exact":
            scores, rows = (q @ self.vectors.T + self.offset[None]).topk(self.width, dim=1)
            return rows.numpy(), scores.numpy()
        if self.method in ("ip", "l2"):
            query = torch.cat(
                [q, ones] + ([torch.zeros_like(ones)] if self.method == "l2" else []), 1
            )
            rows = self._search(query.numpy(), self.width, self.ef)
        else:  # rerank: the static list and the cosine index's first k', scored exactly
            found = self._search(q.numpy(), self.kprime, self.kprime)
            static = q @ self.static_vectors.T + self.static_offset[None]
            listed = torch.einsum("nd,nkd->nk", q, self.vectors[found]) + self.offset[found]
            listed = listed.masked_fill(self.in_static[found], -torch.inf)  # kept once
            scores = torch.cat([static, listed], 1)
            at = scores.topk(self.width, dim=1).indices
            rows = torch.cat([self.static.expand(len(q), -1), found], 1).gather(1, at)
        scores = torch.einsum("nd,nkd->nk", q, self.vectors[rows]) + self.offset[rows]
        order = scores.argsort(dim=1, descending=True, stable=True)
        return rows.gather(1, order).numpy(), scores.gather(1, order).numpy()

    def __call__(self, history: np.ndarray, hist_len: np.ndarray) -> np.ndarray:
        return self.table.items[self.labelled(history, hist_len)[0]]


# --- A row's timing -------------------------------------------------------------------------


def time_row(
    run: Callable[[np.ndarray, np.ndarray], np.ndarray],
    sample: Sample,
    batch: int,
    device: str,
    max_batches: int = 256,
    warmup: int = 3,
) -> dict:
    """Time `run` on up to `max_batches` batches of `batch` cases of the sample, from its first
    case on, after `warmup` batches (8.12-c). Each batch must answer `run.width` items a case
    (50, or the whole catalogue if it is smaller). Raises torch.OutOfMemoryError when it does
    not fit."""
    batches = min(max_batches, len(sample) // batch)
    if batches < 1:
        raise ValueError(f"a sample of {len(sample)} has no batch of {batch}")
    for i in range(warmup):
        j = i % batches
        run(*sample.part(j * batch, (j + 1) * batch))
    times = np.empty(batches)
    for i in range(batches):
        h, n = sample.part(i * batch, (i + 1) * batch)
        _sync(device)
        t = time.perf_counter()
        out = run(h, n)
        _sync(device)
        times[i] = time.perf_counter() - t
        width = getattr(run, "width", LIST_SIZE)
        if not isinstance(out, np.ndarray) or out.shape != (batch, width):
            raise RuntimeError(f"a path answered {getattr(out, 'shape', type(out))}")
    tail = (
        {"p99_ms": float(np.percentile(times, 99) * 1e3)}
        if batches >= 100
        else {"slowest_ms": float(times.max() * 1e3)}
    )
    return {"batch": batch, "batches": batches, "median_ms": float(np.median(times) * 1e3),
            **tail, "cases_per_s": float(batch * batches / times.sum())}  # fmt: skip


def median_of_repeats(repeats: list[dict]) -> dict:
    """A row's numbers as the median of its repeats, each with its range (8.12-c)."""
    out = {k: repeats[0][k] for k in ("batch", "batches")}
    for key in ("median_ms", "p99_ms", "slowest_ms", "cases_per_s"):
        values = [r[key] for r in repeats if key in r]
        if values:
            out[key] = float(statistics.median(values))
            out[f"{key}_range"] = [float(min(values)), float(max(values))]
    peaks = [r["peak_memory_gb"] for r in repeats if "peak_memory_gb" in r]
    if peaks:  # the most a repeat held
        out["peak_memory_gb"] = float(max(peaks))
    out["repeats"] = len(repeats)
    return out


# --- What the lists are worth, and whether two agree ----------------------------------------


def list_ranks(items: np.ndarray, scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The target's 1-based rank in each case's list by the harness's rule (8.3-f): 1 + the
    listed items scored higher + those scored equal with a smaller index; MISS when the target is
    not listed. Places holding no item (-1, or a score of -inf) do not count."""
    listed = (items >= 0) & np.isfinite(scores)
    at = listed & (items == target[:, None])
    found = at.any(1)
    t = np.where(found, np.where(at, scores, -np.inf).max(1), -np.inf)
    higher = (listed & (scores > t[:, None])).sum(1)
    tied = (listed & (scores == t[:, None]) & (items < target[:, None])).sum(1)
    return np.where(found, 1 + higher + tied, MISS)


def list_metrics(ranks: np.ndarray, seen: np.ndarray) -> dict:
    """Recall@50 and NDCG@10 over all, seen and unseen cases (8.12-d, 8.12-e)."""

    def block(r: np.ndarray) -> dict:
        return {"cases": int(r.size), "recall@50": float((r <= 50).mean()),
                "ndcg@10": float(np.where(r <= 10, 1.0 / np.log2(1.0 + r), 0.0).mean())}  # fmt: skip

    return {"all": block(ranks), "seen": block(ranks[seen]), "unseen": block(ranks[~seen])}


def compare_searches(
    items: np.ndarray,
    scores: np.ndarray,
    ref_items: np.ndarray,
    ref_scores: np.ndarray,
    shown: int = 5,
) -> dict:
    """A rung's search output against rung (1)'s (8.12-e): the cases compared and those whose
    items differ in any place; the largest difference between two scores at the same place over
    the cases whose items agree (rounding); for the cases that differ, the largest gap at the
    first place that differs between the score of the item there and the reference's score of
    the item it replaced (small when a near-tie flipped; the places after it can then hold other
    items for a real reason, so they are not compared by score); and up to `shown` differing
    cases with the places that changed."""
    differ = (items != ref_items).any(1)
    both = (items >= 0) & (ref_items >= 0) & ~differ[:, None]
    gap = np.abs(np.where(both, scores, 0.0) - np.where(both, ref_scores, 0.0))
    first = np.argmax(items != ref_items, axis=1)
    rows = np.flatnonzero(differ)
    at_first = np.abs(scores[rows, first[rows]] - ref_scores[rows, first[rows]])
    at_first = at_first[np.isfinite(at_first)]
    out = {
        "cases": len(items),
        "cases_differing": int(differ.sum()),
        "largest_score_difference": float(gap.max()) if gap.size else 0.0,
        "largest_gap_at_first_difference": float(at_first.max()) if at_first.size else 0.0,
        "shown": [],
    }
    for case in rows[:shown]:
        places = np.flatnonzero(items[case] != ref_items[case])
        out["shown"].append({
            "case": int(case),
            "places": places.tolist(),
            "items": items[case, places].tolist(),
            "scores": scores[case, places].tolist(),
            "reference_items": ref_items[case, places].tolist(),
            "reference_scores": ref_scores[case, places].tolist(),
        })  # fmt: skip
    return out


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per case, the share of b's listed items that a also lists."""
    listed = b >= 0
    hit = ((a[:, :, None] == b[:, None, :]) & listed[:, None, :]).any(1).sum(1)
    return hit / np.maximum(listed.sum(1), 1)


# --- The hardware a record names ------------------------------------------------------------


# The CPU's instruction sets a record names: enough to tell its generation apart (AVX-512 and
# its VNNI and bfloat16 extensions came with later Xeons; AMX tiles with Sapphire Rapids).
CPU_FLAGS = ("avx2", "fma", "avx512f", "avx512_vnni", "avx512_bf16", "avx512_fp16", "amx_tile")


def cpu_identity(text: str) -> dict:
    """What /proc/cpuinfo says of the first CPU: its vendor, family, model number, stepping and
    clock, its model name, and which of `CPU_FLAGS` it has. A Modal container runs in gVisor,
    whose /proc/cpuinfo gives "unknown" as the model name and stepping; a field that is
    "unknown" is left out rather than recorded as a value. The model number with the family
    names the generation (docs/design.md, 8.12-b)."""
    fields: dict = {}
    for line in text.splitlines():
        if not line.strip():
            break  # the first CPU's block only
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    out: dict = {}
    for key, name, kind in (("vendor_id", "vendor", str), ("cpu family", "family", int),
                            ("model", "model_number", int), ("stepping", "stepping", int),
                            ("cpu MHz", "mhz", float), ("model name", "model_name", str)):  # fmt: skip
        value = fields.get(key)
        if value in (None, "", "unknown"):
            continue
        try:
            out[name] = kind(value)
        except ValueError:
            continue
    have = set(fields.get("flags", "").split())
    out["flags"] = [f for f in CPU_FLAGS if f in have]
    return out


def machine(device: str) -> dict:
    """The GPU, the CPU (`cpu_identity`) and the cores this process may use, and the library
    versions."""
    try:
        cpu = cpu_identity(Path("/proc/cpuinfo").read_text())
    except OSError:
        cpu = {"model_name": platform.processor() or platform.machine(), "flags": []}
    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError:
        cpu_max = None
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    out = {"device": device, "cpu": cpu, "os_cpu_count": os.cpu_count(),
           "cpus_in_affinity": affinity, "cgroup_cpu_max": cpu_max,
           "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "torch": torch.__version__}  # fmt: skip
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        out |= {"gpu": p.name, "gpu_memory_gb": round(p.total_memory / 1e9, 1),
                "cuda": torch.version.cuda}  # fmt: skip
    return out


def to_json(record: dict) -> str:
    return json.dumps(record, indent=1, default=float)


# --- The campaign -----------------------------------------------------------------------------


def threads_available(fallback: int) -> tuple[int, str]:
    """How many threads "all of the container's cores" is (8.12-d): the CPU time the cgroup
    allows (cpu.max), else the CPUs this process may run on (a Modal container with 8 cores
    requested and capped shows 8, and no cgroup limit), else `fallback`. Returns it and where it
    came from."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, round(int(quota) / int(period))), "cgroup cpu.max"
    except (OSError, ValueError):
        pass
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)), "cpu affinity"
    return fallback, "configuration"


def ann_configs(lat: dict) -> list[dict]:
    """The CPU configurations of the full grid (8.12-d, decided 2026-12-09): the given-up
    inner-product index at one ef, the index made of one length at each ef, the two lists
    re-ranked exactly at each A and k', and exact scoring."""
    out = [{"method": "ip", "ef": int(lat["ann_failed_ef"])}]
    out += [{"method": "l2", "ef": int(e)} for e in lat["ann_efs"]]
    out += [{"method": "rerank", "static": int(a), "kprime": int(k)}
            for a in lat["ann_static"] for k in lat["ann_kprime"]]  # fmt: skip
    return out + [{"method": "exact"}]


def grid(lat: dict, reported_beams: int, headline: bool, ann: dict | None = None) -> list[dict]:
    """The rows of a campaign (8.12-b, 8.12-c, 8.12-d). A decoder row is a rung (0, 1, 2 run
    directly, "graph": rung 2 replayed from a CUDA graph, or "half": that graph in bfloat16) and a
    list: "reported" (`reported_beams` beams, as the validation
    records chose them, with the window's term), "own" (`[latency] own_beams` beams, no term) or
    "published" (a published setting, no term).
    `headline`: the rows of the second GPU, at batches of 1 and 32 and at the largest size of
    the grid that fits ("largest"), and on the CPU the configuration `ann` the full grid chose
    only. A CPU row is a configuration of `ann_configs` on all threads at each size of
    `tower_batches` and on one thread at batches of 1; exact scoring on the CPU at the sizes of
    `cpu_exact_batches`."""
    rungs = [0, 1, 2, "graph", "half"]
    lists = {"own": int(lat["own_beams"]), "reported": int(reported_beams)}
    if headline:
        if ann is None:
            raise ValueError("the headline rows take the configuration chosen on the first GPU")
        dec_batches, tower_batches = [1, 32, "largest"], [1, 32, "largest"]
        configs = [ann]
    else:
        dec_batches = [int(b) for b in lat["batches"]]
        tower_batches = [int(b) for b in lat["tower_batches"]]
        configs = ann_configs(lat)
    rows = [{"path": "decoder", "rung": r, "list": name, "beams": beams, "batch": b}
            for r in rungs for name, beams in lists.items() for b in dec_batches]  # fmt: skip
    if not headline:  # a published setting the grid does not hold already, for context
        extra = [(int(beams), int(b)) for beams, b in lat["published"]
                 if not (int(beams) == lists["own"] and int(b) in dec_batches)]  # fmt: skip
        rows += [{"path": "decoder", "rung": r, "list": "published", "beams": beams, "batch": b}
                 for beams, b in extra for r in (0, 1, 2, "graph")]  # fmt: skip
    rows += [{"path": "exact", "batch": b} for b in tower_batches]
    ann_batches = [int(b) for b in lat["tower_batches"]]  # the CPU has no memory limit to find
    for config in configs:
        if config["method"] == "exact":
            rows += [{"path": "ann", **config, "threads": "all", "batch": int(b)}
                     for b in lat["cpu_exact_batches"]]  # fmt: skip
            continue
        rows += [{"path": "ann", **config, "threads": "all", "batch": b} for b in ann_batches]
        rows.append({"path": "ann", **config, "threads": 1, "batch": 1})
    return rows


def row_key(row: dict) -> str:
    return json.dumps({k: v for k, v in row.items() if k != "batch"}, sort_keys=True)


def largest_candidates(row: dict, lat: dict) -> list[int]:
    """The sizes a "largest" row tries, largest first: the grid's sizes from 32 up (8.12-b). If
    only 32 fits, the row repeats the row of 32."""
    sizes = lat["tower_batches"] if row["path"] == "exact" else lat["batches"]
    out = sorted((int(b) for b in sizes if int(b) >= 32), reverse=True)
    if not out:
        raise ValueError(f"no size of 32 or more in the grid for {row_key(row)}")
    return out


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def run_grid(rows: list[dict], make_path: Callable[[dict], Callable], sample: Sample,
             lat: dict, device: str, log: Callable[[str], None] = print,
             before_row: Callable[[Callable], None] | None = None) -> list[dict]:  # fmt: skip
    """Time every row `repeats` times, each time in an order shuffled with `order_seed` plus the
    repeat; a row's numbers are the median of its repeats with their range (8.12-c). A row that
    does not fit the GPU's memory in its first repeat is recorded as not fitting and not tried
    again; a "largest" row takes, in its first repeat, the largest size that fits.
    `before_row(path)` runs before each timing (the campaign frees there what other rows hold
    on the GPU, so that whether a row fits is the row's own matter). On a GPU each timing also
    records its peak of allocated memory, counted from before its warm-up."""
    repeats, seed = int(lat["repeats"]), int(lat["order_seed"])
    timed: dict[int, list[dict]] = {i: [] for i in range(len(rows))}
    resolved: dict[int, int] = {}
    not_fitting: dict[int, list[int]] = {i: [] for i in range(len(rows))}
    for rep in range(repeats):
        order = np.random.default_rng(seed + rep).permutation(len(rows))
        for i in order:
            row = rows[i]
            if rep > 0 and i not in resolved:
                continue  # it did not fit in the first repeat
            sizes = (
                [resolved[i]]
                if i in resolved
                else (largest_candidates(row, lat) if row["batch"] == "largest" else [row["batch"]])
            )
            for b in sizes:
                try:
                    path = make_path(row)
                    if before_row is not None:
                        before_row(path)
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    r = time_row(path, sample, b, device, int(lat["max_batches"]),
                                 int(lat["warmup"]))  # fmt: skip
                    if device == "cuda":
                        r["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
                except Exception as e:
                    if not _is_oom(e):
                        raise
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    not_fitting[i].append(b)
                    log(f"repeat {rep}: {row_key(row)} batch {b}: does not fit")
                    continue
                resolved[i] = b
                timed[i].append(r)
                log(f"repeat {rep}: {row_key(row)} batch {b}: {r['median_ms']:.2f} ms, "
                    f"{r['cases_per_s']:.0f} cases/s")  # fmt: skip
                break
    out = []
    for i, row in enumerate(rows):
        entry = {**row, "batch_asked": row["batch"]}
        entry.pop("batch")
        if timed[i]:
            entry |= median_of_repeats(timed[i]) | {"fits": True}
        else:
            entry |= {"fits": False}
        if not_fitting[i]:
            entry["batches_not_fitting"] = sorted(set(not_fitting[i]))
        out.append(entry)
    return out


def _search_outputs(path: DecoderPath, sample: Sample, n: int, chunk: int):
    items, scores = [], []
    for s in range(0, n, chunk):
        i, sc = path.search_output(*sample.part(s, min(s + chunk, n)))
        items.append(i.cpu().numpy())
        scores.append(sc.float().cpu().numpy())
    return np.concatenate(items), np.concatenate(scores)


def _reported(path: DecoderPath, sample: Sample, n: int, chunk: int):
    """The lists a path reports, before the cut to 50: what the metrics read (8.11-d)."""
    items, scores = [], []
    for s in range(0, n, chunk):
        i, sc = path.lists(*sample.part(s, min(s + chunk, n)))
        items.append(i.cpu().numpy())
        scores.append(sc.cpu().numpy())
    return np.concatenate(items), np.concatenate(scores)


def check_identity(paths: dict, sample: Sample, lat: dict) -> dict:
    """On the first `check_cases` cases (8.12-e): rungs (0) and (2)'s search outputs, rung (2)
    run directly and from its CUDA graph, against rung (1)'s, at both beam widths.
    `paths[(rung, list)]` is a DecoderPath."""
    n = min(int(lat["check_cases"]), len(sample))
    chunk = int(lat["check_chunk"])
    out = {}
    for name in ("own", "reported"):
        ref = _search_outputs(paths[(1, name)], sample, n, chunk)
        for rung in (0, 2, "graph"):
            got = _search_outputs(paths[(rung, name)], sample, n, chunk)
            out[f"rung{rung}_{name}"] = compare_searches(*got, *ref)
    return out


def check_reported(paths: dict, sample: Sample, lat: dict) -> dict:
    """On the first `check_cases` cases (8.12-e, as reworded on 2026-12-09): each rung's reported
    50 items (after the window's term, where the list has it) against rung (1)'s: on how many
    cases they differ in order and on how many as a set; and rung (2) replayed from its CUDA
    graph against rung (2) run directly, search output against search output."""
    n = min(int(lat["check_cases"]), len(sample))
    chunk = int(lat["check_chunk"])
    out: dict = {}
    for name in ("own", "reported"):
        lists = {r: _reported(paths[(r, name)], sample, n, chunk)[0][:, :LIST_SIZE]
                 for r in (0, 1, 2, "graph", "half")}  # fmt: skip
        for rung in (0, 2, "graph", "half"):
            a, b = lists[rung], lists[1]
            out[f"rung{rung}_{name}"] = {
                "cases": n,
                "differ_in_order": int((a != b).any(1).sum()),
                "differ_as_sets": int(sum(set(x) != set(y) for x, y in zip(a, b, strict=True))),
            }
        if paths[("graph", name)].graphed is not None:
            graph = _search_outputs(paths[("graph", name)], sample, n, chunk)
            eager = _search_outputs(paths[(2, name)], sample, n, chunk)
            out[f"graph_against_direct_{name}"] = compare_searches(*graph, *eager)
    return out


def check_identity_float32(paths: dict, sample: Sample, lat: dict, precision: str) -> dict:
    """`check_identity` and `check_reported` once more with float32 matrix products (precision
    "highest") instead of the campaign's (TF32): a list that differs under TF32 and not here
    differs by the rounding of TF32 (decided 2026-12-09, 8.12-e). The campaign's precision is
    restored afterwards."""
    torch.set_float32_matmul_precision("highest")
    try:
        return {"matmul_precision": "highest", "identity": check_identity(paths, sample, lat),
                "reported": check_reported(paths, sample, lat)}  # fmt: skip
    finally:
        torch.set_float32_matmul_precision(precision)


def check_decoder(paths: dict, sample: Sample, lat: dict) -> dict:
    """On the first `check_cases` cases (8.12-e): each rung's search output against rung (1)'s
    at both beam widths; the lists' Recall@50 and NDCG@10; and the half-precision lists against
    rung (2)'s: the share identical, the mean share of items in common, and both lists' metrics.
    `paths[(rung, list)]` is a DecoderPath."""
    n = min(int(lat["check_cases"]), len(sample))
    chunk = int(lat["check_chunk"])
    target, seen = sample.target[:n], sample.seen[:n]
    out: dict = {"cases": n, "identity": check_identity(paths, sample, lat),
                 "reported": check_reported(paths, sample, lat), "metrics": {}, "half": {}}  # fmt: skip
    for name in ("own", "reported"):
        for rung in (0, 1, 2, "graph", "half"):
            items, scores = _reported(paths[(rung, name)], sample, n, chunk)
            out["metrics"][f"rung{rung}_{name}"] = list_metrics(
                list_ranks(items, scores, target), seen
            )
            if rung == 2:
                full = items[:, :LIST_SIZE]
            if rung == "half":
                half = items[:, :LIST_SIZE]
                out["half"][name] = {
                    "share_identical": float((half == full).all(1).mean()),
                    "mean_share_in_common": float(overlap(half, full).mean()),
                }
    return out


def check_ann(exact: ExactPath, cpu_paths: dict, sample: Sample, lat: dict) -> dict:
    """On the first `check_cases` cases (8.12-d): the exact lists' metrics (the target's rank
    over the whole catalogue), and for each CPU configuration (`cpu_paths`, by `ann_key`) the
    mean share of the exact list's 50 items its list holds and its lists' metrics."""
    n = min(int(lat["check_cases"]), len(sample))
    chunk = int(lat["check_chunk"])
    target, seen = sample.target[:n], sample.seen[:n]
    rows_t = exact.table.row_of_item[target]
    exact_rows, exact_ranks = [], []
    with torch.no_grad():
        for s in range(0, n, chunk):
            sc = exact.scores(*sample.part(s, min(s + chunk, n)))
            exact_rows.append(sc.topk(exact.width, dim=1).indices.cpu().numpy())
            t = torch.from_numpy(rows_t[s : s + chunk]).to(sc.device)
            ts = sc.gather(1, t[:, None])
            index = torch.arange(sc.shape[1], device=sc.device)[None, :]
            rank = 1 + (sc > ts).sum(1) + ((sc == ts) & (index < t[:, None])).sum(1)
            exact_ranks.append(rank.cpu().numpy())
    exact_rows = np.concatenate(exact_rows)
    out = {"cases": n, "exact": list_metrics(np.concatenate(exact_ranks), seen), "configs": {}}
    for key, path in cpu_paths.items():
        rows, scores = [], []
        for s in range(0, n, chunk):
            r, sc = path.labelled(*sample.part(s, min(s + chunk, n)))
            rows.append(r)
            scores.append(sc)
        rows, scores = np.concatenate(rows), np.concatenate(scores)
        ranks = list_ranks(rows, scores, rows_t)  # rows are in item-index order: the same ties
        out["configs"][key] = {**path.config,
                               "share_of_exact": float(overlap(rows, exact_rows).mean()),
                               **list_metrics(ranks, seen)}  # fmt: skip
        if path.method in ("ip", "l2"):
            out["configs"][key]["ef_effective"] = max(path.ef, path.width)
    return out


def choose_ann(checks: dict, rows: list[dict], share: float) -> dict:
    """The CPU configuration the cost comparison uses (8.12-d, decided 2026-12-09): of the
    indexed configurations ("l2" and "rerank") whose lists hold on average at least `share` of
    the exact lists' items, the one with the most cases a second on all threads; if none does,
    the one with the highest share. Returns its key and why."""
    candidates = {k: v for k, v in checks["configs"].items() if v["method"] in ("l2", "rerank")}

    def best_rate(key: str) -> float:
        rates = [r["cases_per_s"] for r in rows if r["path"] == "ann" and r["fits"]
                 and r["threads"] != 1 and ann_key(r) == key]  # fmt: skip
        return max(rates, default=0.0)

    reaching = [k for k, v in candidates.items() if v["share_of_exact"] >= share]
    if reaching:
        key = max(reaching, key=best_rate)
        why = f"the most cases a second on all threads among those with a share of at least {share}"
    else:
        key = max(candidates, key=lambda k: candidates[k]["share_of_exact"])
        why = f"none reaches a share of {share}: the highest share"
    return {"key": key, "config": {k: v for k, v in candidates[key].items()
                                   if k in ("method", "ef", "static", "kprime")},
            "cases_per_s": best_rate(key), "chosen_by": why}  # fmt: skip


def run_campaign(
    cfg: dict,
    checkpoint_dir: Path,
    device: str,
    scoring: dict,
    digests: dict,
    headline: bool = False,
    ann: dict | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """One container's campaign (8.12): the sample, the decoder's seed `[latency] seed` with the
    three rungs and half precision, the content two-tower's same seed on the GPU and on the CPU
    (8.12-d), the checks, then the grid; then the CPU configuration the cost comparison uses.
    `ann`: for the headline rows, the configuration the full grid chose. `scoring`: what each reported list adds,
    as the caller read it from the validation records (gvcr.m2.runs.reported_scoring of
    "genret" and "content"); `digests`: the checkpoints' digests in those records, which the
    files timed must have. Returns the record; the caller adds its commit and writes it."""
    from gvcr.m2 import content as content_mod
    from gvcr.m2 import genret_train, runs
    from gvcr.m2.harness import load_dataset, training
    from gvcr.m2.text import load_embeddings
    from gvcr.provenance import file_digest

    t0 = time.perf_counter()
    torch_threads = torch.get_num_threads()  # before any CPU path sets its own
    lat, ev = cfg["latency"], cfg["eval"]
    cap, seed = int(ev["history_cap"]), int(lat["seed"])
    precision = str(lat["matmul_precision"])
    torch.set_float32_matmul_precision(precision)
    window, prior = scoring["genret"]["window"], scoring["content"]["prior"]
    ds = load_dataset(cfg)  # without the test period's rows
    catalogue_mask = catalogue(ds, "valid")
    in_cat = np.flatnonzero(catalogue_mask)
    sample = sample_cases(ds, cap, int(lat["sample"]), int(lat["sample_seed"]))
    tr = training(ds, cap)
    log(f"{len(sample)} validation cases; catalogue of {len(in_cat)} items")

    names = {s: runs.checkpoint_name(cfg, s, seed) for s in ("genret", "content")}
    for name in names.values():
        if file_digest(checkpoint_dir / name) != digests[name]:
            raise RuntimeError(f"{name} is not the checkpoint its validation record describes")

    model, codes = genret_train.load_best(checkpoint_dir / names["genret"], device)
    trie = Trie.build(codes, in_cat, model.s.sizes).to(device)
    days, start = int(window["days"]), int(cfg["split"]["valid_start_ms"])
    term = float(window["beta"]) * runs.window_term(tr, days, start)
    beams = {"own": int(lat["own_beams"]), "reported": int(window["beams"])}
    widths = [*beams.values(), *(int(b) for b, _ in lat["published"])]
    if min(widths) < min(LIST_SIZE, len(in_cat)):
        raise ValueError(f"beam widths {widths}: a request's answer is {LIST_SIZE} items")

    c = cfg["content"]
    vectors = load_embeddings(cfg)
    offset = float(prior["beta"]) * float(c["temperature"]) * runs.content_prior(cfg, "content", tr)
    tower = content_mod.load_best(c, checkpoint_dir / names["content"], device, vectors,
                                  beta=float(prior["beta"]))  # fmt: skip
    tower_cpu = content_mod.load_best(c, checkpoint_dir / names["content"], "cpu", vectors,
                                      beta=float(prior["beta"]))  # fmt: skip
    table = tower_table(tower, vectors, offset.astype(np.float32), catalogue_mask, device)
    del vectors
    threads, threads_from = threads_available(int(lat["fallback_threads"]))
    configs = [ann] if headline else ann_configs(lat)
    kinds = sorted({{"rerank": "cos"}.get(c["method"], c["method"]) for c in configs} - {"exact"})
    indexes, built = {}, {}
    for kind in kinds:
        indexes[kind], seconds = build_index(table, kind, int(lat["ann_m"]),
                                             int(lat["ann_ef_construction"]),
                                             int(lat["ann_seed"]), threads)  # fmt: skip
        built[kind] = {"build_seconds": seconds, "bytes": int(indexes[kind].index_file_size()),
                       "vectors": int(indexes[kind].get_current_count()),
                       "dim": int(indexes[kind].dim)}  # fmt: skip
        log(f"{kind} index built in {seconds:.0f} s on {threads} threads")

    cache: dict = {}

    def decoder(rung, b: int, with_term: bool) -> DecoderPath:
        key = ("decoder", rung, b, with_term)
        if key not in cache:
            cache[key] = DecoderPath(model, codes, in_cat, rung if isinstance(rung, int) else 2, b,
                                     term if with_term else None, device, half=rung == "half",
                                     graphed=rung in ("graph", "half"),
                                     trie=trie)  # fmt: skip
        return cache[key]

    def make_path(row: dict):
        if row["path"] == "decoder":
            return decoder(row["rung"], int(row["beams"]), row["list"] == "reported")
        if row["path"] == "exact":
            return cache.setdefault("exact", ExactPath(tower, table, device))
        n = threads if row["threads"] == "all" else int(row["threads"])
        key = ("cpu", ann_key(row), n)
        if key not in cache:
            cache[key] = CpuPath(tower_cpu, table, row, indexes, n)
        return cache[key]

    decoders = {(r, name): decoder(r, beams[name], name == "reported")
                for r in (0, 1, 2, "graph", "half") for name in beams}  # fmt: skip
    checks = {"decoder": check_decoder(decoders, sample, lat),
              "decoder_float32": check_identity_float32(decoders, sample, lat, precision)}  # fmt: skip
    checks["ann"] = check_ann(cache.setdefault("exact", ExactPath(tower, table, device)),
                              {ann_key(c): make_path({"path": "ann", **c, "threads": "all"})
                               for c in configs}, sample, lat)  # fmt: skip
    log(f"checks: {json.dumps(checks['decoder']['identity'], default=float)[:400]}")

    def only_its_own(path) -> None:
        """Before a row is timed, the CUDA graph recordings of the other paths are dropped and
        the cache emptied: a recording holds the memory of its batch until it is dropped."""
        for other in cache.values():
            if getattr(other, "graphed", None) is not None and other is not path:
                other.graphed.recorded = None
        if device == "cuda":
            torch.cuda.empty_cache()

    rows = run_grid(grid(lat, beams["reported"], headline, ann), make_path, sample, lat, device,
                    log, before_row=only_its_own)  # fmt: skip
    checks["ann"]["chosen"] = choose_ann(checks["ann"], rows, float(lat["ann_share"]))
    return {
        "experiment": "m2_latency",
        "category": cfg["data"]["category"],
        "headline": headline,
        "machine": machine(device),
        "threads": {"all": threads, "from": threads_from, "torch_default": torch_threads},
        "matmul_precision": precision,
        "sample": {
            "cases": len(sample),
            "seed": int(lat["sample_seed"]),
            "history_length_mean": float(sample.hist_len.mean()),
            "catalogue_items": len(in_cat),
        },
        "decoder": {
            "checkpoint": names["genret"],
            "sha256_16": digests[names["genret"]],
            "parameters": sum(p.numel() for p in model.parameters()),
            "sizes": list(model.s.sizes),
            "trie_nodes": [int(t.shape[0]) for t in trie.children],
        },
        "tower": {
            "checkpoint": names["content"],
            "sha256_16": digests[names["content"]],
            "dim": int(table.vectors.shape[1]),
        },
        "scoring": scoring,
        "ann": {
            "m": int(lat["ann_m"]),
            "ef_construction": int(lat["ann_ef_construction"]),
            "seed": int(lat["ann_seed"]),
            "threads": threads,
            "indexes": built,
        },
        "checks": checks,
        "rows": rows,
        "latency": lat,
        "seconds": time.perf_counter() - t0,
    }


# --- What a campaign is launched with, and its record -----------------------------------------


def campaign_inputs(cfg: dict) -> tuple[dict, dict]:
    """What the reported lists add, read from the validation records of the timed seed's
    configuration (gvcr.m2.runs.reported_scoring: never typed, 8.11-n), and the digests those
    records give the timed checkpoints. Refused when a record is missing or adds nothing: the
    campaign times the reported lists (8.12-c, 8.12-d)."""
    from gvcr.m2 import runs

    seed = int(cfg["latency"]["seed"])
    scoring = {s: runs.reported_scoring(cfg, s) for s in ("genret", "content")}
    if "beams" not in scoring["genret"].get("window", {}) or "prior" not in scoring["content"]:
        raise ValueError(f"the reported lists add nothing to time: {scoring}")
    digests = {}
    for s in ("genret", "content"):
        name = runs.checkpoint_name(cfg, s, seed)
        digests[name] = runs.validated_digests(cfg, s)[name]
    return scoring, digests


def records(results_dir: Path, category: str | None = None, smoke: bool = False) -> list[dict]:
    """The campaign's records, oldest first, without those of a dirty tree or a smoke run; with
    `smoke`, a smoke run's records only."""
    out = []
    for path in sorted((Path(results_dir) / "latency").glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("experiment") != "m2_latency":  # a profile's record
            continue
        kept = bool(r.get("smoke")) if smoke else not (r.get("dirty") or r.get("smoke"))
        if not kept or (category and r.get("category") != category):
            continue
        out.append(r | {"_path": path.as_posix()})
    return sorted(out, key=lambda r: r["written_at"])


def chosen_ann(results_dir: Path, category: str, smoke: bool = False) -> dict:
    """The CPU configuration the full grid's last record chose by 8.12-d's rule: the headline
    rows time it."""
    grids = [r for r in records(results_dir, category, smoke) if not r["headline"]]
    if not grids:
        raise FileNotFoundError("no record of the full grid: run it before the headline rows")
    return dict(grids[-1]["checks"]["ann"]["chosen"]["config"])


def write_record(cfg: dict, record: dict, gpu: str) -> Path:
    """The record under <results_dir>/latency/, with the prices it is costed at and when they
    were read (8.12-c), and the provenance of every record."""
    from gvcr.provenance import provenance, write_result

    kind = "headline" if record["headline"] else "grid"
    stamp = record.get("launch_id") or time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    name = f"{record['category']}-{gpu.rstrip('!')}-{kind}-{stamp}.json"
    out = {**record, "gpu_requested": gpu, "prices": cfg["latency"]["prices"],
           **provenance(cfg, seed=int(cfg["latency"]["seed"]))}  # fmt: skip
    out.pop("git", None)  # the launch's commit is in the provenance (cfg["_git"])
    return write_result(Path(cfg["paths"]["results_dir"]) / "latency" / name, out)


# --- Where a search spends a batch (8.12-e, item 2) -----------------------------------------


def _ranges(model) -> list[tuple]:
    """(module, name) pairs whose forward runs inside a named profiler range: the encoder, the
    memory's keys and values for cross-attention, and in each decoder layer its norms, its
    self-attention's key and value projections, its self-attention (query, attention, output),
    its cross-attention and its feed-forward; and the head."""
    out = [(layer, "encoder") for layer in model.encoder] + [(model.enc_norm, "encoder")]
    for layer in model.decoder:
        out += [
            (layer.cross_attn.k, "memory keys and values"),
            (layer.cross_attn.v, "memory keys and values"),
            (layer.norm1, "decoder norms"),
            (layer.norm2, "decoder norms"),
            (layer.norm3, "decoder norms"),
            (layer.self_attn.k, "self-attention keys and values"),
            (layer.self_attn.v, "self-attention keys and values"),
            (layer.self_attn, "self-attention"),
            (layer.cross_attn, "cross-attention"),
            (layer.ff, "feed-forward"),
        ]
    return out + [(model.dec_norm, "head"), (model.head, "head")]


def profile_search(
    path: DecoderPath, sample: Sample, batch: int, batches: int, warmup: int, device: str = "cuda"
) -> dict:
    """torch.profiler over `batches` batches of a decoder path after `warmup` batches, with a
    named range around each part of the model (`_ranges`), pushed and popped by forward hooks so
    that the search's own code is unchanged. A range's GPU time is the device time of the kernels
    launched inside it; what no range covers (the cache's growth and reordering, the
    log-softmax, the trie and the top-k, the copies) is listed by operator. Reported per batch,
    with the batch's time without the profiler and the share of it the GPU's kernels fill. On
    the CPU (`device` "cpu", for tests) the times are the operators' CPU times."""
    from torch.profiler import ProfilerActivity, profile, record_function

    plain = time_row(path, sample, batch, device, batches, warmup)  # before any hook
    names = _ranges(path.model)
    stack: list = []
    handles = []
    for module, name in names:

        def enter(m, args, name=name):
            r = record_function(name)
            r.__enter__()
            stack.append(r)

        def leave(m, args, out):
            stack.pop().__exit__(None, None, None)

        handles += [module.register_forward_pre_hook(enter), module.register_forward_hook(leave)]
    gpu = device == "cuda"
    activities = [ProfilerActivity.CPU, *([ProfilerActivity.CUDA] if gpu else [])]
    try:
        for i in range(warmup):
            path(*sample.part(i * batch, (i + 1) * batch))
        _sync(device)
        with profile(activities=activities) as prof:
            for i in range(batches):
                path(*sample.part(i * batch, (i + 1) * batch))
            _sync(device)
    finally:
        for h in handles:
            h.remove()
    events = prof.key_averages()
    labels = {name for _, name in names}
    total, own = ("device_time_total", "self_device_time_total") if gpu else (
        "cpu_time_total", "self_cpu_time_total")  # fmt: skip
    by_range = {e.key: getattr(e, total) / 1e3 / batches for e in events if e.key in labels}
    # On the GPU a kernel appears twice, as its own event and in the operator that launched it:
    # the total counts kernels, the list operators.
    cuda = torch.autograd.DeviceType.CUDA
    kernels = sum(getattr(e, own) for e in events if e.key not in labels
                  and (e.device_type == cuda or not gpu)) / 1e3 / batches  # fmt: skip
    ops = sorted(
        ((e.key, getattr(e, own) / 1e3 / batches, e.count // batches) for e in events
         if getattr(e, own) > 0 and e.key.startswith("aten::")),
        key=lambda t: -t[1],
    )[:30]  # fmt: skip
    return {
        "rung": path.rung, "half": path.half, "beams": path.beams, "term": path.term is not None,
        "batch": batch, "batches": batches, "median_ms": plain["median_ms"],
        "kernel_ms": kernels, "gpu_busy_share": kernels / plain["median_ms"],
        "by_range_ms": by_range, "top_ops_ms_calls": ops,
    }  # fmt: skip


def run_profile(cfg: dict, checkpoint_dir: Path, scoring: dict, digests: dict, rungs: list,
                device: str = "cuda", log: Callable[[str], None] = print) -> dict:  # fmt: skip
    """The profile of 8.12-e (item 2) for each rung in `rungs` (0, 1, 2 or "half") at the
    settings of `[latency.profile]` (beam widths and batch sizes), on the sample's first cases,
    with the reported list's term where a setting's beams are the reported list's. Rung (2) on a
    GPU is profiled run directly (forward hooks do not run inside a replayed CUDA graph), and its
    time from the graph is recorded beside it."""
    from gvcr.m2 import genret_train, runs
    from gvcr.m2.harness import load_dataset, training
    from gvcr.provenance import file_digest

    lat, prof = cfg["latency"], cfg["latency"]["profile"]
    torch.set_float32_matmul_precision(str(lat["matmul_precision"]))
    ds = load_dataset(cfg)
    in_cat = np.flatnonzero(catalogue(ds, "valid"))
    sample = sample_cases(ds, int(cfg["eval"]["history_cap"]), int(lat["sample"]),
                          int(lat["sample_seed"]))  # fmt: skip
    name = runs.checkpoint_name(cfg, "genret", int(lat["seed"]))
    if file_digest(checkpoint_dir / name) != digests[name]:
        raise RuntimeError(f"{name} is not the checkpoint its validation record describes")
    model, codes = genret_train.load_best(checkpoint_dir / name, device)
    trie = Trie.build(codes, in_cat, model.s.sizes).to(device)
    window = scoring["genret"]["window"]
    term = float(window["beta"]) * runs.window_term(
        training(ds, int(cfg["eval"]["history_cap"])), int(window["days"]),
        int(cfg["split"]["valid_start_ms"]))  # fmt: skip
    out = []
    for rung in rungs:
        for beams, batch in prof["settings"]:
            with_term = int(beams) == int(window["beams"])
            path = DecoderPath(model, codes, in_cat, 2 if rung == "half" else int(rung),
                               int(beams), term if with_term else None, device,
                               half=rung == "half", trie=trie,
                               graphed=rung in (2, "half"))  # fmt: skip
            try:
                graphed = None
                if path.graphed is not None:  # its time from the graph; its profile run directly
                    graphed = time_row(path, sample, int(batch), device, int(prof["batches"]),
                                       int(prof["warmup"]))["median_ms"]  # fmt: skip
                    path.graphed = None  # hooks do not run inside a replayed graph
                r = profile_search(path, sample, int(batch), int(prof["batches"]),
                                   int(prof["warmup"]), device)  # fmt: skip
                if graphed is not None:
                    r["median_ms_from_graph"] = graphed
            except Exception as e:
                if not _is_oom(e):
                    raise
                if device == "cuda":
                    torch.cuda.empty_cache()
                r = {"rung": rung, "beams": int(beams), "batch": int(batch), "fits": False}
            out.append(r)
            log(json.dumps({k: v for k, v in r.items() if k != "top_ops_ms_calls"}, default=float))
    return {"experiment": "m2_latency_profile", "category": cfg["data"]["category"],
            "machine": machine(device), "matmul_precision": str(lat["matmul_precision"]),
            "decoder": {"checkpoint": name, "sha256_16": digests[name]}, "scoring": scoring,
            "profiles": out}  # fmt: skip


def run_compare(cfg: dict, checkpoint_dir: Path, scoring: dict, digests: dict, device: str = "cuda",
                log: Callable[[str], None] = print) -> dict:  # fmt: skip
    """One step of the optimisation (8.12-e): rung (2) as it now stands against rung (1), at the
    settings of `[latency.profile]`, timed as the campaign times a row (three shuffled repeats,
    the median and its range), with the check of identical lists on the first `check_cases`
    cases under the campaign's TF32 products and under float32 products. A change is kept if
    it gains more than a row's range over its repeats."""
    from gvcr.m2 import genret_train, runs
    from gvcr.m2.harness import load_dataset, training
    from gvcr.provenance import file_digest

    lat = cfg["latency"]
    torch.set_float32_matmul_precision(str(lat["matmul_precision"]))
    ds = load_dataset(cfg)
    in_cat = np.flatnonzero(catalogue(ds, "valid"))
    cap = int(cfg["eval"]["history_cap"])
    sample = sample_cases(ds, cap, int(lat["sample"]), int(lat["sample_seed"]))
    name = runs.checkpoint_name(cfg, "genret", int(lat["seed"]))
    if file_digest(checkpoint_dir / name) != digests[name]:
        raise RuntimeError(f"{name} is not the checkpoint its validation record describes")
    model, codes = genret_train.load_best(checkpoint_dir / name, device)
    trie = Trie.build(codes, in_cat, model.s.sizes).to(device)
    window = scoring["genret"]["window"]
    term = float(window["beta"]) * runs.window_term(
        training(ds, cap), int(window["days"]), int(cfg["split"]["valid_start_ms"]))  # fmt: skip
    reported, own = int(window["beams"]), int(lat["own_beams"])
    cache: dict = {}

    def path(rung: int, beams: int) -> DecoderPath:
        key = (rung, beams)
        if key not in cache:
            cache[key] = DecoderPath(model, codes, in_cat, rung, beams,
                                     term if beams == reported else None, device, trie=trie,
                                     graphed=rung == 2)  # fmt: skip
        return cache[key]

    checks: dict = {}
    n = min(int(lat["check_cases"]), len(sample))
    precision = str(lat["matmul_precision"])
    for products in (precision, "highest"):  # the campaign's, and float32 (8.12-e)
        torch.set_float32_matmul_precision(products)
        for beams in (own, reported):
            ref = _search_outputs(path(1, beams), sample, n, int(lat["check_chunk"]))
            got = _search_outputs(path(2, beams), sample, n, int(lat["check_chunk"]))
            checks[f"{products} {beams}"] = compare_searches(*got, *ref)
    torch.set_float32_matmul_precision(precision)
    for beams in (own, reported):  # the CUDA graph's replay against the search run directly
        p = path(2, beams)
        if p.graphed is not None:
            eager, replayed = [], []
            for s in range(0, n, int(lat["check_chunk"])):
                h, hl = sample.part(s, min(s + int(lat["check_chunk"]), n))
                hc = p.codes[torch.from_numpy(np.where(h >= 0, h, 0)).to(device)]
                nl = torch.from_numpy(hl.astype(np.int64)).to(device)
                eager.append([t.cpu().numpy() for t in beam_search(model, hc, nl, trie, beams)])
                replayed.append([t.cpu().numpy() for t in p.graphed(hc, nl)])
            e = [np.concatenate([x[i] for x in eager]) for i in (0, 1)]
            r = [np.concatenate([x[i] for x in replayed]) for i in (0, 1)]
            checks[f"graph against eager {beams}"] = compare_searches(*r, *e)
    log(json.dumps({k: v["cases_differing"] for k, v in checks.items()}))
    rows = [{"path": "decoder", "rung": r, "list": "reported" if b == reported else "own",
             "beams": int(b), "batch": int(batch)}
            for b, batch in lat["profile"]["settings"] for r in (1, 2)]  # fmt: skip
    timed = run_grid(rows, lambda row: path(row["rung"], row["beams"]), sample, lat, device, log)
    return {"experiment": "m2_latency_compare", "category": cfg["data"]["category"],
            "machine": machine(device), "matmul_precision": str(lat["matmul_precision"]),
            "decoder": {"checkpoint": name, "sha256_16": digests[name]}, "scoring": scoring,
            "identity": checks, "rows": timed}  # fmt: skip
