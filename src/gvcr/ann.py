"""Approximate nearest-neighbour index over the two-tower item vectors (docs/design.md, 6.3).

hnswlib HNSW with the inner-product space over L2-normalised vectors, so its order is the cosine
order the model was trained with. Labels are item indices (aid + 1); padding (index 0) is not
in the index. The same index file is loaded by the C++ service (checkpoint 4).

Offline metrics use exact search (gvcr.tower_eval); this module measures how much of the exact
top k the index returns and how fast.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import hnswlib
import numpy as np


@dataclass(frozen=True)
class AnnParams:
    m: int = 32  # graph degree
    ef_construction: int = 200
    seed: int = 0
    threads: int = 0  # 0: all cores

    @classmethod
    def from_config(cls, section: dict) -> AnnParams:
        return cls(
            m=int(section["m"]),
            ef_construction=int(section["ef_construction"]),
            seed=int(section["seed"]),
            threads=int(section["threads"]),
        )


def _threads(p: AnnParams) -> int:
    return p.threads if p.threads > 0 else -1


def build_index(vectors: np.ndarray, p: AnnParams) -> hnswlib.Index:
    """Index of rows 1 .. N-1 of `vectors` [N, d] (row 0 is padding), labelled by row."""
    n, d = vectors.shape
    index = hnswlib.Index(space="ip", dim=d)
    index.init_index(
        max_elements=n - 1, ef_construction=p.ef_construction, M=p.m, random_seed=p.seed
    )
    index.add_items(
        np.ascontiguousarray(vectors[1:], dtype=np.float32),
        np.arange(1, n),
        num_threads=_threads(p),
    )
    return index


def search(
    index: hnswlib.Index, queries: np.ndarray, k: int, ef: int, threads: int = -1
) -> np.ndarray:
    """Item indices [m, k], best first."""
    index.set_ef(max(ef, k))
    labels, _ = index.knn_query(
        np.ascontiguousarray(queries, dtype=np.float32), k=k, num_threads=threads
    )
    return labels.astype(np.int32)


def overlap_at_k(approx: np.ndarray, exact: np.ndarray) -> float:
    """Mean share of the exact top k that the approximate top k contains."""
    k = exact.shape[1]
    hits = (approx[:, :, None] == exact[:, None, :]).any(axis=1).sum(axis=1)
    return float(hits.mean() / k)


def single_query_latency_us(
    index: hnswlib.Index, queries: np.ndarray, k: int, ef: int
) -> dict[str, float]:
    """One query at a time on one thread: p50 and p99 in microseconds."""
    index.set_ef(max(ef, k))
    q = np.ascontiguousarray(queries, dtype=np.float32)
    times = np.empty(len(q))
    for i in range(len(q)):
        t = time.perf_counter()
        index.knn_query(q[i : i + 1], k=k, num_threads=1)
        times[i] = time.perf_counter() - t
    return {
        "p50_us": float(np.percentile(times, 50) * 1e6),
        "p99_us": float(np.percentile(times, 99) * 1e6),
    }
