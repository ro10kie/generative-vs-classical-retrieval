"""HNSW index over item vectors (gvcr.ann)."""

import numpy as np

from gvcr.ann import AnnParams, build_index, overlap_at_k, search, single_query_latency_us

RNG = np.random.default_rng(0)


def unit(n, d):
    x = RNG.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_index_returns_the_exact_cosine_top_k_and_never_padding():
    vectors = unit(501, 16)
    vectors[0] = 0  # padding row: never indexed
    queries = unit(40, 16)
    index = build_index(vectors, AnnParams(m=16, ef_construction=200, threads=1))
    approx = search(index, queries, k=10, ef=500, threads=1)
    exact = np.argsort(-(queries @ vectors[1:].T), axis=1)[:, :10] + 1
    assert (approx != 0).all()
    assert np.array_equal(approx, exact)
    assert overlap_at_k(approx, exact) == 1.0


def test_overlap_counts_shared_items_regardless_of_order():
    exact = np.array([[1, 2, 3, 4]])
    assert overlap_at_k(np.array([[4, 3, 9, 8]]), exact) == 0.5


def test_single_query_latency_reports_percentiles():
    vectors = unit(101, 8)
    index = build_index(vectors, AnnParams(m=8, ef_construction=50, threads=1))
    lat = single_query_latency_us(index, unit(30, 8), k=5, ef=20)
    assert 0 < lat["p50_us"] <= lat["p99_us"]
