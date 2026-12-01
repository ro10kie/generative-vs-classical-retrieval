"""The vectorised co-visitation matrices and rules against direct transcriptions of the
notebook's logic (pandas merge / Counter), with the deterministic tie-breaks documented in
gvcr.covisit and gvcr.rules."""

import itertools
import random
from collections import Counter, defaultdict

import numpy as np
import polars as pl
import pytest

from gvcr.covisit import SPECS, TYPE_WEIGHT, build_matrix, build_matrix_chunked
from gvcr.rules import N, covisit_predictions, popular

T0 = 1_659_304_800


def synthetic_events(seed: int, n_sessions: int, n_items: int, max_len: int) -> pl.DataFrame:
    rng = random.Random(seed)
    rows = []
    for s in range(n_sessions):
        ts = T0 + rng.randint(0, 20 * 86400)
        for pos in range(rng.randint(1, max_len)):
            ts += rng.choice([0, 5, 300, 7200, 3 * 86400])
            t = rng.choices([0, 1, 2], weights=[6, 3, 1])[0]
            rows.append((s, pos, rng.randrange(n_items), ts, t))
    return pl.DataFrame(
        rows,
        schema={
            "session": pl.Int32,
            "pos": pl.Int16,
            "aid": pl.Int32,
            "ts": pl.Int32,
            "type": pl.Int8,
        },
        orient="row",
    )


def reference_matrix(events: pl.DataFrame, name: str) -> dict[int, list[int]]:
    spec = SPECS[name]
    t0, t1 = events["ts"].min(), events["ts"].max()
    weights: dict[tuple[int, int], float] = defaultdict(float)
    for _, g in events.group_by("session"):
        rows = g.rows(named=True)
        if spec.buys_only:
            rows = [r for r in rows if r["type"] in (1, 2)]
        rows.sort(key=lambda r: (-r["ts"], -r["pos"]))
        tail = rows[:30]
        seen = set()
        for x in tail:  # most recent x first, then most recent y: first kept pair wins
            for y in tail:
                if x["aid"] == y["aid"] or abs(x["ts"] - y["ts"]) >= spec.window_s:
                    continue
                key = (x["aid"], y["aid"])
                if key in seen:
                    continue
                seen.add(key)
                if name == "carts_orders":
                    w = TYPE_WEIGHT[y["type"]]
                elif name == "buy2buy":
                    w = 1.0
                else:
                    w = 1 + 3 * (x["ts"] - t0) / (t1 - t0)
                weights[key] += w
    by_x: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for (ax, ay), w in weights.items():
        by_x[ax].append((w, ay))
    return {
        ax: [ay for _, ay in sorted(v, key=lambda t: (-t[0], t[1]))[: spec.top_k]]
        for ax, v in by_x.items()
    }


def as_dict(matrix: pl.DataFrame) -> dict[int, list[int]]:
    m = matrix.sort("aid_x", "rank")
    return {int(k[0]): g["aid_y"].to_list() for k, g in m.group_by("aid_x", maintain_order=True)}


@pytest.mark.parametrize("name", list(SPECS))
def test_matrix_matches_transcription(name):
    events = synthetic_events(seed=5, n_sessions=300, n_items=40, max_len=45)
    assert as_dict(build_matrix(events, SPECS[name])) == reference_matrix(events, name)


@pytest.mark.parametrize("name", list(SPECS))
def test_chunked_matrix_equals_in_memory(name, tmp_path):
    events = synthetic_events(seed=6, n_sessions=500, n_items=60, max_len=40)
    expected = build_matrix(events, SPECS[name])
    build_matrix_chunked(events.lazy(), SPECS[name], tmp_path / "m.parquet", tmp_path / "w", 7, 3)
    got = pl.read_parquet(tmp_path / "m.parquet")
    assert as_dict(got) == as_dict(expected)
    np.testing.assert_allclose(
        got.sort("aid_x", "rank")["wgt"].to_numpy(),
        expected.sort("aid_x", "rank")["wgt"].to_numpy(),
    )


def reference_rules(history, top_clicks_m, top_buys_m, top_b2b_m, pad_clicks, pad_orders):
    """Transcription of suggest_clicks / suggest_buys (Counter keeps insertion order on ties),
    with padding as intended (skipping items already in the list)."""

    def pad(result, popular_items):
        return result + [a for a in popular_items if a not in result][: N - len(result)]

    out = {}
    for (sid,), g in history.sort("session", "ts", "pos").group_by("session", maintain_order=True):
        aids, types = g["aid"].to_list(), g["type"].to_list()
        unique_aids = list(dict.fromkeys(aids[::-1]))
        buys = [a for a, t in zip(aids, types) if t in (1, 2)]
        unique_buys = list(dict.fromkeys(buys[::-1]))

        if len(unique_aids) >= 20:
            weights = np.logspace(0.1, 1, len(aids), base=2, endpoint=True) - 1
            c = Counter()
            for a, w, t in zip(aids, weights, types):
                c[a] += w * TYPE_WEIGHT[t]
            clicks = [k for k, _ in c.most_common(20)]
        else:
            aids2 = list(
                itertools.chain(*[top_clicks_m[a] for a in unique_aids if a in top_clicks_m])
            )
            top2 = [a for a, _ in Counter(aids2).most_common(20) if a not in unique_aids]
            clicks = unique_aids + top2[: 20 - len(unique_aids)]
        clicks = pad(clicks, pad_clicks)

        if len(unique_aids) >= 20:
            weights = np.logspace(0.5, 1, len(aids), base=2, endpoint=True) - 1
            c = Counter()
            for a, w, t in zip(aids, weights, types):
                c[a] += w * TYPE_WEIGHT[t]
            aids3 = list(itertools.chain(*[top_b2b_m[a] for a in unique_buys if a in top_b2b_m]))
            for a in aids3:
                c[a] += 0.1
            b = [k for k, _ in c.most_common(20)]
        else:
            aids2 = list(itertools.chain(*[top_buys_m[a] for a in unique_aids if a in top_buys_m]))
            aids3 = list(itertools.chain(*[top_b2b_m[a] for a in unique_buys if a in top_b2b_m]))
            top2 = [a for a, _ in Counter(aids2 + aids3).most_common(20) if a not in unique_aids]
            b = unique_aids + top2[: 20 - len(unique_aids)]
        b = pad(b, pad_orders)
        out[sid] = (clicks, b)
    return out


@pytest.mark.parametrize("with_pad", [False, True])
def test_rules_match_transcription(with_pad):
    train = synthetic_events(seed=7, n_sessions=800, n_items=50, max_len=60)
    history = synthetic_events(seed=8, n_sessions=400, n_items=50, max_len=60).with_columns(
        pl.col("session") + 10_000
    )
    allowed = pl.concat([train, history])
    matrices = {name: build_matrix(allowed, spec) for name, spec in SPECS.items()}
    pad_clicks = popular(history, 0) if with_pad else []
    pad_orders = popular(history, 2) if with_pad else []

    got = covisit_predictions(history, matrices, pad_clicks, pad_orders)
    ref = reference_rules(
        history,
        as_dict(matrices["clicks"]),
        as_dict(matrices["carts_orders"]),
        as_dict(matrices["buy2buy"]),
        pad_clicks,
        pad_orders,
    )
    assert got.height == len(ref)
    long_sessions = 0
    for row in got.iter_rows(named=True):
        clicks, buys = ref[row["session"]]
        assert row["clicks"] == clicks, row["session"]
        assert row["carts"] == buys == row["orders"], row["session"]
        long_sessions += len(set(history.filter(pl.col("session") == row["session"])["aid"])) >= 20
    assert long_sessions > 20  # both branches are exercised


@pytest.mark.parametrize("name", list(SPECS))
def test_first_rows_of_a_wide_matrix_are_the_normal_matrix(name, tmp_path):
    from dataclasses import replace

    events = synthetic_events(seed=9, n_sessions=500, n_items=60, max_len=40)
    spec = SPECS[name]
    normal = tmp_path / "n.parquet"
    wide = tmp_path / "w.parquet"
    build_matrix_chunked(events.lazy(), spec, normal, tmp_path / "wn", 4, 2)
    build_matrix_chunked(events.lazy(), replace(spec, top_k=40), wide, tmp_path / "ww", 4, 2)
    cut = pl.read_parquet(wide).filter(pl.col("rank") < spec.top_k).sort("aid_x", "rank")
    assert cut.equals(pl.read_parquet(normal).sort("aid_x", "rank"))
