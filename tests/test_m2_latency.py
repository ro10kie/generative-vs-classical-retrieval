"""The timing campaign of checkpoint 4 (docs/design.md, 8.12): what a row times and how its
numbers are formed, what the paths return, and the checks a record carries."""

import json

import numpy as np
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2 import baselines, content, genret_train, runs
from gvcr.m2.beam import as_scores, beam_search
from gvcr.m2.data import M2Paths, convert
from gvcr.m2.harness import MISS, cases, catalogue, load_dataset, rank_cases_offsets, target_ranks
from gvcr.m2.latency import (
    CpuPath,
    DecoderPath,
    ExactPath,
    ann_configs,
    ann_key,
    build_index,
    check_ann,
    choose_ann,
    compare_searches,
    grid,
    index_vectors,
    list_metrics,
    list_ranks,
    median_of_repeats,
    run_campaign,
    run_grid,
    sample_cases,
    time_row,
    tower_table,
)
from gvcr.m2.text import embeddings_path
from gvcr.provenance import file_digest

LAT = {"seed": 0, "sample": 24, "sample_seed": 0, "check_cases": 16, "check_chunk": 5,
       "max_batches": 3, "warmup": 1, "repeats": 2, "order_seed": 0, "matmul_precision": "highest",
       "own_beams": 50, "batches": [1, 4], "tower_batches": [1, 4, 8], "published": [[50, 4], [60, 2]],
       "ann_efs": [8, 64], "ann_static": [10, 13], "ann_kprime": [5, 13], "ann_failed_ef": 64,
       "cpu_exact_batches": [1, 8], "ann_m": 8, "ann_ef_construction": 20, "ann_seed": 0,
       "ann_share": 0.95, "fallback_threads": 1}  # fmt: skip


# --- How a list is read, and how a row's numbers are formed ----------------------------------


def test_list_ranks_follow_the_harness_rule_for_ties():
    rng = np.random.default_rng(0)
    n_items, cases_, places = 30, 40, 7
    items = np.stack([rng.permutation(n_items)[:places] for _ in range(cases_)])
    scores = np.sort(rng.integers(-3, 1, (cases_, places)).astype(np.float32), 1)[:, ::-1].copy()
    items[::5, -2:] = -1  # shorter lists
    scores[::5, -2:] = -np.inf
    target = rng.integers(0, n_items, cases_)
    target[:10] = items[:10, 1]  # listed targets, some tied with the places around them
    dense = as_scores(torch.from_numpy(items), torch.from_numpy(scores), n_items)
    expected = target_ranks(dense, torch.from_numpy(target), torch.ones(n_items, dtype=torch.bool))
    assert list_ranks(items, scores, target).tolist() == expected.tolist()
    assert (list_ranks(items, scores, target)[10:] == MISS).any()


def test_list_metrics_read_recall_at_50_and_ndcg_at_10():
    ranks = np.array([1, 10, 11, 50, 51, MISS])
    seen = np.array([True, True, False, False, True, False])
    m = list_metrics(ranks, seen)
    assert m["all"]["recall@50"] == pytest.approx(4 / 6)
    assert m["all"]["ndcg@10"] == pytest.approx((1 + 1 / np.log2(11)) / 6)
    assert m["seen"]["cases"] == 3 and m["unseen"]["recall@50"] == pytest.approx(2 / 3)


class _Sample:
    """Enough of a Sample for time_row: its length and its parts."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def part(self, a, b):
        return np.zeros((b - a, 3), np.int32), np.ones(b - a, np.int32)


def test_a_row_times_whole_batches_from_the_first_case_and_names_its_tail():
    seen = []

    def run(h, n):
        seen.append(len(h))
        return np.zeros((len(h), 50), np.int64)

    r = time_row(run, _Sample(37), 4, "cpu", max_batches=256, warmup=3)
    assert r["batches"] == 9 and seen == [4] * 12  # three warm-up batches, then the nine
    assert "slowest_ms" in r and "p99_ms" not in r  # fewer than 100 batches
    r = time_row(run, _Sample(500), 1, "cpu", max_batches=120, warmup=0)
    assert r["batches"] == 120 and "p99_ms" in r
    assert r["cases_per_s"] > 0 and r["median_ms"] >= 0


def test_a_row_refuses_an_answer_that_is_not_fifty_items_a_case():
    with pytest.raises(RuntimeError, match="answered"):
        time_row(lambda h, n: np.zeros((len(h), 20)), _Sample(8), 2, "cpu", warmup=0)


def test_a_row_is_the_median_of_its_repeats_with_their_range():
    reps = [{"batch": 8, "batches": 3, "median_ms": m, "slowest_ms": m + 1, "cases_per_s": 8 / m}
            for m in (1.0, 3.0, 2.0)]  # fmt: skip
    out = median_of_repeats(reps)
    assert out["median_ms"] == 2.0 and out["median_ms_range"] == [1.0, 3.0]
    assert out["cases_per_s"] == 4.0 and out["repeats"] == 3 and "p99_ms" not in out


def test_the_grid_holds_every_row_once():
    rows = grid(LAT, 200, headline=False)
    dec = [r for r in rows if r["path"] == "decoder"]
    assert len([r for r in dec if r["list"] != "published"]) == 5 * 2 * 2  # rungs, lists, sizes
    # (50, 4) is the own list at batches of 4, already in the grid; (60, 2) is not.
    assert sorted((str(r["rung"]), r["beams"], r["batch"]) for r in dec
                  if r["list"] == "published") == [
        ("0", 60, 2), ("1", 60, 2), ("2", 60, 2), ("graph", 60, 2)]  # fmt: skip
    assert {r["beams"] for r in dec if r["list"] == "reported"} == {200}
    assert len([r for r in rows if r["path"] == "exact"]) == 3
    ann = [r for r in rows if r["path"] == "ann"]
    configs = ann_configs(LAT)  # ip once, l2 at 2 efs, rerank at 2 x 2, exact
    assert [ann_key(c) for c in configs] == ["ip ef64", "l2 ef8", "l2 ef64", "rerank A10 k5",
                                             "rerank A10 k13", "rerank A13 k5", "rerank A13 k13",
                                             "exact"]  # fmt: skip
    assert len(ann) == 7 * (3 + 1) + 2 and sum(r["threads"] == 1 for r in ann) == 7
    assert sorted(r["batch"] for r in ann if r["method"] == "exact") == [1, 8]
    with pytest.raises(ValueError, match="configuration"):
        grid(LAT, 200, headline=True)
    head = grid(LAT, 200, headline=True, ann={"method": "l2", "ef": 64})
    assert {ann_key(r) for r in head if r["path"] == "ann"} == {"l2 ef64"}
    assert {r["batch"] for r in head if r["path"] == "decoder"} == {1, 32, "largest"}


def test_a_batch_that_does_not_fit_is_recorded_and_the_largest_that_fits_is_found():
    lat = {**LAT, "batches": [1, 8, 32, 128, 512], "max_batches": 2, "warmup": 0, "repeats": 3}
    tried = []

    def make_path(row):
        def run(h, n):
            tried.append((row["rung"], len(h)))
            if row["rung"] == 0 and len(h) > 32:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return np.zeros((len(h), 50), np.int64)

        return run

    rows = [{"path": "decoder", "rung": 0, "list": "own", "beams": 50, "batch": 512},
            {"path": "decoder", "rung": 0, "list": "own", "beams": 50, "batch": "largest"},
            {"path": "decoder", "rung": 1, "list": "own", "beams": 50, "batch": "largest"}]  # fmt: skip
    out = run_grid(rows, make_path, _Sample(2048), lat, "cpu", log=lambda s: None)
    assert out[0]["fits"] is False and out[0]["batches_not_fitting"] == [512]
    assert out[1]["fits"] and out[1]["batch"] == 32 and out[1]["batches_not_fitting"] == [128, 512]
    assert out[2]["fits"] and out[2]["batch"] == 512 and out[2]["repeats"] == 3
    assert tried.count((0, 512)) == 2  # tried once by each row, in the first repeat only


def test_each_row_runs_after_what_frees_the_other_rows():
    calls = []

    def make_path(row):
        def run(h, n):
            return np.zeros((len(h), 50), np.int64)

        run.name = row["path"]
        return run

    rows = [{"path": "a", "batch": 1}, {"path": "b", "batch": 2}]
    lat = {**LAT, "repeats": 2, "warmup": 0, "max_batches": 1}
    run_grid(rows, make_path, _Sample(8), lat, "cpu", log=lambda s: None,
             before_row=lambda path: calls.append(path.name))  # fmt: skip
    assert sorted(calls) == ["a", "a", "b", "b"]  # once before each timing


def test_a_row_keeps_the_most_memory_its_repeats_held():
    reps = [{"batch": 8, "batches": 3, "median_ms": 1.0, "cases_per_s": 8.0, "peak_memory_gb": m}
            for m in (2.0, 3.5, 3.0)]  # fmt: skip
    assert median_of_repeats(reps)["peak_memory_gb"] == 3.5


def test_the_cpu_is_named_by_what_cpuinfo_gives_and_unknown_is_left_out():
    from gvcr.m2.latency import cpu_identity

    gvisor = ("processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 143\n"
              "model name\t: unknown\nstepping\t: unknown\ncpu MHz\t\t: 2900.000\n"
              "flags\t\t: fpu avx2 fma avx512f avx512_vnni amx_tile\n\n"
              "processor\t: 1\nvendor_id\t: Other\n")  # fmt: skip
    cpu = cpu_identity(gvisor)
    assert cpu == {"vendor": "GenuineIntel", "family": 6, "model_number": 143, "mhz": 2900.0,
                   "flags": ["avx2", "fma", "avx512f", "avx512_vnni", "amx_tile"]}  # fmt: skip
    plain = "vendor_id\t: AuthenticAMD\ncpu family\t: 25\nmodel\t\t: 1\nstepping\t: 1\nmodel name\t: EPYC\n"
    assert cpu_identity(plain) == {"vendor": "AuthenticAMD", "family": 25, "model_number": 1,
                                   "stepping": 1, "model_name": "EPYC", "flags": []}  # fmt: skip


def test_an_error_other_than_memory_stops_the_grid():
    def make_path(row):
        def run(h, n):
            raise RuntimeError("a fault")

        return run

    with pytest.raises(RuntimeError, match="fault"):
        run_grid([{"path": "exact", "batch": 1}], make_path, _Sample(8), LAT, "cpu", log=print)


def test_compare_searches_names_the_cases_that_differ():
    ref_items = np.array([[3, 1, 2], [5, 4, -1]])
    ref_scores = np.array([[-1.0, -2.0, -3.0], [-0.5, -0.7, -np.inf]])
    same = compare_searches(ref_items, ref_scores + 1e-7 * np.isfinite(ref_scores), ref_items,
                            ref_scores)  # fmt: skip
    assert same["cases_differing"] == 0 and same["largest_score_difference"] < 1e-6
    items = np.array([[3, 2, 1], [5, 4, -1]])
    scores = np.array([[-1.0, -2.0001, -3.0], [-0.5, -0.71, -np.inf]])
    out = compare_searches(items, scores, ref_items, ref_scores)
    assert out["cases_differing"] == 1 and out["shown"][0]["case"] == 0
    assert out["shown"][0]["places"] == [1, 2] and out["shown"][0]["reference_items"] == [1, 2]
    # Only the case whose items agree is compared place by place; the other at its first change.
    assert out["largest_score_difference"] == pytest.approx(0.01)
    assert out["largest_gap_at_first_difference"] == pytest.approx(0.0001)


# --- The paths on trained models -------------------------------------------------------------

GENRET = {"collision_codes": 16, "levels": 2, "codebook": 3, "kmeans_iter": 20, "width": 16,
          "layers": 1, "heads": 2, "head_dim": 8, "ff": 32, "dropout": 0.1, "lr": 0.01,
          "warmup": 2, "weight_decay": 0.0, "batch_size": 8, "max_steps": 8, "eval_every": 4,
          "patience": 5, "beams": 3, "eval_chunk": 4, "seeds": [0]}  # fmt: skip
CONTENT = {"logq_items": "trained", "dim": 8, "hidden": 16, "item_hidden": 16,
           "temperature": 0.05, "n_uniform": 0, "logq": "none", "lr": 0.01, "batch_size": 8,
           "max_epochs": 3, "patience": 5, "seeds": [0], "prior_betas": [0, 0.5, 2]}  # fmt: skip


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A decoder and a content tower with a prior, trained on a synthetic split of 40 users."""
    root = tmp_path_factory.mktemp("latency")
    mp = pytest.MonkeyPatch()
    mp.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    write_split_files(root / "data", official_lines(synthetic_sequences(n_users=40, n_items=12)))
    cfg = m2_config(root / "data", root / "results", cap=3)
    convert(cfg)
    ds = load_dataset(cfg)
    vectors = np.random.default_rng(0).standard_normal((ds.n_items, 6)).astype(np.float32)
    np.save(embeddings_path(M2Paths.from_config(cfg)), vectors)
    cfg = {**cfg, "genret": GENRET, "content": CONTENT, "popularity": {"days": 300},
           "latency": LAT}  # fmt: skip
    ck = root / "ck"
    runs.train_genret_valid(cfg, "genret", 0, "cpu", ck)
    runs.train_content_valid(cfg, "content", 0, "cpu", ck)
    yield {"cfg": cfg, "ck": ck, "ds": ds, "vectors": vectors}
    mp.undo()


def _decoder(world):
    cfg, ds = world["cfg"], world["ds"]
    model, codes = genret_train.load_best(world["ck"] / runs.checkpoint_name(cfg, "genret", 0),
                                          "cpu")  # fmt: skip
    return model, codes, np.flatnonzero(catalogue(ds, "valid"))


def test_the_sample_is_a_seeded_draw_of_validation_cases_in_the_order_drawn(world):
    ds = world["ds"]
    a, b = sample_cases(ds, 3, 12, seed=0), sample_cases(ds, 3, 12, seed=0)
    assert np.array_equal(a.case, b.case) and not np.array_equal(a.case, np.sort(a.case))
    cs = cases(ds, "valid", 3)
    assert np.array_equal(a.history, cs.history[a.case]) and np.array_equal(a.target,
                                                                           cs.target[a.case])  # fmt: skip
    assert not np.array_equal(sample_cases(ds, 3, 12, seed=1).case, a.case)


def test_the_reported_list_ranks_its_targets_as_the_validation_scoring_does(world):
    """The decoder's reported list (wider beams, the window's term added to the listed items'
    scores) gives every target the rank the harness gives it from the same search (8.11-j)."""
    cfg, ds = world["cfg"], world["ds"]
    model, codes, items = _decoder(world)
    tr = runs.training(ds, 3)
    term = 2.0 * runs.window_term(tr, 300, cfg["split"]["valid_start_ms"])
    path = DecoderPath(model, codes, items, 2, 9, term, "cpu")
    s = sample_cases(ds, 3, 20)
    got_items, got_scores = (t.numpy() for t in path.lists(s.history, s.hist_len))
    assert (np.diff(np.where(np.isfinite(got_scores), got_scores, -1e9), axis=1) <= 0).all()
    mine = list_ranks(got_items, got_scores, s.target)

    def score(h, n):
        found = beam_search(model, torch.from_numpy(codes)[torch.from_numpy(np.where(h >= 0, h, 0))],
                            torch.from_numpy(n.astype(np.int64)), path.trie, 9)  # fmt: skip
        return as_scores(*found, ds.n_items)

    cs = cases(ds, "valid", 3)
    picked = type(cs)(**{k: getattr(cs, k)[s.case] if k != "period" else "valid"
                         for k in cs.__dataclass_fields__})  # fmt: skip
    theirs = rank_cases_offsets(score, picked, catalogue(ds, "valid"), 7,
                                torch.from_numpy(term[None].astype(np.float32)))[0]  # fmt: skip
    assert mine.tolist() == theirs.tolist()
    assert path(s.history[:4], s.hist_len[:4]).shape == (4, 9)  # fewer beams than 50: all


def test_every_rung_and_half_precision_answer_a_request(world):
    model, codes, items = _decoder(world)
    s = sample_cases(world["ds"], 3, 8)
    ref = DecoderPath(model, codes, items, 1, 5, None, "cpu").search_output(s.history, s.hist_len)
    for rung in (0, 2):
        got = DecoderPath(model, codes, items, rung, 5, None, "cpu").search_output(s.history,
                                                                                  s.hist_len)  # fmt: skip
        assert torch.equal(got[0], ref[0])
    half = DecoderPath(model, codes, items, 2, 5, None, "cpu", half=True)
    assert next(half.model.parameters()).dtype == torch.bfloat16
    assert next(model.parameters()).dtype == torch.float32  # the model itself is not changed
    assert half(s.history, s.hist_len).shape == (8, 5)


def _tower(world):
    cfg, ds = world["cfg"], world["ds"]
    c = cfg["content"]
    tower = content.load_best(c, world["ck"] / runs.checkpoint_name(cfg, "content", 0), "cpu",
                              world["vectors"], beta=0.5)  # fmt: skip
    prior = runs.content_prior(cfg, "content", runs.training(ds, 3))
    offset = (0.5 * c["temperature"] * prior).astype(np.float32)
    in_cat = catalogue(ds, "valid")
    return tower, tower_table(tower, world["vectors"], offset, in_cat, "cpu"), offset, in_cat


def test_exact_scoring_lists_the_validation_scoring_order(world):
    """The exact path's score of a catalogue item is the validation scorer's (cosine plus the
    prior at β), and its list is the first places of that ranking (8.12-d (a))."""
    tower, table, offset, in_cat = _tower(world)
    s = sample_cases(world["ds"], 3, 10)
    path = ExactPath(tower, table, "cpu")
    theirs = content.scorer(tower, torch.from_numpy(world["vectors"]), "cpu",
                            torch.from_numpy(offset))(s.history, s.hist_len)  # fmt: skip
    mine = path.scores(s.history, s.hist_len)
    assert torch.allclose(mine, theirs[:, torch.from_numpy(np.flatnonzero(in_cat))], atol=1e-6)
    lists = path(s.history, s.hist_len) if mine.shape[1] >= 50 else None
    assert lists is None or set(lists[0]) <= set(np.flatnonzero(in_cat))


def test_the_index_of_one_length_keeps_the_scores_order():
    """Bachrach et al. 2014, Theorem 1: every vector of the "l2" index has the same length, and
    the squared distance to [q, 1, 0] is a constant less twice the score q.v + o."""
    from gvcr.m2.latency import TowerTable

    rng = np.random.default_rng(0)
    v = rng.standard_normal((30, 4)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    table = TowerTable(v, rng.uniform(-0.4, -0.1, 30).astype(np.float32), np.arange(30),
                       np.arange(30))  # fmt: skip
    x = index_vectors(table, "l2").astype(np.float64)
    assert np.allclose(np.linalg.norm(x, axis=1), np.linalg.norm(x, axis=1).max())
    q = np.r_[v[0] * 0.7, 1.0, 0.0]
    score = v @ v[0] * 0.7 + table.offset
    assert np.allclose(((x - q) ** 2).sum(1), (q @ q) + (x[0] @ x[0]) - 2 * score, atol=1e-5)


def test_every_cpu_way_returns_the_exact_list_when_it_looks_at_everything(world):
    """With an ef as large as the catalogue, and with a static list of every item, the CPU
    ways return the exact lists with the exact scores (8.12-d)."""
    tower, table, _, _ = _tower(world)
    s = sample_cases(world["ds"], 3, 10)
    exact = ExactPath(tower, table, "cpu")
    k = len(table.items)
    want = exact.scores(s.history, s.hist_len).topk(k, dim=1)
    indexes = {kind: build_index(table, kind, 8, 50, 0, 1)[0] for kind in ("ip", "l2", "cos")}
    for config in ({"method": "ip", "ef": 10 * k}, {"method": "l2", "ef": 10 * k},
                   {"method": "rerank", "static": k, "kprime": 5}, {"method": "exact"}):  # fmt: skip
        path = CpuPath(tower, table, config, indexes, 1)
        _, scores = path.labelled(s.history, s.hist_len)
        assert np.allclose(scores, want.values.numpy(), atol=1e-5), config
        assert path(s.history, s.hist_len).shape == (10, k)


def test_the_cost_row_is_the_fastest_that_holds_the_share(world):
    tower, table, _, _ = _tower(world)
    s = sample_cases(world["ds"], 3, 12)
    k = len(table.items)
    indexes = {kind: build_index(table, kind, 8, 50, 0, 1)[0] for kind in ("ip", "l2", "cos")}
    configs = [{"method": "l2", "ef": 10 * k}, {"method": "rerank", "static": k, "kprime": 5},
               {"method": "ip", "ef": 10 * k}, {"method": "exact"}]  # fmt: skip
    paths = {ann_key(c): CpuPath(tower, table, c, indexes, 1) for c in configs}
    out = check_ann(ExactPath(tower, table, "cpu"), paths, s, {**LAT, "check_cases": 12})
    assert all(v["share_of_exact"] == pytest.approx(1.0) for v in out["configs"].values())
    assert out["configs"][f"l2 ef{10 * k}"]["all"] == out["exact"]["all"]
    rows = [{"path": "ann", **c, "threads": t, "batch": 1, "fits": True, "cases_per_s": rate}
            for c, rate in zip(configs, (100.0, 300.0, 900.0, 999.0), strict=True)
            for t in ("all", 1)]  # fmt: skip
    chosen = choose_ann(out, rows, 0.95)
    assert chosen["key"] == f"rerank A{k} k5"  # "ip" and "exact" are not candidates
    out["configs"][f"rerank A{k} k5"]["share_of_exact"] = 0.5
    assert choose_ann(out, rows, 0.95)["key"] == f"l2 ef{10 * k}"
    for v in out["configs"].values():
        v["share_of_exact"] = 0.5
    assert "none reaches" in choose_ann(out, rows, 0.95)["chosen_by"]


def test_a_campaign_runs_end_to_end_and_its_rungs_agree(world):
    cfg = world["cfg"]
    items = _decoder(world)[2]
    names = {s: runs.checkpoint_name(cfg, s, 0) for s in ("genret", "content")}
    digests = {n: file_digest(world["ck"] / n) for n in names.values()}
    scoring = {"genret": {"window": {"days": 300, "beta": 2.0, "beams": 20}},
               "content": {"prior": {"days": 300, "beta": 0.5}}}  # fmt: skip
    # The catalogue holds 13 items: a list of 13 is a whole answer, fewer beams are refused.
    assert len(items) == 13
    cfg = {**cfg, "latency": {**LAT, "own_beams": 13, "published": [[13, 4], [16, 2]],
                              "matmul_precision": "high"}}  # fmt: skip
    record = run_campaign(cfg, world["ck"], "cpu", scoring, digests, log=lambda s: None)
    json.dumps(record, default=float)
    ident = record["checks"]["decoder"]["identity"]
    assert all(v["cases_differing"] == 0 for v in ident.values()), ident
    f32 = record["checks"]["decoder_float32"]
    assert f32["matmul_precision"] == "highest" and set(f32["identity"]) == set(ident)
    for checked in (record["checks"]["decoder"]["reported"], f32["reported"]):
        assert {"rung0_own", "rung2_reported", "runggraph_own", "runghalf_reported"} <= set(checked)
        assert all(v["differ_as_sets"] <= v["differ_in_order"] for k, v in checked.items()
                   if k.startswith("rung"))  # fmt: skip
        assert checked["rung2_own"]["differ_in_order"] == 0  # on the CPU: the same lists
    assert "cpu" in record["machine"] and "cpu_model" not in record["machine"]
    assert torch.get_float32_matmul_precision() == "high"  # the campaign's, restored
    torch.set_float32_matmul_precision("highest")
    m = record["checks"]["decoder"]["metrics"]
    assert m["rung0_reported"] == m["rung1_reported"] == m["rung2_reported"]
    assert all(r["fits"] for r in record["rows"]) and record["sample"]["cases"] == 24
    reported = [r for r in record["rows"] if r["path"] == "decoder" and r["list"] == "reported"]
    assert {r["beams"] for r in reported} == {20}
    with pytest.raises(RuntimeError, match="not the checkpoint"):
        run_campaign(cfg, world["ck"], "cpu", scoring, {**digests, names["genret"]: "0" * 16})
    short = {**cfg, "latency": {**cfg["latency"], "own_beams": 12}}
    with pytest.raises(ValueError, match="beam widths"):
        run_campaign(short, world["ck"], "cpu", scoring, digests)


def test_a_profile_names_where_a_search_spends_a_batch(world):
    from gvcr.m2.latency import profile_search

    model, codes, items = _decoder(world)
    s = sample_cases(world["ds"], 3, 12)
    path = DecoderPath(model, codes, items, 1, 13, None, "cpu")
    r = profile_search(path, s, 4, 2, 1, device="cpu")
    assert {"encoder", "self-attention", "cross-attention", "feed-forward", "head"} <= set(
        r["by_range_ms"])  # fmt: skip
    assert r["top_ops_ms_calls"] and r["median_ms"] > 0
    assert not model.decoder[0].self_attn._forward_hooks  # the hooks are removed
