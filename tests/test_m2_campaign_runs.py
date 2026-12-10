"""The comparison of the campaign's two runs reads its numbers from the records
(docs/design.md, 8.12-i; `scripts/m2_latency.py runs`)."""

import json

import pytest

from gvcr.m2.report import campaign_runs, compare_runs, run_comparison_text

# the rerun's decoder gains less as the batch grows: 2.0, 1.5 and 1.1 at 1, 32 and "largest"
GAIN = {1: 2.0, 32: 1.5, "largest": 1.1}
SIZE = {1: 1, 32: 32, "largest": 256}


def _record(gpu, headline, written, fast, share, cpu, largest_size=256) -> dict:
    size = SIZE | {"largest": largest_size}
    rows = [{"path": "decoder", "rung": r, "list": "own", "beams": 50, "batch_asked": b,
             "batch": size[b], "fits": True,
             "median_ms": (10.0 if r == 1 else 2.5) / (GAIN[b] if fast else 1.0),
             "cases_per_s": 100.0 * size[b] * (GAIN[b] if fast else 1.0) * (4 if r == "graph" else 1)}
            for r in (1, "graph") for b in (1, 32, "largest")]  # fmt: skip
    # the CPU's re-ranking: twice as fast at one case, a quarter as fast at 32 in the rerun
    cpu_speed = {1: 2.0, 32: 0.25} if fast else {1: 1.0, 32: 1.0}
    rows += [{"path": "ann", "method": "rerank", "static": 20000, "kprime": 100, "threads": "all",
              "batch_asked": b, "batch": b, "fits": True, "median_ms": 1.0,
              "cases_per_s": 1000.0 * b ** 0.5 * cpu_speed[b]} for b in (1, 32)]  # fmt: skip
    configs = {"rerank A20000 k100": {"share_of_exact": share, "all": {"recall@50": share / 10}}}
    metrics = {"rung1_own": {"all": {"recall@50": 0.02}}}
    if fast:  # a check only the rerun recorded
        metrics["rung1_reported"] = {"all": {"recall@50": 0.03}}
    return {"experiment": "m2_latency", "category": "Home_and_Kitchen", "headline": headline,
            "machine": {"gpu": gpu, **cpu}, "rows": rows, "launch_id": f"{gpu}-{written}",
            "commit": "abc", "dirty": False, "smoke": False, "seconds": 600.0,
            "written_at": written,
            "checks": {"decoder": {"metrics": metrics,
                                   "identity": {"rung0_own": {"cases_differing": 0,
                                                              "shown": [{"case": 1}]}}},
                       "ann": {"exact": {"all": {"recall@50": 0.026}}, "configs": configs,
                               "chosen": {"key": "rerank A20000 k100", "cases_per_s": 1.0}}}}  # fmt: skip


OLD = {"cpu_model": "unknown", "cpu_flags": ["avx2"]}
NEW = {"cpu": {"vendor": "GenuineIntel", "family": 6, "model_number": 143, "flags": ["avx2"]}}


def _write(tmp_path, recs):
    (tmp_path / "latency").mkdir(exist_ok=True)
    for i, r in enumerate(recs):
        (tmp_path / "latency" / f"r{i}.json").write_text(json.dumps(r))
    return tmp_path


@pytest.fixture
def results(tmp_path):
    return _write(tmp_path, [
        _record("H100", False, "2026-12-09T19:00", False, 0.95, OLD),
        _record("L4", True, "2026-12-09T20:00", False, 0.95, OLD),
        _record("H100", False, "2026-12-09T22:00", True, 0.96, NEW),
        _record("L4", True, "2026-12-09T23:00", True, 0.95, NEW),
    ])  # fmt: skip


def test_runs_are_a_grid_and_the_headline_records_after_it(results):
    runs = campaign_runs(results)
    assert [[r["machine"]["gpu"] for r in run] for run in runs] == [["H100", "L4"], ["H100", "L4"]]


def test_comparison_takes_its_ratios_from_the_records(results):
    first, rerun = (run[0] for run in campaign_runs(results))
    c = compare_runs(first, rerun)
    # the largest batch is the last one both ran (resolved to 256), not the first
    assert [(e["batch"], round(e["ratio"], 6)) for e in c["largest"]] == [(256, 1.1)] * 2
    # the best batch of each run is its own fastest: 256 in both
    assert [e["best"][1::2] for e in c["largest"]] == [(256, 256)] * 2
    assert [round(e["best_ratio"], 6) for e in c["largest"]] == [1.1] * 2
    assert sorted(round(q, 6) for q in c["gpu_rows"]) == [1.1, 1.1, 1.5, 1.5, 2.0, 2.0]
    assert sorted(round(e["ratio"], 6) for e in c["cpu_rows"]) == [0.25, 2.0]
    assert [e["ms"] for e in c["alone"] if e["rung"] == 1] == [(10.0, 5.0)]
    assert [e["ms"] for e in c["alone"] if e["rung"] == "graph"] == [(2.5, 1.25)]
    # the cost row's batch is where the chosen configuration ran fastest
    assert c["cost_row"][0][2] == 32 and c["cost_row"][1][2] == 1
    assert c["shares"]["rerank A20000 k100"][:2] == (0.95, 0.96)
    assert c["checks_compared"] == 3 and c["checks_differing"] == []  # "shown" is skipped
    assert c["checks_only"] == ([], ["/decoder/metrics/rung1_reported/all/recall@50"])
    text = run_comparison_text(results)
    assert "GenuineIntel family 6 model 143" in text and "model unknown" in text
    assert text.count("== ") == 2
    assert (
        "rung 1 over rung 2's CUDA graph, a request alone, 50 beams: first run 4.0 times, rerun 4.0"
        in text
    )
    assert "recorded by one run only: first run 0, rerun 1" in text


def test_a_check_that_moved_is_named(results):
    first, rerun = (run[1] for run in campaign_runs(results))
    rerun["checks"]["decoder"]["metrics"]["rung1_own"]["all"]["recall@50"] = 0.021
    assert compare_runs(first, rerun)["checks_differing"] == [
        "/decoder/metrics/rung1_own/all/recall@50"
    ]


def test_largest_batches_of_different_sizes_are_not_paired(tmp_path):
    first = _record("L4", True, "2026-12-09T20:00", False, 0.95, OLD)
    rerun = _record("L4", True, "2026-12-09T23:00", True, 0.95, NEW, largest_size=128)
    c = compare_runs(first, rerun)
    assert [e["batch"] for e in c["largest"]] == [32, 32]


def test_a_record_without_its_twin_is_named(tmp_path):
    path = _write(tmp_path, [
        _record("H100", False, "2026-12-09T19:00", False, 0.95, OLD),
        _record("L4", True, "2026-12-09T20:00", False, 0.95, OLD),
        _record("H100", False, "2026-12-09T22:00", True, 0.96, NEW),
    ])  # fmt: skip
    text = run_comparison_text(path)
    assert text.count("== H100: launch") == 1
    assert "L4-2026-12-09T20:00 of the first run has no record on the same GPU" in text


def test_the_last_record_of_a_kind_is_compared_and_the_band_is_applied(tmp_path):
    path = _write(tmp_path, [
        _record("H100", False, "2026-12-09T19:00", False, 0.95, OLD),
        _record("L4", True, "2026-12-09T20:00", False, 0.95, OLD),
        _record("H100", False, "2026-12-09T22:00", True, 0.96, NEW),
        _record("L4", True, "2026-12-09T22:30", False, 0.95, NEW),  # superseded
        _record("L4", True, "2026-12-09T23:00", True, 0.95, NEW),
    ])  # fmt: skip
    text = run_comparison_text(path)
    assert "against L4-2026-12-09T23:00" in text and "L4-2026-12-09T22:30" not in text
    first, rerun = (
        _record("L4", True, "a", False, 0.95, OLD),
        _record("L4", True, "b", True, 0.95, NEW),
    )
    assert [e["batch"] for e in compare_runs(first, rerun)["outside_band"]] == [256, 256]  # 1.1
    assert compare_runs(first, rerun, band=0.2)["outside_band"] == []


def test_a_nan_in_both_runs_is_not_a_difference(results):
    first, rerun = (run[0] for run in campaign_runs(results))
    for rec in (first, rerun):
        rec["checks"]["decoder"]["metrics"]["rung1_own"]["unseen"] = {"recall@50": float("nan")}
    assert compare_runs(first, rerun)["checks_differing"] == []
