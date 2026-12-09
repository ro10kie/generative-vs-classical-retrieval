"""Checkpoint 4's figures are drawn from campaign records (docs/design.md, 8.12-h)."""

from gvcr.m2.figures import cost_per_million, throughput_by_batch


def _record(gpu: str, rate: float) -> dict:
    rows = [{"path": "decoder", "rung": r, "list": name, "beams": beams, "batch": b, "fits": True,
             "cases_per_s": rate * b * (i + 1)}
            for i, r in enumerate((0, 1, 2, "graph", "half"))
            for name, beams in (("own", 50), ("reported", 200)) for b in (1, 32)]  # fmt: skip
    rows += [{"path": "exact", "batch": b, "fits": True, "cases_per_s": rate * 100 * b}
             for b in (1, 32)]  # fmt: skip
    rows += [{"path": "ann", "method": "l2", "ef": 512, "threads": t, "batch": 1, "fits": True,
              "cases_per_s": rate * 50} for t in ("all", 1)]  # fmt: skip
    return {"machine": {"gpu": gpu}, "rows": rows, "gpu_requested": gpu.split()[0],
            "latency": {"cores": 8.0, "memory_gib": 64},
            "prices": {"read": "2026-12-09", "h100": 0.001192, "l4": 0.000206,
                       "core": 0.0000131, "gib": 0.00000222},
            "checks": {"ann": {"chosen": {"key": "l2 ef512"}}}}  # fmt: skip


def test_both_figures_are_drawn_from_records(tmp_path):
    grid, head = _record("H100 x", 10.0), _record("L4 x", 2.0)
    a = throughput_by_batch(grid, tmp_path / "a.png")
    b = cost_per_million([grid, head], tmp_path / "b.png")
    assert a.stat().st_size > 10_000 and b.stat().st_size > 10_000
