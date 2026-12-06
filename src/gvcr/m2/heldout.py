"""Use of the test period (docs/design.md, 8.3-i).

The test period is evaluated only through `evaluate_test`:

- it needs `allow_heldout=True`, and a clean commit (outside smoke runs), so that the evaluated
  configuration is the committed one;
- a rung's test evaluation has a role: "reference" (the reference-size configuration fixed in
  advance, 8.3-i kind 1) or "final" (the configuration frozen on validation, kind 2). Each rung
  gets at most one standing evaluation per role, and a configuration is evaluated at most once;
- every evaluation is appended to <results_dir>/heldout_log.jsonl with its date, commit,
  configuration and result, and its result file goes to <results_dir>/test/;
- an evaluation stops counting only when `void_result` appends a record that names it and the
  fault (8.3-i). The log is only ever appended to.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from gvcr.m2.harness import HeldoutAccessError, ScoreFn, cases, evaluate, load_dataset
from gvcr.provenance import current_git, provenance, write_result

ROLES = ("reference", "final")


def log_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["results_dir"]) / "heldout_log.jsonl"


def read_log(cfg: dict) -> list[dict]:
    path = log_path(cfg)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(cfg: dict, entry: dict) -> None:
    path = log_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def standing_evaluations(cfg: dict) -> list[dict]:
    """Test evaluations in the log that no void record names."""
    entries = read_log(cfg)
    voided = {e["voids"] for e in entries if e["kind"] == "void"}
    return [e for e in entries if e["kind"] == "test_evaluation" and e["id"] not in voided]


def check_allowed(cfg: dict, rung: str, role: str, config_hash: str) -> None:
    """Refuse an evaluation the log does not allow."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    for e in standing_evaluations(cfg):
        if e["rung"] == rung and e["config_hash"] == config_hash:
            raise HeldoutAccessError(
                f"{rung} configuration {config_hash} was evaluated on the test period "
                f"({e['id']}); a second evaluation needs that result voided first (8.3-i)"
            )
        if e["rung"] == rung and e["role"] == role:
            raise HeldoutAccessError(
                f"{rung} has its {role} test evaluation ({e['id']}); a configuration changed "
                "after it gets no second one (8.3-i)"
            )


def _mean_and_spread(per_seed: dict[str, dict]) -> dict:
    """Mean and standard deviation over seeds of every metric (ddof 1; 0 for one seed)."""
    first = next(iter(per_seed.values()))
    out: dict = {}
    for group in ("all", "seen", "unseen"):
        out[group] = {}
        for name in first[group]:
            if name == "cases":
                out[group][name] = first[group][name]
                continue
            values = np.array([m[group][name] for m in per_seed.values()])
            out[group][name] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
    out["unseen_share"] = first["unseen_share"]
    out["random_line"] = first["random_line"]
    out["catalogue_items"] = first["catalogue_items"]
    return out


def evaluate_test(
    cfg: dict,
    rung: str,
    role: str,
    config_hash: str,
    config: dict,
    score_fns: dict[str, ScoreFn],
    allow_heldout: bool = False,
    device: str = "cpu",
) -> dict:
    """Evaluate one configuration of a rung on the test period, every seed together (`score_fns`
    maps a seed, or "-" for a rung without seeds, to its scoring function)."""
    if not allow_heldout:
        raise HeldoutAccessError(
            "the test period is evaluated only with allow_heldout=True, for a configuration "
            "fixed in advance or frozen on validation (8.3-i)"
        )
    git = current_git(cfg)
    if git["dirty"] and not cfg.get("smoke"):
        raise HeldoutAccessError("commit the code and configuration before a test evaluation")
    check_allowed(cfg, rung, role, config_hash)
    ev = cfg["eval"]
    ks, cap, chunk = [int(k) for k in ev["ks"]], int(ev["history_cap"]), int(ev["case_chunk"])
    ds = load_dataset(cfg)
    cs = cases(ds, "test", cap, allow_heldout=True)
    per_seed = {str(s): evaluate(fn, ds, cs, ks, chunk, device) for s, fn in score_fns.items()}
    when = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
    result = {
        "experiment": "m2_test",
        "rung": rung,
        "role": role,
        "period": "test",
        "category": cfg["data"]["category"],
        "config_hash": config_hash,
        "config": config,
        "seeds": list(per_seed),
        "metrics": _mean_and_spread(per_seed),
        "metrics_per_seed": per_seed,
        **provenance(cfg, seed=None),
    }
    evaluation_id = f"{rung}-{role}-{config_hash}-{when}"
    path = write_result(
        Path(cfg["paths"]["results_dir"]) / "test" / f"{evaluation_id}.json", result
    )
    entry = {
        "kind": "test_evaluation",
        "id": evaluation_id,
        "rung": rung,
        "role": role,
        "config_hash": config_hash,
        "config": config,
        "result_file": str(path),
        "metrics": result["metrics"],
        **{k: result[k] for k in ("commit", "dirty", "started_at", "config_source", "smoke")},
    }
    _append(cfg, entry)
    print(f"logged to {log_path(cfg)}; add to WORKLOG.md: {json.dumps(entry, default=str)}")
    return result


def void_result(cfg: dict, evaluation_id: str, fault: str) -> dict:
    """Mark a logged test evaluation void, naming the pipeline fault that was fixed (8.3-i)."""
    ids = {e["id"] for e in standing_evaluations(cfg)}
    if evaluation_id not in ids:
        raise KeyError(f"no standing test evaluation {evaluation_id!r}")
    if not fault.strip():
        raise ValueError("name the fault")
    entry = {"kind": "void", "voids": evaluation_id, "fault": fault, **provenance(cfg, seed=None)}
    _append(cfg, entry)
    return entry
