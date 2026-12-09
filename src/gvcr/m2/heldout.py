"""Use of the test period (docs/design.md, 8.3-i).

The test period is evaluated only through `evaluate_test`, or for a category scored on Modal
through `begin_test` and `record_test` around a logged launch (gvcr.m2.launch.test_remote):

- it needs `allow_heldout=True`, and a clean commit (outside smoke runs), so that the evaluated
  configuration is the committed one;
- the configuration's hash is computed here from the configuration itself, and the rung must be
  one of RUNGS;
- an evaluation has a role: "reference", the reference-size configuration fixed in advance to
  read the pipeline against a published number (8.3-i, kind 1: only SASRec and the generative
  model, only on Video_Games), or "final", the configuration frozen on validation (kind 2). Per
  category, a rung gets at most one standing evaluation per role, and a configuration is
  evaluated once;
- on the categories of EXTRA_READS, the final step makes two more kinds of reads, each once and
  logged like the others (8.3-i as added on 2026-12-07; 8.11-e, 8.11-f, 8.11-j): "without_term",
  a trained rung's frozen models without the term their reported list adds to its scores, and
  "reference_line", the untrained text-neighbour list, which is no rung. A rung's list without
  its term is of the models of its reported list: the two logged configurations differ in
  nothing but what is added;
- an evaluation stops counting only when `void_result` appends a record that names it and the
  fault that was fixed (8.3-i); the same configuration is then evaluated again only at a
  different commit, since a fix changes the code;
- every evaluation is appended to <results_dir>/heldout_log.jsonl with its date, commit,
  category, configuration and result, and its result file goes to <results_dir>/test/. Reads of
  the test period for counts without any prediction (8.3-i, step 1) are logged too. The log is
  only ever appended to;
- a test step scored on Modal logs its launch before the test period is read, and its outcome
  (done, or failed with the error) after; while a launch has no outcome, no other launch of the
  category is allowed, and the launch is resumed from the scores it kept instead of being read
  again.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path

import numpy as np

from gvcr.config import config_hash
from gvcr.m2.download import REPO, REVISION
from gvcr.m2.harness import HeldoutAccessError, ScoreFn, cases, evaluate, load_dataset
from gvcr.provenance import current_git, provenance, write_result

ROLES = ("reference", "final", "without_term", "reference_line")
RUNGS = ("popularity", "covisit", "sasrec", "two_tower", "generative")  # the ladder, 8.4
REFERENCE_LINE = "text_neighbours"  # the untrained list of 8.10: a line under a table, no rung
WITH_A_TERM = ("sasrec", "two_tower", "generative")  # the rungs whose score may add a term
# Kind 1 of 8.3-i: the reference-size configurations read against a published number (8.5).
REFERENCE_ALLOWED = {("Video_Games", "sasrec"), ("Video_Games", "generative")}
# 8.3-i as added on 2026-12-07: where the final step also reads the lists without their term and
# the untrained reference line. Video_Games' test period stays closed to both (8.10, 8.11-f).
EXTRA_READS = {"Home_and_Kitchen"}


def extra_reads_allowed(cfg: dict) -> bool:
    """Whether the configured category's final step makes the reads beyond a rung's reported
    list (8.3-i): on the categories of EXTRA_READS, and in a smoke run, whose stand-in has no
    test period of its own (its "test period" lies inside the real training period,
    gvcr.m2.smoke) and whose numbers are never reported, so that the whole step can be run end
    to end before the one real launch."""
    return cfg["data"]["category"] in EXTRA_READS or bool(cfg.get("smoke"))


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


def _evaluations(cfg: dict) -> tuple[list[dict], list[dict]]:
    """Test evaluations in the log: those no void record names, and the voided ones."""
    entries = read_log(cfg)
    voided = {e["voids"] for e in entries if e["kind"] == "void"}
    tests = [e for e in entries if e["kind"] == "test_evaluation"]
    return [e for e in tests if e["id"] not in voided], [e for e in tests if e["id"] in voided]


def standing_evaluations(cfg: dict) -> list[dict]:
    return _evaluations(cfg)[0]


def check_allowed(cfg: dict, rung: str, role: str, key: str) -> None:
    """Refuse an evaluation the protocol or the log does not allow."""
    category = cfg["data"]["category"]
    if rung not in (*RUNGS, REFERENCE_LINE):
        raise ValueError(f"rung must be one of {RUNGS}, or {REFERENCE_LINE!r} as a reference line")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if (rung == REFERENCE_LINE) != (role == "reference_line"):
        raise ValueError(
            f"{REFERENCE_LINE!r} is evaluated as a reference line, and no rung of the ladder is"
        )
    if role == "without_term" and rung not in WITH_A_TERM:
        raise ValueError(f"only a trained rung has a list without its term: one of {WITH_A_TERM}")
    if role in ("without_term", "reference_line") and not extra_reads_allowed(cfg):
        raise HeldoutAccessError(
            f"no {role} evaluation on {category}: 8.3-i allows these reads of the test period "
            f"only on {sorted(EXTRA_READS)}"
        )
    if role == "reference" and (category, rung) not in REFERENCE_ALLOWED:
        raise HeldoutAccessError(
            f"no reference-size evaluation of {rung} on {category}: 8.3-i allows one only to "
            "read the pipeline against a published number (SASRec and the generative model on "
            "Video_Games)"
        )
    standing, voided = _evaluations(cfg)
    for e in standing:
        if e["category"] != category or e["rung"] != rung:
            continue
        if e["config_hash"] == key:
            raise HeldoutAccessError(
                f"{rung} configuration {key} was evaluated on the test period ({e['id']}); a "
                "second evaluation needs that result voided first, for a fault (8.3-i)"
            )
        if e["role"] == role:
            raise HeldoutAccessError(
                f"{rung} has its {role} test evaluation on {category} ({e['id']}); a "
                "configuration changed after it gets no second one (8.3-i)"
            )
    commit = current_git(cfg)["commit"]
    for e in voided:
        same = (e["category"], e["rung"], e["config_hash"]) == (category, rung, key)
        if same and e["commit"] == commit:
            raise HeldoutAccessError(
                f"{e['id']} was voided for a fault, but the code is still at its commit "
                f"{commit}: evaluate again once the fix is committed (8.3-i)"
            )


def _plain(value):
    """A configuration as the log holds it: through JSON, so that one read back compares."""
    return json.loads(json.dumps(value, default=str))


def check_same_models(cfg: dict, rung: str, role: str, config: dict) -> None:
    """A rung's reported list ("final") and its list without the term ("without_term") are of
    the same models: against the other's standing evaluation, the configuration differs in
    nothing but what is added to the scores ("scoring"). And a list without its term is logged
    as one: with a single thing added, at a weight of 0."""
    if role not in ("final", "without_term"):
        return
    added = config.get("scoring") or {}
    if role == "without_term" and (
        len(added) != 1 or next(iter(added.values())).get("beta") != 0.0
    ):
        raise ValueError("a list without its term names what is left out, at a weight of 0")
    other = "without_term" if role == "final" else "final"
    mine = _plain({k: v for k, v in config.items() if k != "scoring"})
    category = cfg["data"]["category"]
    for e in standing_evaluations(cfg):
        if (e["category"], e["rung"], e["role"]) != (category, rung, other):
            continue
        if {k: v for k, v in e["config"].items() if k != "scoring"} != mine:
            raise HeldoutAccessError(
                f"{rung}'s {role} list is not of the models of its {other} evaluation "
                f"({e['id']}): one configuration of a rung is tested (8.3-i)"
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


def begin_test(
    cfg: dict,
    rung: str,
    role: str,
    config: dict,
    allow_heldout: bool = False,
    extra: dict | None = None,
) -> str:
    """The guards of one test evaluation, before any test-period row is read: the flag, `extra`
    keys that would overwrite the record, a clean commit, and the protocol and the log
    (`check_allowed`). Returns the configuration's key in the log."""
    if not allow_heldout:
        raise HeldoutAccessError(
            "the test period is evaluated only with allow_heldout=True, for a configuration "
            "fixed in advance or frozen on validation (8.3-i)"
        )
    reserved = {"kind", "id", "category", "rung", "role", "config_hash", "config", "metrics"}
    reserved |= {"seeds", "metrics_per_seed", "commit", "dirty", "smoke", "result_file"}
    clash = sorted(set(extra or {}) & reserved)
    if clash:
        raise ValueError(f"extra may not set {clash}")
    git = current_git(cfg)
    if git["dirty"] and not cfg.get("smoke"):
        raise HeldoutAccessError("commit the code and configuration before a test evaluation")
    key = config_hash(rung, config)
    check_allowed(cfg, rung, role, key)
    check_same_models(cfg, rung, role, config)
    return key


def record_test(
    cfg: dict,
    rung: str,
    role: str,
    config: dict,
    key: str,
    per_seed: dict[str, dict],
    hardware: dict,
    extra: dict | None = None,
) -> dict:
    """Write one test evaluation's result file and append it to the log, from its metrics per
    seed (after `begin_test` and the scoring)."""
    when = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
    category = cfg["data"]["category"]
    evaluation_id = f"{category}-{rung}-{role}-{key}-{when}"
    result = {
        "experiment": "m2_test",
        "rung": rung,
        "role": role,
        "period": "test",
        "category": category,
        "config_hash": key,
        "config": config,
        "dataset": {"repo": REPO, "revision": REVISION},
        "hardware": hardware,
        "seeds": list(per_seed),
        "metrics": _mean_and_spread(per_seed),
        "metrics_per_seed": per_seed,
        **(extra or {}),
        **provenance(cfg, seed=None),
    }
    path = write_result(
        Path(cfg["paths"]["results_dir"]) / "test" / f"{evaluation_id}.json", result
    )
    entry = {
        "kind": "test_evaluation",
        "id": evaluation_id,
        "category": category,
        "rung": rung,
        "role": role,
        "config_hash": key,
        "config": config,
        "result_file": str(path),
        "metrics": result["metrics"],
        **(extra or {}),
        **{k: result[k] for k in ("commit", "dirty", "written_at", "config_source", "smoke")},
    }
    _append(cfg, entry)
    print(f"logged to {log_path(cfg)}; add to WORKLOG.md: {json.dumps(entry, default=str)}")
    return result


def evaluate_test(
    cfg: dict,
    rung: str,
    role: str,
    config: dict,
    score_fns: dict[str, ScoreFn],
    allow_heldout: bool = False,
    device: str = "cpu",
    extra: dict | None = None,
    chunk: int | None = None,
) -> dict:
    """Evaluate one configuration of a rung on the test period, every seed together (`score_fns`
    maps a seed, or "-" for a rung without seeds, to its scoring function). `extra` goes into the
    result and the log entry as it is (for example the checkpoints a rung was scored from).
    `chunk`: cases scored at once, if not [eval] case_chunk (it changes memory, not numbers)."""
    key = begin_test(cfg, rung, role, config, allow_heldout, extra)
    ev = cfg["eval"]
    ks, cap = [int(k) for k in ev["ks"]], int(ev["history_cap"])
    chunk = int(chunk or ev["case_chunk"])
    ds = load_dataset(cfg, allow_heldout=True)
    cs = cases(ds, "test", cap)
    per_seed = {str(s): evaluate(fn, ds, cs, ks, chunk, device) for s, fn in score_fns.items()}
    hardware = {"device": device, "machine": platform.machine() + " " + platform.system()}
    return record_test(cfg, rung, role, config, key, per_seed, hardware, extra)


def log_test_launch(cfg: dict, plan: dict, launch_id: str, scoring: dict | None = None) -> None:
    """Record that a test step scored elsewhere (on Modal) is about to read the test period, before
    it does: if its scores never come back to be recorded, the log still shows the read. Its
    outcome is logged by `log_test_outcome`. `scoring`: what each section's reported list adds to
    its model's scores (gvcr.m2.runs.planned_scoring), for the sections that add something."""
    entry = {"kind": "test_launch", "launch_id": launch_id, "category": cfg["data"]["category"],
             "plan": plan, **({"scoring": scoring} if scoring else {})}  # fmt: skip
    _append(cfg, {**entry, **provenance(cfg, seed=None)})


def log_test_call(cfg: dict, launch_id: str, call_id: str) -> None:
    """The Modal call that scores a launch, to wait for it again if the caller stopped."""
    entry = {"kind": "test_call", "launch_id": launch_id, "call_id": call_id,
             "category": cfg["data"]["category"]}  # fmt: skip
    _append(cfg, {**entry, **provenance(cfg, seed=None)})


def log_test_outcome(cfg: dict, launch_id: str, outcome: str, detail: str = "") -> None:
    """A launch's outcome: "done" (every rung of its plan recorded) or "failed" (the scoring
    raised; `detail` names the error, for example a checkpoint refused before any read)."""
    if outcome not in ("done", "failed"):
        raise ValueError("outcome is done or failed")
    entry = {"kind": "test_outcome", "launch_id": launch_id, "outcome": outcome,
             "detail": detail, "category": cfg["data"]["category"]}  # fmt: skip
    _append(cfg, {**entry, **provenance(cfg, seed=None)})


def pending_launches(cfg: dict) -> list[dict]:
    """The configured category's launches with no outcome logged."""
    entries = read_log(cfg)
    ended = {e["launch_id"] for e in entries if e["kind"] == "test_outcome"}
    category = cfg["data"]["category"]
    return [e for e in entries if e["kind"] == "test_launch" and e["category"] == category
            and e["launch_id"] not in ended]  # fmt: skip


def log_count_read(cfg: dict, what: str) -> None:
    """Record a read of the test period for counts without any prediction (8.3-i, step 1)."""
    entry = {"kind": "test_period_counts", "category": cfg["data"]["category"], "what": what}
    _append(cfg, {**entry, **provenance(cfg, seed=None)})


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
