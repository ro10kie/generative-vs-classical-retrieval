"""Milestone 2's tables, built from result files (never typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


def specgr_table(record: dict) -> pl.DataFrame:
    """The data counts next to SpecGR's Table A2 and its item order (results/m2/dataset/)."""
    return pl.DataFrame(
        [{"count": name, **{k: str(v) for k, v in row.items()}} for name, row in
         record["specgr_comparison"].items()]
    )  # fmt: skip


def dataset_record(cfg: dict) -> dict:
    """The configured category's data record (scripts/m2_prepare.py)."""
    results = Path(cfg["paths"]["results_dir"])
    return json.loads((results / "dataset" / f"{cfg['data']['category']}.json").read_text())


def site_table(record: dict) -> pl.DataFrame:
    """The files' counts next to the dataset site's 5-core table (gvcr.m2.data.site_comparison);
    empty for the smoke stand-in, which has no site counts."""
    site = record["conversion"].get("site_comparison") or {}
    return pl.DataFrame(
        [{"count": name, "ours": row["count"], "site_k": row["site_k"], "matches": row["matches"]}
         for name, row in site.items()]
    )  # fmt: skip


def case_count_table(record: dict) -> pl.DataFrame:
    """Rows, cases and the counts of 8.3-b and 8.3-g per period."""
    return pl.DataFrame(
        [{"period": period, **block} for period, block in record["case_counts"]["periods"].items()],
        strict=False,
    )


def item_text_table(record: dict) -> pl.DataFrame:
    text = record["item_text"]
    return pl.DataFrame(
        [{"items": group, **text[group]} for group in
         ("all_items", "items_with_training_row", "items_without_training_row")]
    )  # fmt: skip


def _load(results_dir: Path, split: str, rung: str) -> list[dict]:
    files = sorted((Path(results_dir) / split).glob(f"{rung}-*.json"))
    rows = [json.loads(f.read_text()) for f in files]
    return [r for r in rows if not (r.get("dirty") or r.get("smoke"))]


def valid_table(
    results_dir: Path,
    rung: str,
    keys: tuple[str, ...] = (),
    category: str | None = None,
    on_tenth: bool = False,
) -> pl.DataFrame:
    """Validation results of a rung, one row per result file (clean commits only), best
    validation NDCG@10 first. `keys`: configuration keys of the rung's section to show;
    `category`: that category's records only; `on_tenth`: the records a grid scored on the
    fixed tenth (8.9-e) instead of those scored on all validation cases."""
    rows = []
    for r in _load(results_dir, "valid", rung):
        if category is not None and r.get("category") != category:
            continue
        if (r.get("cases_scored") == "tenth") != on_tenth:
            continue
        section = r["config"].get(rung, {})
        m = r["metrics"]
        row = {"config": r["config_hash"], "seed": r.get("seed")}
        row |= {k: section.get(k) for k in keys}
        row |= {
            "ndcg@10": m["all"]["ndcg@10"],
            "recall@10": m["all"]["recall@10"],
            "recall@50": m["all"]["recall@50"],
            "ndcg@50": m["all"]["ndcg@50"],
            "recall@50_seen": m["seen"]["recall@50"],
            "ndcg@50_seen": m["seen"]["ndcg@50"],
            "recall@50_unseen": m["unseen"]["recall@50"],
        }
        if "best_epoch" in r:
            row |= {
                "best_epoch": r["best_epoch"],
                "epochs": r["epochs"],
                "seconds": r.get("seconds_this_run"),
            }
        if "best_step" in r:
            row |= {
                "best_step": r["best_step"],
                "steps": r["steps"],
                "seconds": r.get("seconds_this_run"),
            }
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, strict=False).sort("ndcg@10", descending=True)


def slices_table(record: dict | Path) -> pl.DataFrame:
    """The error analysis of one run (8.3-e): Recall@50 and NDCG@10 by slice. `record` is a
    result file, its path, or the dict that gvcr.m2.runs.sasrec_slices returns."""
    if isinstance(record, Path | str):
        record = json.loads(Path(record).read_text())
    rows = []
    for name, groups in record["slices"].items():
        for label, m in groups.items():
            rows.append(
                {
                    "slice": name,
                    "group": label,
                    "share": m["share"],
                    "cases": m["cases"],
                    "recall@10": m.get("recall@10"),
                    "ndcg@10": m.get("ndcg@10"),
                    "recall@50": m.get("recall@50"),
                    "ndcg@50": m.get("ndcg@50"),
                }
            )
    return pl.DataFrame(rows, strict=False)


def code_depth_table(record: dict | Path) -> pl.DataFrame:
    """The generative retriever's error analysis (gvcr.m2.runs.genret_slices): per group of
    cases, the shares by how many of the target's leading codes the list reaches, and by the
    rank the model gives the target's first code before decoding."""
    if isinstance(record, Path | str):
        record = json.loads(Path(record).read_text())
    rows = []
    for name, prefix in (("code_depth", "depth "), ("first_code_rank", "rank ")):
        for group, shares in record[name].items():
            if group == "positions":
                continue
            rows.append({"table": name, "group": group, "cases": shares["cases"]}
                        | {prefix + k: v for k, v in shares.items() if k != "cases"})  # fmt: skip
    return pl.DataFrame(rows, strict=False)


GROUPS = ("all", "seen", "unseen")


def _fmt(values: list[float], digits: int = 4) -> str:
    """One value, or the mean and standard deviation over seeds, to `digits` decimals."""
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    arr = np.array(values)
    return f"{arr.mean():.{digits}f} ± {arr.std(ddof=1):.{digits}f}"


def _row(rung: str, label: str, config: str, per_seed: list[dict], unseen_share: float,
         digits: int = 4) -> dict:  # fmt: skip
    """Every metric over all cases; on seen and unseen cases, those at the largest K only, to
    keep the table readable."""
    row = {"rung": rung, "configuration": label, "config": config, "seeds": len(per_seed)}
    names = [k for k in per_seed[0]["all"] if k != "cases"]
    top_k = max(int(k.split("@")[1]) for k in names)
    for group in GROUPS:
        for name in names:
            if group != "all" and int(name.split("@")[1]) != top_k:
                continue
            key = name if group == "all" else f"{name} {group}"
            row[key] = _fmt([m[group][name] for m in per_seed], digits)
    row["unseen share"] = f"{unseen_share:.3f}"
    return row


def _reported_lists(cfg: dict, section: str, found: list[dict]) -> list[tuple[str, list[dict]]]:
    """A trained section's validation rows, from its seeds' validation records `found`: its
    list as it is reported and, when that list adds something to the model's scores
    (gvcr.m2.runs.reported_scoring, read from what its seed 0 chose), the same models without
    it, as the final step evaluates the two (gvcr.m2.runs.final_evaluations). Each is a label
    and the seeds' metrics.

    - The content two-tower: its records' metrics are at its β; "content_alone" is the other.
    - SASRec and the decoder: the lists are in the seeds' records with the window's term
      (results/window/): the list with the term, and without it the run's own, or for a
      decoder whose seed 0 chose another beam width that width's list."""
    from gvcr.m2.runs import _window_record_path, reported_scoring

    scoring = reported_scoring(cfg, section)
    if not scoring:
        return [("tuned", [r["metrics"] for r in found])]
    ((kind, term),) = scoring.items()
    if kind == "prior":
        final = [r["metrics"] for r in found]
        plain = [r["content_alone"]["metrics"] for r in found]
    else:
        scored = [json.loads(_window_record_path(cfg, section, int(r["seed"])).read_text())
                  for r in found]  # fmt: skip
        final = [w["metrics"] for w in scored]
        plain = [w.get("without_term", w["own"])["metrics"] for w in scored]
    if term["beta"] == 0.0:  # the reported list is the list without a term
        return [("tuned", final)]
    return [("tuned", final), ("tuned, without its term", plain)]


def valid_ladder(cfg: dict, strict: bool = False, digits: int = 4) -> pl.DataFrame:
    """The configurations frozen in the configuration file, on validation, in the ladder's order
    (8.4): popularity, co-visitation, SASRec at the reference size and as tuned, the content
    two-tower as tuned, the generative retriever at the reference size and as tuned (mean ± std
    over seeds). A tuned section still equal to its reference size gets no row of its own.

    A trained rung whose reported list adds something to its model's scores has two rows, as in
    the test table: the list as reported, and the same models without what is added
    (`_reported_lists`). Where the final step reads the untrained text-neighbour list, it
    follows the ladder as a reference line (8.11-f).

    A configuration whose runs are not all there yet is left out, and so is one whose seeds
    were not all validated with what its seed 0 chose; with `strict`, the latter is an error,
    for a table that must be whole. `digits`: the decimals shown (a category whose values are
    small needs more than four to show a spread over seeds)."""
    from gvcr.m2 import heldout
    from gvcr.m2.runs import TEXT_NEIGHBOURS, family, rung_config

    results = Path(cfg["paths"]["results_dir"]) / "valid"
    rows, line, reference = [], None, {}
    for rung, section, label in (
        ("popularity", "popularity", "frozen"),
        ("covisit", "covisit", "frozen"),
        ("sasrec", "sasrec_reference", "reference size"),
        ("sasrec", "sasrec", "tuned"),
        ("two_tower", "content", "tuned"),
        ("generative", "genret_reference", "reference size"),
        ("generative", "genret", "tuned"),
        (TEXT_NEIGHBOURS, TEXT_NEIGHBOURS, "reference line"),
    ):
        if section == TEXT_NEIGHBOURS and not heldout.extra_reads_allowed(cfg):
            continue
        key, _ = rung_config(cfg, section)
        if label == "reference size":
            reference[rung] = key
        elif reference.get(rung) == key:
            continue
        if section in ("popularity", "covisit", TEXT_NEIGHBOURS):
            files = [results / f"{rung}-{key}.json"]
        else:
            seeds = [int(s) for s in cfg[section]["seeds"]]
            files = [results / f"{family(section)}-{key}-seed{s}.json" for s in seeds]
        found = [json.loads(f.read_text()) for f in files if f.exists()]
        found = [r for r in found if not (r.get("dirty") or r.get("smoke"))]
        if len(found) != len(files):
            continue  # a configuration whose runs are not all there yet is left out
        lists = [(label, [r["metrics"] for r in found])]
        if label == "tuned":
            try:
                lists = _reported_lists(cfg, section, found)
            except (FileNotFoundError, ValueError, RuntimeError):
                if strict:
                    raise
                continue  # not every seed was validated with what seed 0 chose
        for name, per_seed in lists:
            rows.append(_row(rung, name, key, per_seed, per_seed[0]["unseen_share"], digits))
            line = per_seed[0]["random_line"], per_seed[0]["unseen_share"]
    if line:
        rows.append(_random_row(*line, digits))
    return pl.DataFrame(rows, strict=False)


def _random_row(random_line: dict, unseen_share: float, digits: int = 4) -> dict:
    per = {g: random_line[g] for g in GROUPS}
    row = _row("random unseen items", "8.3-d", "-", [per], unseen_share, digits)
    row["seeds"] = 0
    return row


# How a test evaluation's role reads in a table, in the order of a rung's rows.
ROLE_LABELS = {
    "reference": "reference size",
    "final": "final",
    "without_term": "final, without its term",
    "reference_line": "reference line",
}


def test_ladder(cfg: dict, digits: int = 4) -> pl.DataFrame:
    """The configured category's standing test-period evaluations, as the held-out log lists
    them (voided ones left out), with the random line. A configuration is named by its
    validation hash, as in the validation table: the log keys the content two-tower and the
    generative retriever by a hash computed under their rung's name (`config_hash`). A rung
    whose reported list adds a term to its model's scores has two rows, the list as reported and
    the same models without the term (for the content two-tower: on content alone); the
    untrained text-neighbour list follows the ladder as a reference line (8.3-i, 8.11-f)."""
    from gvcr.m2.heldout import standing_evaluations

    rows, line = [], None
    category = cfg["data"]["category"]
    for entry in standing_evaluations(cfg):
        if entry["category"] != category:
            continue
        r = json.loads(Path(entry["result_file"]).read_text())
        per_seed = list(r["metrics_per_seed"].values())
        key = r.get("valid_config_hash", r["config_hash"])
        share = r["metrics"]["unseen_share"]
        rows.append(_row(r["rung"], ROLE_LABELS[r["role"]], key, per_seed, share, digits))
        line = r["metrics"]["random_line"], r["metrics"]["unseen_share"]
    order = {"popularity": 0, "covisit": 1, "sasrec": 2, "two_tower": 3, "generative": 4}
    labels = list(ROLE_LABELS.values())
    rows.sort(key=lambda row: (order.get(row["rung"], 9), labels.index(row["configuration"])))
    if line:
        rows.append(_random_row(*line, digits))
    return pl.DataFrame(rows, strict=False)


def m2_tables(cfg: dict) -> dict[str, pl.DataFrame]:
    """The README's milestone 2 tables, by README block name."""
    results = Path(cfg["paths"]["results_dir"])
    category = cfg["data"]["category"]
    record = json.loads((results / "dataset" / f"{category}.json").read_text())
    return {
        "m2-data": specgr_table(record),
        "m2-valid": valid_ladder(cfg),
        "m2-test": test_ladder(cfg),
    }


def m2_home_tables(cfg: dict) -> dict[str, pl.DataFrame]:
    """The README's Home_and_Kitchen tables (docs/design.md, 8.9), by README block name: the
    counts against the site's table, the ladder on validation, and its test evaluations. The
    ladder must be whole (`strict`), and is shown to five decimals: on a catalogue of 764K items
    the values are of the order of .005 and a spread over seeds of .00003."""
    return {
        "m2-home-data": site_table(dataset_record(cfg)),
        "m2-home-valid": valid_ladder(cfg, strict=True, digits=5),
        "m2-home-test": test_ladder(cfg, digits=5),
    }
