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
    row = _row("random unseen items", "expected value", "-", [per], unseen_share, digits)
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
    """Milestone 2's tables of Video_Games, by block name in docs/results.md."""
    results = Path(cfg["paths"]["results_dir"])
    category = cfg["data"]["category"]
    record = json.loads((results / "dataset" / f"{category}.json").read_text())
    return {
        "m2-data": specgr_table(record),
        "m2-valid": valid_ladder(cfg),
        "m2-test": test_ladder(cfg),
        "m2-ablations": ablation_table(cfg),
    }


def m2_checkpoint4_tables(home: dict) -> dict[str, pl.DataFrame]:
    """The timing campaign's tables of Home_and_Kitchen (docs/design.md, 8.12): the
    optimisation's steps, the campaign's paths and their cost, the CPU configurations, and the
    checks of identical lists, from the campaign's newest pair of records."""
    results = Path(home["paths"]["results_dir"])
    category = home["data"]["category"]
    return {
        "m2-steps": steps_table(results),
        "m2-latency": latency_table(results, category),
        "m2-ann": ann_table(results, category),
        "m2-identity": identity_table(results, category),
    }


def m2_home_tables(cfg: dict) -> dict[str, pl.DataFrame]:
    """Home_and_Kitchen's tables (docs/design.md, 8.9), by block name in docs/results.md: the
    counts against the site's table, the ladder on validation, and its test evaluations. The
    ladder must be whole (`strict`), and is shown to five decimals: on a catalogue of 764K items
    the values are of the order of .005 and a spread over seeds of .00003."""
    return {
        "m2-home-data": site_table(dataset_record(cfg)),
        "m2-home-valid": valid_ladder(cfg, strict=True, digits=5),
        "m2-home-test": test_ladder(cfg, digits=5),
    }


# --- Checkpoint 4 (docs/design.md, 8.12) ------------------------------------------------------

ABLATION_LABELS = {None: "residual k-means (frozen)", "rqvae": "RQ-VAE (SpecGR's settings)",
                   "rqvae_restart": "RQ-VAE, unused codes restarted (control)",
                   "image": "text and image vectors, residual k-means"}  # fmt: skip


def ablation_table(cfg: dict, digits: int = 4) -> pl.DataFrame:
    """The tokenizer ablations on validation (8.12-f, 8.12-g): Video_Games' frozen generative
    configuration and its rows of `[ablations.genret]`, each over its seeds (mean ± sd), with
    the codes' statistics: codes used at each level, the share of the validation catalogue's
    items alone with their first codes, the largest group, and the mean squared error of a
    vector rebuilt from its codes (for residual k-means from `kmeans_reconstruction`'s record,
    for the RQ-VAE from its run). A row whose seeds are not all recorded is left out."""
    from gvcr.m2.runs import rung_config

    results = Path(cfg["paths"]["results_dir"])
    rows = []
    for name in (None, *cfg.get("ablations", {}).get("genret", {})):
        over = cfg["ablations"]["genret"][name][0] if name else {}
        c = {**cfg, "genret": {**cfg["genret"], **over}}  # the row on top of [genret]
        key = rung_config(c, "genret")[0]
        seeds = [int(s) for s in c["genret"]["seeds"]]
        recs = [results / "valid" / f"genret-{key}-seed{s}.json" for s in seeds]
        recs = [json.loads(p.read_text()) for p in recs if p.exists()]
        recs = [r for r in recs if not (r.get("dirty") or r.get("smoke"))]
        if len(recs) < len(seeds):
            continue
        per_seed = [r["metrics"] for r in recs]
        row = _row("generative", ABLATION_LABELS.get(name, name), key, per_seed,
                   per_seed[0]["unseen_share"], digits)  # fmt: skip
        stats = []
        for s, r in zip(seeds, recs, strict=True):
            st = dict(r["tokenizer"])
            extra = results / "codes" / f"{c['data']['category']}-{key}-seed{s}-reconstruction.json"
            if "reconstruction_error" not in st and extra.exists():
                st["reconstruction_error"] = json.loads(extra.read_text())["codes"][
                    "reconstruction_error"
                ]
            stats.append(st)
        row["codes used a level"] = " / ".join(
            _fmt([st["codes_used_per_level"][lv] for st in stats], 0)
            for lv in range(len(stats[0]["codes_used_per_level"])))  # fmt: skip
        row["alone with their codes"] = _fmt(
            [1 - st["items_sharing_a_prefix"] / st["items"] for st in stats], 3)  # fmt: skip
        row["largest group"] = _fmt([st["largest_group"] for st in stats], 0)
        errors = [st.get("reconstruction_error") for st in stats]
        row["rebuilt vector's error"] = (
            _fmt([e * 1e5 for e in errors], 2) + " e-5" if None not in errors else "-"
        )
        rows.append(row)
    return pl.DataFrame(rows, strict=False)


# Which step of 8.12-e each comparison record measured, by the commit it ran from.
STEPS = {"686f460": "1: first position on one row (TF32 check only)",
         "da35cf6": "1-2: and the self-attention computed directly",
         "723a898": "1-3: and the CUDA graph (its float32 check void: a graph recorded under "
                    "TF32 replayed TF32 products; fixed in 45093e2)",
         "6db41a5": "1-3: the CUDA graph recorded for each precision"}  # fmt: skip


def steps_table(results_dir: Path) -> pl.DataFrame:
    """The optimisation's steps (8.12-e): each comparison record of rung 2 against rung 1 on an
    H100, by the commit it measured, at each beam width and batch size: both medians, the
    speed-up, and how many lists differ under TF32 and under float32 products."""
    rows = []
    for path in sorted((Path(results_dir) / "latency").glob("compare-*.json")):
        r = json.loads(path.read_text())
        if r.get("dirty") or r.get("smoke"):
            continue
        timed = {(x["beams"], x["batch"], x["rung"]): x for x in r["rows"]}
        for (beams, batch, rung), x in sorted(timed.items()):
            if rung != 1:
                continue
            y = timed[(beams, batch, 2)]
            ident = {}
            for k, v in r["identity"].items():
                parts = k.split()
                if parts[-1] == str(beams) and not k.startswith("graph"):
                    # the first comparison checked under TF32 only, with the beam width as key
                    ident[parts[0] if len(parts) > 1 else "high"] = v["cases_differing"]
            rows.append({
                "commit": r["commit"], "step": STEPS.get(r["commit"], "-"), "beams": beams,
                "batch": batch,
                "rung 1 ms": f"{x['median_ms']:.2f}", "rung 2 ms": f"{y['median_ms']:.2f}",
                "speed-up": f"{x['median_ms'] / y['median_ms']:.2f}",
                "differ, TF32": str(ident.get("high", "-")),
                "differ, float32": str(ident.get("highest", "-")),
                "cases": str(next(iter(r["identity"].values()))["cases"]),
            })  # fmt: skip
    return pl.DataFrame(rows, strict=False)


RUNG_LABELS = {0: "beam search, no cache (0)", 1: "beam search, checkpoint 2 (1)",
               2: "beam search, changes 1-2 (2)", "graph": "beam search, CUDA graph (2)",
               "half": "beam search, CUDA graph, bfloat16"}  # fmt: skip


def _prices(record: dict) -> dict:
    """Dollars an hour: the container (its GPU, cores and memory) and its cores and memory
    alone, at the prices the record names and the day they were read (8.12-c)."""
    p, lat = record["prices"], record["latency"]
    gpu = {"H100": p["h100"], "L4": p["l4"]}.get(record["gpu_requested"].rstrip("!"), 0.0)
    cpu = float(lat["cores"]) * p["core"] + float(lat["memory_gib"]) * p["gib"]
    return {"container": (gpu + cpu) * 3600, "cores": cpu * 3600, "read": p["read"]}


def _path_label(row: dict) -> str:
    if row["path"] == "decoder":
        what = {"own": "50 beams", "reported": f"{row['beams']} beams + term",
                "published": f"{row['beams']} beams (published setting)"}[row["list"]]  # fmt: skip
        return f"{RUNG_LABELS.get(row['rung'], row['rung'])}, {what}"
    if row["path"] == "exact":
        return "two-tower, exact on the GPU"
    threads = "1 thread" if row["threads"] == 1 else "all cores"
    what = {"ip": f"inner-product index ef {row.get('ef')} (given up)",
            "l2": f"index of one length, ef {row.get('ef')}",
            "rerank": f"top {row.get('static')} by prior + cosine top {row.get('kprime')}, "
                      "re-ranked",
            "exact": "exact, no index"}[row["method"]]  # fmt: skip
    return f"two-tower on the CPU, {what}, {threads}"


def campaign_records(results_dir: Path, category: str = "Home_and_Kitchen") -> list[dict]:
    """The campaign's newest pair of records: the last full grid, and the last headline run
    written after it (which timed the CPU configuration that grid chose). Earlier runs stay in
    the folder as they are; the tables and figures read this pair."""
    from gvcr.m2.latency import records

    found = records(results_dir, category)
    grids = [r for r in found if not r["headline"]]
    if not grids:
        return []
    grid = grids[-1]
    heads = [r for r in found if r["headline"] and r["written_at"] >= grid["written_at"]]
    return [grid, *heads[-1:]]


def campaign_runs(results_dir: Path, category: str = "Home_and_Kitchen") -> list[list[dict]]:
    """Every run of the campaign, oldest first: a full grid and the headline records written
    after it and before the next grid. A grid launched again starts a run of its own."""
    from gvcr.m2.latency import records

    runs: list[list[dict]] = []
    for r in records(results_dir, category):
        if not r["headline"]:
            runs.append([r])
        elif runs:
            runs[-1].append(r)
    return runs


def _row_key(row: dict) -> tuple:
    keys = ("path", "rung", "list", "beams", "method", "ef", "static", "kprime", "threads")
    return tuple(str(row.get(k)) for k in keys)


def _cpu_text(machine: dict) -> str:
    cpu = machine.get("cpu")
    if cpu:
        return (f"{cpu['vendor']} family {cpu['family']} model {cpu['model_number']}, "
                f"flags {' '.join(cpu['flags'])}")  # fmt: skip
    return f"model {machine.get('cpu_model')}, flags {' '.join(machine.get('cpu_flags', []))}"


def _leaves(obj, prefix: str = "") -> dict[str, float]:
    """The numbers of a nested record, by path, skipping the examples it shows."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k != "shown":
                out |= _leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, int | float) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def _batch_order(n) -> tuple:
    # "largest" (the headline's largest batch that fits) sorts after every number
    return (isinstance(n, str), n if isinstance(n, int) else 0)


def compare_runs(first: dict, rerun: dict, band: float = 0.015) -> dict:
    """Two records of the campaign on the same GPU, side by side: each path's cases a second at
    its largest batch and at its best, a request alone, the CPU rows, the cost row, the index
    configurations' shares of the exact lists, and which of the checks both recorded are equal.
    A ratio is the rerun's cases a second over the first run's; `band` names the rows that
    moved by more than that share at their largest batch. Rows are paired by path and batch
    asked; a headline row asked for "largest" is paired only where both resolved it to the same
    size."""

    def by_key(rec):
        out: dict[tuple, dict] = {}
        for r in rec["rows"]:
            if r["fits"]:
                out.setdefault(_row_key(r), {})[r["batch_asked"]] = r
        return out

    a, b = by_key(first), by_key(rerun)
    largest, alone, cpu_rows, gpu_rows = [], [], [], []
    for key in sorted(set(a) & set(b)):
        ra, rb = a[key], b[key]
        row = next(iter(ra.values()))
        label = _path_label(row)
        common = sorted((n for n in set(ra) & set(rb) if ra[n]["batch"] == rb[n]["batch"]),
                        key=_batch_order)  # fmt: skip
        if not common:
            continue
        ratios = [(rb[n]["batch"], rb[n]["cases_per_s"] / ra[n]["cases_per_s"]) for n in common]
        if row["path"] == "ann":
            cpu_rows += [{"label": label, "batch": n, "ratio": q} for n, q in ratios]
        else:
            fa = max(ra.values(), key=lambda r: r["cases_per_s"])
            fb = max(rb.values(), key=lambda r: r["cases_per_s"])
            largest.append({"label": label, "batch": ratios[-1][0], "ratio": ratios[-1][1],
                            "best_ratio": fb["cases_per_s"] / fa["cases_per_s"],
                            "best": (fa["cases_per_s"], fa["batch"], fb["cases_per_s"],
                                     fb["batch"])})  # fmt: skip
            gpu_rows += [q for _, q in ratios]
        if 1 in ra and 1 in rb:
            alone.append({"label": label, "rung": row.get("rung"), "path": row["path"],
                          "ms": (ra[1]["median_ms"], rb[1]["median_ms"])})  # fmt: skip
    ca, cb = first["checks"].get("ann", {}), rerun["checks"].get("ann", {})
    shares = {k: (ca["configs"][k]["share_of_exact"], cb["configs"][k]["share_of_exact"],
                  ca["configs"][k]["all"]["recall@50"], cb["configs"][k]["all"]["recall@50"])
              for k in ca.get("configs", {}) if k in cb.get("configs", {})}  # fmt: skip

    def cost_row(rec, checks):
        chosen = checks.get("chosen")
        if not chosen:
            return None
        rows = [r for r in rec["rows"] if r["fits"] and r["path"] == "ann"
                and r["threads"] == "all" and ann_key_of(r) == chosen["key"]]  # fmt: skip
        top = max(rows, key=lambda r: r["cases_per_s"]) if rows else None
        return (chosen["key"], chosen["cases_per_s"], top and top["batch"])

    def checked(rec):  # the decoder's checks and exact scoring's metrics, not the indexes'
        c = {k: v for k, v in rec["checks"].items() if k != "ann"}
        return _leaves(c | {"exact": rec["checks"].get("ann", {}).get("exact", {})})

    la, lb = checked(first), checked(rerun)
    both = sorted(set(la) & set(lb))
    return {
        "gpu": rerun["machine"].get("gpu"),
        "launches": (first["launch_id"], rerun["launch_id"]),
        "commits": (first["commit"], rerun["commit"]),
        "minutes": (first["seconds"] / 60, rerun["seconds"] / 60),
        "cpu": (_cpu_text(first["machine"]), _cpu_text(rerun["machine"])),
        "largest": largest, "alone": alone, "cpu_rows": cpu_rows, "gpu_rows": gpu_rows,
        "outside_band": [e for e in largest if abs(e["ratio"] - 1) > band], "band": band,
        "cost_row": (cost_row(first, ca), cost_row(rerun, cb)),
        "shares": shares,
        "checks_compared": len(both),
        "checks_differing": [k for k in both if la[k] != lb[k] and not (la[k] != la[k] and lb[k] != lb[k])],  # NaN in both is equal
        "checks_only": (sorted(set(la) - set(lb)), sorted(set(lb) - set(la))),
    }  # fmt: skip


def ann_key_of(row: dict) -> str:
    from gvcr.m2.latency import ann_key

    return ann_key(row)


def _range(xs: list[float]) -> str:
    return f"{min(xs):.3f} to {max(xs):.3f}" if xs else "-"


def _comparison_lines(c: dict) -> list[str]:
    out = [(f"== {c['gpu']}: launch {c['launches'][0]} ({c['commits'][0]}, "
            f"{c['minutes'][0]:.0f} min) against {c['launches'][1]} ({c['commits'][1]}, "
            f"{c['minutes'][1]:.0f} min)"),
           f"CPU, first run: {c['cpu'][0]}", f"CPU, rerun:     {c['cpu'][1]}",
           (f"GPU rows (decoder, exact), rerun over first run, cases a second at the largest "
            f"batch both ran: {_range([e['ratio'] for e in c['largest']])}; at each row's best "
            f"batch: {_range([e['best_ratio'] for e in c['largest']])}; at every batch both "
            f"ran: {_range(c['gpu_rows'])}"),
           f"  outside {c['band']:.1%} at the largest batch:"]  # fmt: skip
    out += [f"    {e['label']}, batch {e['batch']}: {e['ratio']:.3f}"
            for e in c["outside_band"]] or ["    none"]  # fmt: skip
    out.append("  each GPU row at its best batch, cases a second, first run -> rerun:")
    out += [f"    {e['label']}: {e['best'][0]:,.0f} (batch {e['best'][1]}) -> "
            f"{e['best'][2]:,.0f} (batch {e['best'][3]})" for e in c["largest"]]  # fmt: skip
    out.append("A request alone (batch 1), median ms, first run -> rerun:")
    out += [f"    {e['label']}: {e['ms'][0]:.2f} -> {e['ms'][1]:.2f}" for e in c["alone"]]
    ms = {(str(e["rung"]), e["label"].rsplit(", ", 1)[-1]): e["ms"]
          for e in c["alone"] if e["path"] == "decoder"}  # fmt: skip
    for what in ("50 beams", "200 beams + term"):
        r1, g = ms.get(("1", what)), ms.get(("graph", what))
        if r1 and g:
            out.append(f"  rung 1 over rung 2's CUDA graph, a request alone, {what}: first run "
                       f"{r1[0] / g[0]:.1f} times, rerun {r1[1] / g[1]:.1f}")  # fmt: skip
    cpu = c["cpu_rows"]
    faster = [e["ratio"] for e in cpu if e["ratio"] >= 1]
    slower = [e for e in cpu if e["ratio"] < 1]
    out.append(f"CPU rows (every batch): {len(cpu)}; faster {len(faster)} ({_range(faster)}), "
               f"slower {len(slower)} ({_range([e['ratio'] for e in slower])}):")  # fmt: skip
    out += [f"    {e['label']}, batch {e['batch']}: {e['ratio']:.3f}" for e in slower]
    for run, row in zip(("first run", "rerun"), c["cost_row"], strict=True):
        if row:
            out.append(f"Cost row, {run}: {row[0]}, {row[1]:,.0f} cases a second at batch {row[2]}")
    diffs = [abs(v[1] - v[0]) for v in c["shares"].values()]
    out.append(f"Index configurations, share of the exact lists and Recall@50, first run -> "
               f"rerun (largest change of share {max(diffs) if diffs else 0:.4f}):")  # fmt: skip
    out += [f"    {k}: share {v[0]:.6f} -> {v[1]:.6f}, Recall@50 {v[2]:.5f} -> {v[3]:.5f}"
            for k, v in c["shares"].items()]  # fmt: skip
    differ, (oa, ob) = c["checks_differing"], c["checks_only"]
    out.append(f"Checks of the decoder and of exact scoring (metrics and counts) recorded by both "
               f"runs: {c['checks_compared']} numbers, {len(differ)} differ"
               + (": " + ", ".join(differ[:10]) if differ else ""))  # fmt: skip
    out.append(f"  recorded by one run only: first run {len(oa)}, rerun {len(ob)}")
    return out


def run_comparison_text(results_dir: Path, category: str = "Home_and_Kitchen") -> str:
    """The last two runs of the campaign side by side, GPU by GPU, as
    `scripts/m2_latency.py runs` prints them (docs/design.md, 8.12-i). A run's last record of
    each GPU and kind is compared, as the tables keep the last; a record without a counterpart
    in the other run is named, not compared."""
    runs = campaign_runs(results_dir, category)
    if len(runs) < 2:
        return "fewer than two runs of the campaign"

    def last(run):
        return {(r["machine"].get("gpu"), r["headline"]): r for r in run}

    first, rerun = last(runs[-2]), last(runs[-1])
    out = []
    for key in sorted(set(first) | set(rerun), key=lambda k: (k[1], str(k[0]))):
        if key in first and key in rerun:
            out += _comparison_lines(compare_runs(first[key], rerun[key]))
        else:
            which, rec = ("first run", first[key]) if key in first else ("rerun", rerun[key])
            out.append(f"== {key[0]}: launch {rec['launch_id']} of the {which} has no record on "
                       f"the same GPU in the other run; not compared")  # fmt: skip
    return "\n".join(out)


def latency_table(results_dir: Path, category: str = "Home_and_Kitchen") -> pl.DataFrame:
    """Each path of each campaign record (8.12-c): a request alone (batch 1: the median and the
    99th percentile, or the slowest batch where a row has fewer than 100 batches), the cases a
    second at the best batch size, and the cost of a million requests there at the container's
    price; the ANN rows also at the price of the cores and memory alone. Medians of three
    repeats."""
    rows = []
    for rec in campaign_records(results_dir, category):
        price = _prices(rec)
        from gvcr.m2.latency import ann_key

        chosen = rec["checks"]["ann"]["chosen"]["key"]
        groups: dict = {}
        for r in rec["rows"]:
            if r["path"] == "ann" and ann_key(r) not in (chosen, "exact"):
                continue  # every configuration is in the ANN table
            groups.setdefault(_path_label(r), []).append(r)
        for label, rs in groups.items():
            fits = [r for r in rs if r["fits"]]
            one = next((r for r in fits if r["batch"] == 1), None)
            best = max(fits, key=lambda r: r["cases_per_s"]) if fits else None
            tail = ("" if one is None else f"{one.get('p99_ms', one.get('slowest_ms')):.2f}"
                    + ("" if "p99_ms" in one else " (slowest)"))  # fmt: skip
            row = {
                "GPU": rec["machine"].get("gpu", "-"), "path": label,
                "request alone, ms": "-" if one is None else f"{one['median_ms']:.2f}",
                "p99, ms": tail or "-",
                "best cases/s": "-" if best is None else f"{best['cases_per_s']:,.0f}",
                "at batch": "-" if best is None else str(best["batch"]),
                "$ per million": "-" if best is None else
                f"{price['container'] / (best['cases_per_s'] * 3600) * 1e6:.2f}",
                "$ per million, cores only": "-" if best is None or rs[0]["path"] != "ann" else
                f"{price['cores'] / (best['cases_per_s'] * 3600) * 1e6:.2f}",
                "not fitting": ", ".join(str(b) for r in rs for b in r.get("batches_not_fitting", [])) or "-",
                "prices read": price["read"],
            }  # fmt: skip
            rows.append(row)
    return pl.DataFrame(rows, strict=False)


def ann_table(results_dir: Path, category: str = "Home_and_Kitchen") -> pl.DataFrame:
    """Every CPU configuration of the full grid (8.12-d): its mean share of the exact list's 50
    items, Recall@50 and NDCG@10 of its lists against the exact lists', the best cases a second
    on all threads and a request alone on one thread; the configuration the cost comparison
    uses is marked."""
    from gvcr.m2.latency import ann_key

    rows = []
    for rec in campaign_records(results_dir, category):
        if rec["headline"]:
            continue
        ann = rec["checks"]["ann"]
        gpu = rec["machine"].get("gpu", "-")
        rows.append({"GPU": gpu, "configuration": "exact on the GPU", "share of exact": "1",
                     "recall@50": f"{ann['exact']['all']['recall@50']:.4f}",
                     "ndcg@10": f"{ann['exact']['all']['ndcg@10']:.4f}", "best cases/s": "-",
                     "request alone, 1 thread, ms": "-", "cost row": ""})  # fmt: skip
        for key, q in ann["configs"].items():
            timed = [r for r in rec["rows"] if r["path"] == "ann" and ann_key(r) == key]
            many = [r for r in timed if r["threads"] != 1 and r["fits"]]
            alone = next((r for r in timed if r["threads"] == 1), None)
            label = _path_label({"path": "ann", **q, "threads": "all"}).split(", ", 1)[1]
            rows.append({
                "GPU": gpu, "configuration": label.rsplit(", ", 1)[0],
                "share of exact": f"{q['share_of_exact']:.3f}",
                "recall@50": f"{q['all']['recall@50']:.4f}", "ndcg@10": f"{q['all']['ndcg@10']:.4f}",
                "best cases/s": f"{max(r['cases_per_s'] for r in many):,.0f}" if many else "-",
                "request alone, 1 thread, ms": f"{alone['median_ms']:.3f}" if alone else "-",
                "cost row": "yes" if key == ann["chosen"]["key"] else "",
            })  # fmt: skip
    return pl.DataFrame(rows, strict=False)


def identity_table(results_dir: Path, category: str = "Home_and_Kitchen") -> pl.DataFrame:
    """The checks of identical lists of the newest campaign (8.12-e as reworded on 2026-12-09):
    each rung's reported 50 items against rung 1's, the cases that differ in order and as a set,
    under TF32 and under float32 products; the search's own output (every beam) against rung
    1's; and rung 2 replayed from its CUDA graph against rung 2 run directly. A record made
    before the reported lists were counted shows only the search's output."""
    rows = []
    for rec in campaign_records(results_dir, category):
        gpu = rec["machine"].get("gpu", "-")
        dec, f32 = rec["checks"]["decoder"], rec["checks"].get("decoder_float32", {})
        tf_rep, f_rep = dec.get("reported", {}), f32.get("reported", {})
        for key, v in dec["identity"].items():
            rung, name = key[len("rung") :].rsplit("_", 1)
            a, b = tf_rep.get(key, {}), f_rep.get(key, {})
            w = f32.get("identity", {}).get(key, {})
            rows.append({
                "GPU": gpu, "rung against rung 1": rung, "list": name, "cases": str(v["cases"]),
                "50 items differ in order, TF32 / float32":
                    f"{a.get('differ_in_order', '-')} / {b.get('differ_in_order', '-')}",
                "as a set, TF32 / float32":
                    f"{a.get('differ_as_sets', '-')} / {b.get('differ_as_sets', '-')}",
                "every beam differs, TF32 / float32":
                    f"{v['cases_differing']} / {w.get('cases_differing', '-')}",
            })  # fmt: skip
        for name in ("own", "reported"):
            half, half32 = tf_rep.get(f"runghalf_{name}"), f_rep.get(f"runghalf_{name}", {})
            if half:
                rows.append({"GPU": gpu, "rung against rung 1": "half", "list": name,
                             "cases": str(half["cases"]),
                             "50 items differ in order, TF32 / float32":
                                 f"{half['differ_in_order']} / {half32.get('differ_in_order', '-')}",
                             "as a set, TF32 / float32":
                                 f"{half['differ_as_sets']} / {half32.get('differ_as_sets', '-')}",
                             "every beam differs, TF32 / float32": "-"})  # fmt: skip
            g, h = (
                tf_rep.get(f"graph_against_direct_{name}"),
                f_rep.get(f"graph_against_direct_{name}"),
            )
            if g:
                rows.append({"GPU": gpu, "rung against rung 1": "graph against rung 2 run directly",
                             "list": name, "cases": str(g["cases"]),
                             "50 items differ in order, TF32 / float32": "-",
                             "as a set, TF32 / float32": "-",
                             "every beam differs, TF32 / float32":
                             f"{g['cases_differing']} / {h['cases_differing'] if h else '-'}"})  # fmt: skip
    return pl.DataFrame(rows, strict=False)
