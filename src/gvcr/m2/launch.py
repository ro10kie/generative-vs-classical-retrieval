"""Launch SASRec, generative-retriever and content two-tower runs on Modal and write their result
files here, with this checkout's commit and the digest of its code at launch. Front ends:
scripts/m2_sasrec.py, scripts/m2_genret.py, scripts/m2_content.py and the notebooks.

Every (variant, seed) is its own GPU container, all in parallel. A variant is a set of overrides
of the configuration's section (sasrec..., genret... or content); the empty variant is the
section as written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from gvcr.config import load_config
from gvcr.m2.runs import (
    RECORD_CODE,
    family,
    train_content_valid,
    train_genret_valid,
    train_sasrec_valid,
    write_sasrec_valid,
)
from gvcr.provenance import code_digest, git_state


def wait_for(call):
    """The spawned call's result. A dropped connection to Modal is retried: the remote run
    keeps going, and giving up here would lose its result."""
    while True:
        try:
            return call.get()
        except modal.exception.ConnectionError as e:
            print(f"connection to Modal lost ({e}); polling again in 30 s", flush=True)
            time.sleep(30)


def clean_state() -> dict:
    """This checkout's commit, refusing uncommitted code or configuration: a run launched from a
    dirty tree would record a commit that does not hold what ran, and its record would be left
    out of every table (gvcr.m2.report)."""
    state = git_state()
    if state["dirty"]:
        raise RuntimeError("commit the code and configuration before launching runs on Modal")
    return state


def run_valid(
    config: str,
    section: str,
    variants: list[dict],
    seeds: list[int] | None = None,
    smoke: bool = False,
    gpu: str | None = None,
) -> list[Path]:
    """Train and score every variant and seed on the validation cases: on Modal GPUs, or for the
    smoke stand-in on the local CPU (numbers never reported). The runs are detached: if this
    process ends they finish on Modal, and launching them again, once `uv run modal app list`
    shows the app stopped, writes their records from the finished checkpoints (scoring all
    validation cases again; such a record's seconds_this_run is about 0). Launching again while
    they still run would train the same checkpoints twice at once."""
    jobs = []
    for variant in variants:
        cfg = load_config(config, smoke=smoke, overrides={section: variant} if variant else None)
        for seed in seeds if seeds is not None else [int(s) for s in cfg[section]["seeds"]]:
            jobs.append((variant, seed, cfg))
    paths = []
    if smoke:
        local = {"genret": train_genret_valid, "content": train_content_valid,
                 "sasrec": train_sasrec_valid}[family(section)]  # fmt: skip
        for variant, seed, cfg in jobs:
            out = local(cfg, section, seed, "cpu", Path(cfg["paths"]["data_dir"]) / "checkpoints")
            paths.append(write_sasrec_valid(cfg, section, seed, out))
        return paths

    from gvcr.m2.modal_app import app, train_content, train_genret, train_sasrec

    remote = {"genret": train_genret, "content": train_content,
              "sasrec": train_sasrec}[family(section)]  # fmt: skip

    # What the containers run is this checkout as it is now: its commit and the digest of its
    # code go into every record, however long the runs take and whatever changes meanwhile.
    state, digest = clean_state(), code_digest(*RECORD_CODE)
    with app.run(detach=True):
        calls = []
        for variant, seed, cfg in jobs:
            fn = remote.with_options(gpu=gpu or cfg[section]["gpu"])
            overrides = {"_git": state, **({section: variant} if variant else {})}
            calls.append((variant, seed, cfg, fn.spawn(config, overrides, section, seed)))
        failed = []
        for variant, seed, cfg, call in calls:
            try:
                out = wait_for(call)
            # A remote run can fail with any exception; one failure must not stop the others,
            # which leaving the app would.
            except Exception as e:  # noqa: BLE001
                failed.append(f"{json.dumps(variant)} seed {seed}: {type(e).__name__}: {e}")
                print(f"FAILED {failed[-1]}", flush=True)
                continue
            path = write_sasrec_valid(
                {**cfg, "_git": state, "_code_digest": digest}, section, seed, out
            )
            m = out["metrics"]["all"]
            best = out.get("best_epoch", out.get("best_step"))
            last = out.get("epochs", out.get("steps"))
            print(
                f"{json.dumps(variant)} seed {seed}: best {best} of {last}, "
                f"ndcg@10 {m['ndcg@10']:.4f} recall@50 {m['recall@50']:.4f} -> {path}",
                flush=True,
            )
            paths.append(path)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(calls)} runs failed: {failed}")
    return paths


def prepare_remote(config: str, subdir: str = "", smoke: bool = False) -> dict:
    """The data preparation of the configured category in a Modal CPU container (docs/design.md,
    8.9-a; gvcr.m2.modal_app.prepare_data). Every read of the test period for counts is logged
    here (8.3-i); the record is written here, except for a check run in a folder of its own on
    the volume (`subdir`), which only returns it. `smoke`: the stand-in, on this machine."""
    from gvcr.m2.heldout import log_count_read
    from gvcr.provenance import write_result

    if smoke:
        from gvcr.m2.prepare import prepare

        return {"record": prepare(load_config(config, smoke=True))}
    from gvcr.m2.modal_app import app, prepare_data

    cfg = load_config(config)
    cfg["_git"] = clean_state()  # the commit it ran at, whatever changes while it runs
    where = f" (Modal, /m2/{subdir})" if subdir else " (Modal)"
    try:
        # Detached: if this process ends, the container finishes, and its record stays on the
        # volume (<volume>/m2/results/dataset/), to be copied here and its reads logged by hand.
        with app.run(detach=True):
            out = prepare_data.remote(config, {"_git": cfg["_git"]}, subdir)
    except Exception:
        log_count_read(cfg, f"preparation failed{where}; it may have read the test period first")
        raise
    for what in out["test_period_reads"]:
        log_count_read(cfg, what + where)
    if not subdir:
        name = f"{cfg['data']['category']}.json"
        write_result(Path(cfg["paths"]["results_dir"]) / "dataset" / name, out["record"])
    return out


def embed_remote(config: str, subdir: str = "", smoke: bool = False) -> dict:
    """The item text vectors of the configured category on a Modal GPU, after `prepare_remote`
    (gvcr.m2.modal_app.embed_data). The record is written here, except for a check run in a
    folder of its own (`subdir`). `smoke`: nothing is encoded, since the stand-in keeps its
    items' real vectors (gvcr.m2.smoke); their shape is returned."""
    from gvcr.provenance import write_result

    if smoke:
        from gvcr.m2.text import load_embeddings

        vectors = load_embeddings(load_config(config, smoke=True))
        return {"smoke": True, "items": len(vectors), "dimensions": int(vectors.shape[1])}
    from gvcr.m2.modal_app import app, embed_data

    cfg = load_config(config)
    state = clean_state()
    # Detached: if this process ends, the encoding finishes, and its record stays on the volume
    # (<volume>/m2/results/embeddings/), to be copied here.
    with app.run(detach=True):
        record = embed_data.remote(config, {"_git": state}, subdir)
    if not subdir:
        name = f"{cfg['data']['category']}.json"
        write_result(Path(cfg["paths"]["results_dir"]) / "embeddings" / name, record)
    return record


def codes_remote(
    config: str, section: str, seeds: list[int], variants: list[dict], smoke: bool = False
) -> list[dict]:
    """Each (variant, seed)'s semantic IDs in a Modal CPU container of its own, all in parallel,
    kept on the volume for training (gvcr.m2.modal_app.fit_codes). How the validation catalogue's
    codes fill the code space is written to <results_dir>/codes/ and returned. `smoke`: on the
    stand-in, on this machine."""
    from gvcr.m2.runs import write_codes_record

    if smoke:
        from gvcr.m2.harness import catalogue, load_dataset
        from gvcr.m2.runs import collision_groups, genret_codes

        records = []
        for variant in variants:
            cfg = load_config(config, smoke=True, overrides={section: variant} if variant else None)
            ds = load_dataset(cfg)
            for seed in seeds:
                codes, stats = genret_codes(cfg, section, seed, ds)
                stats["collision_group_sizes"] = collision_groups(codes, catalogue(ds, "valid"))
                path = write_codes_record(cfg, section, seed, stats)
                records.append(json.loads(path.read_text()))
        return records
    from gvcr.m2.modal_app import app, fit_codes

    state = clean_state()
    jobs = [  # read before the fits run, so a record describes what ran
        (load_config(config, overrides={section: variant} if variant else None), variant, seed)
        for variant in variants
        for seed in seeds
    ]
    with app.run(detach=True):
        calls = [(cfg, seed, fit_codes.spawn(config, {section: variant} if variant else {},
                                             section, seed))
                 for cfg, variant, seed in jobs]  # fmt: skip
        outs = [(cfg, seed, wait_for(call)) for cfg, seed, call in calls]
    records = []
    for cfg, seed, stats in outs:
        path = write_codes_record({**cfg, "_git": state}, section, seed, stats)
        records.append(json.loads(path.read_text()))
    return records


def baseline_remote(config: str, rung: str, slices: bool = False, smoke: bool = False) -> Path:
    """Popularity or co-visitation on the validation cases on a Modal GPU
    (gvcr.m2.modal_app.baseline_valid); the record is written here, with this checkout's commit
    and code digest. `smoke`: on the stand-in, on this machine."""
    from gvcr.m2.runs import _write_valid, run_baseline_valid

    if smoke:
        return run_baseline_valid(load_config(config, smoke=True), rung, slices)
    from gvcr.m2.modal_app import app, baseline_valid

    cfg = load_config(config)
    state, digest = clean_state(), code_digest(*RECORD_CODE)
    with app.run(detach=True):
        payload = baseline_valid.remote(config, {"_git": state}, rung, slices)
    return _write_valid({**cfg, "_git": state, "_code_digest": digest}, rung, payload)


def baseline_grid_remote(config: str, rung: str, stage: str | None = None, smoke: bool = False):
    """Every configuration of a rung's grid scored on the fixed tenth of the validation cases,
    each on a Modal GPU of its own, all in parallel (8.9-e); one record each, tagged "tenth".
    Returns them, best selection metric first. `smoke`: on the stand-in, on this machine."""
    import polars as pl

    from gvcr.m2.runs import _write_valid, baseline_valid_payload, grid_overrides

    base = load_config(config, smoke=smoke)
    variants = grid_overrides(base, rung, stage)
    if smoke:
        cfgs = [load_config(config, smoke=True, overrides=ov) for ov in variants]
        payloads = [baseline_valid_payload(cfg, rung, False, "cpu", True) for cfg in cfgs]
    else:
        from gvcr.m2.modal_app import app, baseline_valid

        state, digest = clean_state(), code_digest(*RECORD_CODE)
        cfgs = [{**load_config(config, overrides=ov), "_git": state, "_code_digest": digest}
                for ov in variants]  # fmt: skip
        with app.run(detach=True):
            calls = [baseline_valid.spawn(config, {"_git": state, **ov}, rung, False, True)
                     for ov in variants]  # fmt: skip
            payloads = [wait_for(call) for call in calls]
    rows = []
    for cfg, payload in zip(cfgs, payloads, strict=True):
        record = json.loads(_write_valid(cfg, rung, payload, tag="tenth").read_text())
        m = record["metrics"]["all"]
        own = record["config"]["covisit" if rung == "covisit" else "popularity"]
        rows.append(
            {**own, **{k: m[k] for k in m if k != "cases"}, "config": record["config_hash"]}
        )
    return pl.DataFrame(rows).sort(base["eval"]["select"], descending=True)


def slices_remote(config: str, section: str, seed: int, smoke: bool = False) -> Path:
    """The error analysis of one trained seed on all validation cases on a Modal GPU
    (gvcr.m2.modal_app.slices_valid), for a category whose data and checkpoints are on the
    volume; the record is written here, to <results_dir>/slices/. `smoke`: on the stand-in, on
    this machine."""
    from gvcr.m2.runs import content_slices, family, genret_slices, sasrec_slices
    from gvcr.provenance import write_result

    if smoke:
        cfg = load_config(config, smoke=True)
        fn = {"sasrec": sasrec_slices, "genret": genret_slices, "content": content_slices}
        ck = Path(cfg["paths"]["data_dir"]) / "checkpoints"
        record = fn[family(section)](cfg, section, seed, ck, "cpu")
        name = f"{family(section)}-{record['config_hash']}-seed{seed}.json"
        return Path(cfg["paths"]["results_dir"]) / "slices" / name
    from gvcr.m2.modal_app import app, slices_valid

    cfg = load_config(config)
    state = clean_state()
    with app.run(detach=True):
        record = slices_valid.remote(config, {"_git": state}, section, seed)
    name = f"{family(section)}-{record['config_hash']}-seed{seed}.json"
    return write_result(Path(cfg["paths"]["results_dir"]) / "slices" / name, record)


def test_remote(
    config: str, expect: dict | None, allow_heldout: bool = False, smoke: bool = False
) -> list[dict]:
    """The final test step of a category whose data and checkpoints are on the volume
    (Home_and_Kitchen, docs/design.md 8.3-i and 8.9-a): every rung's frozen configuration, all
    its seeds, on the test period, once. Every guard runs here first, before the test period is
    read: the flag; a clean commit; `expect`, each section's validation hash
    (gvcr.m2.runs.final_test_plan); the protocol and the log for each rung; each listed seed's
    validation record. The launch is logged, the scores are computed on a Modal GPU
    (gvcr.m2.modal_app.test_scores, which also checks each checkpoint against its record), and
    each rung's result is written and logged here. `smoke`: the stand-in, scored on this machine
    (its "test period" lies inside the real training period)."""
    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import begin_test, log_test_launch, record_test
    from gvcr.m2.modal_app import app, test_scores
    from gvcr.m2.runs import (
        TEST_RUNG,
        UNTRAINED,
        _require_expected,
        final_test_plan,
        rung_config,
        validated_digests,
    )

    if not allow_heldout:
        raise HeldoutAccessError("the test period is evaluated only with allow_heldout=True")
    cfg = load_config(config, smoke=smoke)
    state = git_state() if smoke else clean_state()
    cfg["_git"] = state  # the commit it ran at, whatever changes while it runs
    plan = final_test_plan(cfg)
    _require_expected(plan, expect)
    configs = {s: rung_config(cfg, s)[1] for s in plan}
    extra = {"valid_config_hash": "", "checkpoints": {}}  # the keys each record will carry
    keys = {s: begin_test(cfg, TEST_RUNG[s], "final", configs[s], True, extra) for s in plan}
    digests: dict[str, str] = {}
    for section in plan:
        if section not in UNTRAINED:
            digests |= validated_digests(cfg, section)
    log_test_launch(cfg, plan)
    if smoke:
        from gvcr.m2.runs import score_final_tests

        ck = Path(cfg["paths"]["data_dir"]) / "checkpoints"
        out = score_final_tests(cfg, list(plan), digests, ck, "cpu")
    else:
        with app.run(detach=True):
            out = test_scores.remote(config, {"_git": state}, list(plan), digests)
    results = []
    for section in plan:
        scored = out["sections"][section]
        extra = {"valid_config_hash": plan[section], "checkpoints": scored["checkpoints"]}
        rung, config, key = TEST_RUNG[section], configs[section], keys[section]
        per_seed = scored["per_seed"]
        results.append(
            record_test(cfg, rung, "final", config, key, per_seed, out["hardware"], extra)
        )
    return results
