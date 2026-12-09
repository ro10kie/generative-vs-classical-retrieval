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


def _with_seed0_prior(cfg: dict, section: str, seed: int, variant: dict) -> dict:
    """The overrides a seed runs with. A content tower's seed other than 0 is reported at the β
    its seed 0 kept (8.11-e): unless the section fixes it (`prior_beta`), it is read here from
    seed 0's validation record, which the container does not have, and sent with the seed's
    overrides. It is no part of the model's hash. Refused while seed 0 has no record."""
    from gvcr.m2.runs import seed0_prior_beta

    c = cfg[section]
    follows = family(section) == "content" and seed != 0 and c.get("prior_betas") is not None
    if not follows or c.get("prior_beta") is not None:
        return variant
    return {**variant, "prior_beta": seed0_prior_beta(cfg, section)}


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
    they still run would train the same checkpoints twice at once.

    A content tower trained with a prior reports every seed at the β its seed 0 kept (8.11-e):
    a seed other than 0 is sent that β, read here from seed 0's record, so seed 0 runs first."""
    jobs = []
    for variant in variants:
        cfg = load_config(config, smoke=smoke, overrides={section: variant} if variant else None)
        for seed in seeds if seeds is not None else [int(s) for s in cfg[section]["seeds"]]:
            sent = _with_seed0_prior(cfg, section, seed, variant)  # before anything is launched
            if sent is variant:
                jobs.append((variant, seed, cfg))
            else:
                jobs.append(
                    (sent, seed, load_config(config, smoke=smoke, overrides={section: sent}))
                )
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
    config: str,
    section: str,
    seeds: list[int],
    variants: list[dict],
    smoke: bool = False,
    gpu: str | None = None,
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
        fn = fit_codes.with_options(gpu=gpu) if gpu else fit_codes  # an RQ-VAE: on a GPU
        calls = [(cfg, seed, fn.spawn(config, {section: variant} if variant else {}, section,
                                      seed, "cuda" if gpu else "cpu"))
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


def slices_remote(
    config: str,
    section: str,
    seed: int,
    smoke: bool = False,
    variant: dict | None = None,
    window: bool = False,
) -> Path:
    """The error analysis of one trained seed on all validation cases on a Modal GPU
    (gvcr.m2.modal_app.slices_valid), for a category whose data and checkpoints are on the
    volume; the record is written here, to <results_dir>/slices/. `variant`: overrides of the
    section, for a seed trained with them. `smoke`: on the stand-in, on this machine.

    `window`: the analysis of the list a SASRec or decoder configuration reports, with the
    window's term at the weight, and for a decoder the beam width, that its seed 0 chose (8.11-j,
    8.11-d). Both are read here from seed 0's record, before anything is launched; the analysis
    is written only if it repeats the seed's own record of that list
    (gvcr.m2.runs.write_window_slices), under a name that holds the window. The content
    two-tower's analysis reads its prior as it is."""
    from gvcr.m2.runs import (
        _window_record_path,
        content_slices,
        family,
        genret_slices,
        sasrec_slices,
        seed0_beams,
        seed0_beta,
        slices_record_path,
        write_window_slices,
    )
    from gvcr.provenance import write_result

    if window and family(section) == "content":
        raise ValueError("the content two-tower's analysis reads its prior without --window")
    changed = {section: variant} if variant else {}
    cfg = load_config(config, smoke=smoke, overrides=changed or None)
    sent = _with_seed0_prior(cfg, section, seed, variant or {})
    if sent != (variant or {}):  # a content tower's later seed: the β its seed 0 kept
        changed = {section: sent}
        cfg = load_config(config, smoke=smoke, overrides=changed)
    term: dict = {}
    if window:
        term = {"beta": seed0_beta(cfg, section)}
        if family(section) == "genret":
            term["beams"] = seed0_beams(cfg, section)
        scored = _window_record_path(cfg, section, seed)
        if not scored.exists():  # refused before a GPU starts: nothing to hold the analysis to
            raise FileNotFoundError(f"no record of seed {seed}'s list with the term at {scored}")
    if smoke:
        fn = {"sasrec": sasrec_slices, "genret": genret_slices, "content": content_slices}
        ck = Path(cfg["paths"]["data_dir"]) / "checkpoints"
        record = fn[family(section)](cfg, section, seed, ck, "cpu", **term)
    else:
        from gvcr.m2.modal_app import app, slices_valid

        state = clean_state()
        with app.run(detach=True):
            record = slices_valid.remote(
                config, {"_git": state, **changed}, section, seed, term.get("beta"),
                term.get("beams"),
            )  # fmt: skip
    if window:
        return write_window_slices(cfg, record)
    return write_result(slices_record_path(cfg, record), record)


def prior_remote(
    config: str,
    section: str,
    seed: int,
    betas: list[float],
    untrained: bool = False,
    variant: dict | None = None,
    days: int | None = None,
) -> Path:
    """A trained seed's list, or with `untrained` the text-neighbour list, scored on all
    validation cases with the prior at every β on a Modal GPU (gvcr.m2.modal_app.prior_valid);
    the record is written here, to <results_dir>/prior/. `days`: the prior's window when it is
    not the popularity rung's (0: all training rows)."""
    from gvcr.m2.modal_app import app, prior_valid
    from gvcr.m2.runs import write_prior_sweep

    changed = {section: variant} if variant else {}
    if days is not None:
        changed["popularity"] = {"days": int(days)}
    cfg = load_config(config, overrides=changed or None)
    state = clean_state()
    with app.run(detach=True):
        record = prior_valid.remote(
            config, {"_git": state, **changed}, section, seed, betas, untrained
        )
    return write_prior_sweep(cfg, record)


def window_remote(
    config: str,
    section: str,
    variants: list[dict],
    seed: int = 0,
    smoke: bool = False,
    beam_widths: list[int] | None = None,
    not_apart: float | None = None,
) -> list[Path]:
    """The window's term of 8.11-j for kept SASRec or decoder models: one per variant (the
    overrides of the section a model trained with; the empty variant is the section as written),
    each in its own Modal GPU container, all in parallel (gvcr.m2.modal_app.window_valid). The
    records are written here, to <results_dir>/window/. Seed 0 chooses its β; another seed is
    scored at the β its configuration's seed 0 chose, read from that record. `beam_widths`: the
    widths a decoder's seed 0 chooses its beam among (8.11-d), with `not_apart` as what is not
    counted as a difference between two of them (default: gvcr.m2.runs.NOT_APART); another seed
    is decoded with the width its seed 0 chose, read from the same record. What is asked about
    the beam is checked here, before a container starts.

    Before anything is launched, every variant must have its run's validation record here: a
    run that is still training has none, and its kept model may change. A scoring that fails, or
    that `write_window_scores` refuses, does not stop the others. `smoke`: on the stand-in, on
    this machine, from the checkpoints its smoke runs left."""
    from gvcr.m2.runs import (
        NOT_APART,
        beam_arguments,
        family,
        rung_config,
        seed0_beams,
        seed0_beta,
        window_scores,
        write_window_scores,
    )

    if beam_widths is not None and seed != 0:
        raise ValueError(f"seed {seed} takes the beam width its seed 0 chose")
    apart = NOT_APART if not_apart is None else float(not_apart)
    jobs = []
    for variant in variants:
        changed = {section: variant} if variant else {}
        cfg = load_config(config, smoke=smoke, overrides=changed or None)
        name = f"{family(section)}-{rung_config(cfg, section)[0]}-seed{seed}"
        if not (Path(cfg["paths"]["results_dir"]) / "valid" / f"{name}.json").exists():
            raise FileNotFoundError(f"{name} has no validation record here: its run comes first")
        beta = None if seed == 0 else seed0_beta(cfg, section)
        beams = None if seed == 0 else seed0_beams(cfg, section)
        beam_arguments(cfg, section, seed, beam_widths, beams)  # refused before a GPU starts
        jobs.append((variant, changed, cfg, beta, beams))
    if smoke:
        paths = []
        for _, _, cfg, beta, beams in jobs:
            ck = Path(cfg["paths"]["data_dir"]) / "checkpoints"
            record = window_scores(
                cfg, section, seed, ck, "cpu", beta=beta, beam_widths=beam_widths, beams=beams,
                not_apart=apart,
            )  # fmt: skip
            paths.append(write_window_scores(cfg, record))
        return paths
    from gvcr.m2.modal_app import app, window_valid

    # The container holds this checkout as it is now, so the record's commit and the digest of
    # its code, which the scoring computes there, are those of what ran.
    state = clean_state()
    paths, failed = [], []
    with app.run(detach=True):
        calls = [
            (variant, cfg, window_valid.spawn(
                config, {"_git": state, **changed}, section, seed, beta, beam_widths, beams,
                apart,
            ))
            for variant, changed, cfg, beta, beams in jobs
        ]  # fmt: skip
        for variant, cfg, call in calls:
            try:
                record = wait_for(call)
                path = write_window_scores(cfg, record)
            # Any exception of a scoring, or a refused record: the others are still collected.
            except Exception as e:  # noqa: BLE001
                failed.append(f"{json.dumps(variant)} seed {seed}: {type(e).__name__}: {e}")
                print(f"FAILED {failed[-1]}", flush=True)
                continue
            by, tuned, own = cfg["eval"]["select"], record["metrics"], record["own"]["metrics"]
            width = record["window"].get("beams")
            print(
                f"{json.dumps(variant)} seed {seed}: beta {record['window']['beta']:g}, "
                + ("" if width is None else f"{width} beams, ")
                + f"{by} {tuned['all'][by]:.4f}, the run's own list {own['all'][by]:.4f} -> {path}",
                flush=True,
            )
            paths.append(path)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(calls)} scorings failed: {failed}")
    return paths


def _record_launch(
    cfg: dict, plan: dict, keep: dict, launch_id: str, scoring: dict | None
) -> list[dict]:
    """Write and log each evaluation of a launch's plan from its kept scores
    (gvcr.m2.runs.final_evaluations: a section's reported list, and for a section whose list
    adds something to its scores the list without it), skipping one this launch already
    recorded (a recording stopped part way); then log the launch done. `scoring`: what the
    launch logged that each section's list adds; the kept scores must be of it."""
    from gvcr.m2.heldout import _plain, begin_test, log_test_outcome, read_log, record_test
    from gvcr.m2.runs import UNTRAINED, final_evaluations, rung_config

    scoring = _plain(scoring or {})
    if keep.get("launch_id") != launch_id or keep.get("plan") != plan:
        raise RuntimeError(f"the kept scores are not those of launch {launch_id} and its plan")
    on_disk = {s: rung_config(cfg, s)[0] for s in plan}
    if on_disk != plan:
        raise RuntimeError(
            f"the configuration here ({on_disk}) is not the one launch {launch_id} scored "
            f"({plan}): record it from the launch's commit"
        )
    if _plain(keep.get("scoring") or {}) != scoring:
        raise RuntimeError(
            f"the kept scores add {keep.get('scoring')} to their lists, where launch "
            f"{launch_id} logged {scoring}"
        )
    evaluations = final_evaluations(cfg, plan, scoring)
    for section, _, role, _ in evaluations:
        seeds = {"-"} if section in UNTRAINED else {str(s) for s in cfg[section]["seeds"]}
        scored = keep["sections"][section]
        if set(scored.get("without_term" if role == "without_term" else "per_seed", {})) != seeds:
            raise RuntimeError(f"{section}: the kept {role} scores are not of the configured seeds")
    recorded = {(e["rung"], e["role"]) for e in read_log(cfg)
                if e["kind"] == "test_evaluation" and e.get("launch_id") == launch_id}  # fmt: skip
    results = []
    for section, rung, role, config in evaluations:
        if (rung, role) in recorded:
            continue
        scored = keep["sections"][section]
        per_seed = scored["without_term" if role == "without_term" else "per_seed"]
        extra = {"valid_config_hash": plan[section], "checkpoints": scored["checkpoints"],
                 "launch_id": launch_id}  # fmt: skip
        key = begin_test(cfg, rung, role, config, True, extra)
        results.append(record_test(cfg, rung, role, config, key, per_seed, keep["hardware"], extra))
    log_test_outcome(cfg, launch_id, "done")
    return results


def test_remote(
    config: str,
    expect: dict | None,
    allow_heldout: bool = False,
    smoke: bool = False,
    expect_scoring: dict | None = None,
) -> list[dict]:
    """The final test step of a category whose data and checkpoints are on the volume
    (Home_and_Kitchen, docs/design.md 8.3-i and 8.9-a): every rung's frozen configuration, all
    its seeds, on the test period, once. A trained rung whose reported list adds something to
    its model's scores (the content two-tower's prior; the window's term of SASRec and the
    decoder, with the decoder's beam width) is evaluated as that list and, as a second logged
    read, without what is added; on such a category the untrained text-neighbour list is read
    as a reference line (gvcr.m2.runs.final_evaluations; 8.3-i, 8.11-e, 8.11-f, 8.11-j).

    Every guard runs here first, before the test period is read: the flag; a clean commit; no
    earlier launch of the category without an outcome; `expect`, each section's validation hash
    (gvcr.m2.runs.final_test_plan); what each section's list adds, read from what its seed 0
    chose on validation and held to every seed's records (planned_scoring), and
    `expect_scoring`, the same named by the caller, which anything else is refused against (a
    smoke run may leave it out: its stand-in's seed 0 chooses during the run); the protocol and
    the log for each evaluation; each listed seed's validation record. The launch is logged
    with what its lists add, then the call
    that scores it on a Modal GPU (gvcr.m2.modal_app.test_scores, which first checks the plan and
    each checkpoint against its record); the scores come back and each rung's result is written
    and logged here, then the outcome "done". If anything stops this before the outcome, whether
    this process, its connection or the scoring, the launch stays without an outcome, and
    `test_remote_resume` decides: it records the scores the call kept on the volume, logs
    "failed" if the call raised, or says that it still runs. `smoke`: the stand-in, scored on this
    machine (its "test period" lies inside the real training period), where a failure of the
    scoring is logged at once."""
    import datetime as dt

    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import (
        begin_test,
        log_test_call,
        log_test_launch,
        log_test_outcome,
        pending_launches,
    )
    from gvcr.m2.runs import (
        UNTRAINED,
        _require_expected,
        final_evaluations,
        final_test_plan,
        planned_scoring,
        score_final_tests,
        validated_digests,
    )

    if not allow_heldout:
        raise HeldoutAccessError("the test period is evaluated only with allow_heldout=True")
    cfg = load_config(config, smoke=smoke)
    state = git_state() if smoke else clean_state()
    cfg["_git"] = state  # the commit it ran at, whatever changes while it runs
    pending = pending_launches(cfg)
    if pending:
        ids = [e["launch_id"] for e in pending]
        raise HeldoutAccessError(
            f"launches {ids} have no outcome: record them with test_remote_resume (8.3-i)"
        )
    plan = final_test_plan(cfg)
    _require_expected(plan, expect)
    scoring = planned_scoring(cfg, plan)  # from the validation records, before any log
    if scoring != (expect_scoring or {}) and not (smoke and expect_scoring is None):
        raise ValueError(
            f"about to evaluate lists that add {scoring} to their scores, expected "
            f"{expect_scoring}: name what each list adds (expect_scoring)"
        )
    extra = {"valid_config_hash": "", "checkpoints": {}, "launch_id": ""}  # each record's keys
    for _, rung, role, evaluated in final_evaluations(cfg, plan, scoring):
        begin_test(cfg, rung, role, evaluated, True, extra)
    digests: dict[str, str] = {}
    for section in plan:
        if section not in UNTRAINED:
            digests |= validated_digests(cfg, section)
    category = cfg["data"]["category"]
    launch_id = f"{category}-{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%S')}"
    log_test_launch(cfg, plan, launch_id, scoring)
    print(f"launch {launch_id} logged; if this stops before it is recorded: --resume {launch_id}")
    if smoke:
        ck = Path(cfg["paths"]["data_dir"]) / "checkpoints"
        try:
            out = score_final_tests(
                cfg, list(plan), digests, ck, "cpu", allow_heldout=True, scoring=scoring
            )
        except Exception as e:  # scored here: the failure is known at once
            log_test_outcome(cfg, launch_id, "failed", f"{type(e).__name__}: {e}")
            raise
        keep = {"launch_id": launch_id, "plan": plan, "scoring": scoring, "git": state, **out}
    else:
        from gvcr.m2.modal_app import app, test_scores

        keep = None
        with app.run(detach=True):
            call = test_scores.spawn(config, {"_git": state}, plan, digests, launch_id, scoring)
            log_test_call(cfg, launch_id, call.object_id)
            keep = wait_for(call)
        if keep is None:  # Modal ends the block quietly on an interruption
            raise RuntimeError(f"launch {launch_id} was interrupted: --resume {launch_id}")
    return _record_launch(cfg, plan, keep, launch_id, scoring)


def test_remote_resume(config: str, launch_id: str) -> list[dict]:
    """Close a launch of the final test step that has no outcome, without reading the test period
    again: record the scores its call kept on the volume, with the launch's own commit; or, if
    there are none, ask the call: log "failed" if it raised, or say that it still runs (it has
    no output yet; nothing is logged, so that a resume asked too early costs nothing). The
    configuration here must be the one the launch scored."""
    import modal

    from gvcr.m2.heldout import HeldoutAccessError, log_test_outcome, pending_launches, read_log
    from gvcr.m2.modal_app import app, kept_scores
    from gvcr.m2.runs import rung_config

    cfg = load_config(config)
    launches = {e["launch_id"]: e for e in pending_launches(cfg)}
    if launch_id not in launches:
        raise HeldoutAccessError(f"{launch_id} is not a launch of this category without an outcome")
    launch = launches[launch_id]
    cfg["_git"] = {"commit": launch["commit"], "dirty": launch["dirty"]}  # the launch's commit
    plan = launch["plan"]
    on_disk = {s: rung_config(cfg, s)[0] for s in plan}
    if on_disk != plan:
        raise RuntimeError(
            f"the configuration here ({on_disk}) is not the one launch {launch_id} scored "
            f"({plan}): resume from commit {launch['commit']}"
        )
    with app.run():
        keep = kept_scores.remote(launch_id)
    if keep is None:
        calls = [e["call_id"] for e in read_log(cfg)
                 if e["kind"] == "test_call" and e["launch_id"] == launch_id]  # fmt: skip
        if not calls:
            raise RuntimeError(
                f"{launch_id} kept no scores and logged no call: the call may never have started, "
                "or may still be running. Check `uv run modal app list`; once nothing of it runs, "
                f"close it with --close {launch_id} --reason TEXT"
            )
        call = modal.FunctionCall.from_id(calls[-1])
        try:
            keep = call.get(timeout=0)
        except (modal.exception.OutputExpiredError, modal.exception.FunctionTimeoutError) as e:
            log_test_outcome(cfg, launch_id, "failed", f"{type(e).__name__}: {e}")
            raise
        except (TimeoutError, modal.exception.TimeoutError):
            # No output yet: Modal answers a poll without a wait with the built-in TimeoutError
            # (modal._functions, poll_function), which is not its own class of that name.
            raise RuntimeError(
                f"the call of {launch_id} still runs: resume once it has ended (its app is "
                "listed by `uv run modal app list` until then)"
            ) from None
        except (modal.exception.ConnectionError, modal.exception.ServiceError,
                modal.exception.InternalError):  # fmt: skip
            raise  # nothing is known about the call: try again
        except Exception as e:  # the call raised: its scoring failed
            log_test_outcome(cfg, launch_id, "failed", f"{type(e).__name__}: {e}")
            raise
    if keep.get("git") != cfg["_git"]:
        raise RuntimeError(f"the kept scores of {launch_id} were made at another commit")
    return _record_launch(cfg, plan, keep, launch_id, launch.get("scoring"))


def test_remote_close(config: str, launch_id: str, reason: str) -> None:
    """Log "failed" for a launch that has no outcome, no call logged and no scores kept: its call
    never started, or was stopped (check `uv run modal app list` first). A launch with a call or
    kept scores is closed by `test_remote_resume` instead."""
    from gvcr.m2.heldout import HeldoutAccessError, log_test_outcome, pending_launches, read_log
    from gvcr.m2.modal_app import app, kept_scores

    cfg = load_config(config)
    launches = {e["launch_id"]: e for e in pending_launches(cfg)}
    if launch_id not in launches:
        raise HeldoutAccessError(f"{launch_id} is not a launch of this category without an outcome")
    if not reason.strip():
        raise ValueError("give the reason")
    if any(e["kind"] == "test_call" and e["launch_id"] == launch_id for e in read_log(cfg)):
        raise RuntimeError(f"{launch_id} logged a call: close it with --resume {launch_id}")
    with app.run():
        if kept_scores.remote(launch_id) is not None:
            raise RuntimeError(f"{launch_id} kept scores: record them with --resume {launch_id}")
    log_test_outcome(cfg, launch_id, "failed", f"closed by hand: {reason}")


def latency_remote(config: str, headline: bool = False, smoke: bool = False) -> Path:
    """Checkpoint 4's timing campaign (8.12): the full grid on `[latency] gpu`, or with
    `headline` the second GPU's rows (`headline_gpu`), which time the ANN index at the ef the
    full grid's record chose. One container, with the cores and memory of `[latency]`; the
    record is written here. With `smoke`, on this machine's CPU instead (numbers never
    reported)."""
    import uuid

    from gvcr.m2.latency import campaign_inputs, chosen_ef, run_campaign, write_record

    cfg = load_config(config, smoke=smoke)
    lat = cfg["latency"]
    scoring, digests = campaign_inputs(cfg)  # before anything is launched
    results = Path(cfg["paths"]["results_dir"])
    ann_ef = chosen_ef(results, cfg["data"]["category"], smoke) if headline else None
    gpu = lat["headline_gpu"] if headline else lat["gpu"]
    if smoke:
        record = run_campaign(cfg, Path(cfg["paths"]["data_dir"]) / "checkpoints", "cpu",
                              scoring, digests, headline=headline, ann_ef=ann_ef)  # fmt: skip
        return write_record(cfg, record, "cpu")

    from gvcr.m2.modal_app import app, latency_campaign

    state = clean_state()
    launch_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    cores = float(lat["cores"])
    fn = latency_campaign.with_options(gpu=gpu, cpu=(cores, cores),
                                       memory=int(lat["memory_gib"]) * 1024)  # fmt: skip
    print(f"launch {launch_id}: {gpu}, {cores:g} cores, {lat['memory_gib']} GiB", flush=True)
    with app.run(detach=True):
        call = fn.spawn(config, {"_git": state}, scoring, digests, launch_id, headline, ann_ef)
        record = wait_for(call)
    return write_record({**cfg, "_git": state}, record, gpu)


def latency_collect(config: str, launch_id: str, gpu: str) -> Path:
    """Write the record a timing campaign kept on the volume, for a caller that stopped before
    it returned. Refused if the campaign has not finished."""
    from gvcr.m2.latency import write_record
    from gvcr.m2.modal_app import app, kept_latency

    cfg = load_config(config)
    with app.run():
        record = kept_latency.remote(launch_id)
    if record is None:
        raise RuntimeError(f"launch {launch_id} kept no record: it runs still, or it failed")
    return write_record({**cfg, "_git": record["git"]}, record, gpu)


def profile_remote(config: str, rungs: list, smoke: bool = False) -> Path:
    """The profile of decoding (8.12-e, item 2) for `rungs` on `[latency] gpu`, written to
    <results_dir>/latency/profile-*.json; with `rungs` ["compare"], one step of the optimisation
    (rung 2 against rung 1, to compare-*.json). With `smoke`, on this machine's CPU."""
    from gvcr.m2.latency import campaign_inputs, run_profile
    from gvcr.provenance import provenance, write_result

    cfg = load_config(config, smoke=smoke)
    scoring, digests = campaign_inputs(cfg)
    if smoke:
        from gvcr.m2.latency import run_compare

        ck = Path(cfg["paths"]["data_dir"]) / "checkpoints"
        record = (run_compare(cfg, ck, scoring, digests, device="cpu") if rungs == ["compare"]
                  else run_profile(cfg, ck, scoring, digests, rungs, device="cpu"))  # fmt: skip
    else:
        from gvcr.m2.modal_app import app, latency_profile

        state = clean_state()
        cfg = {**cfg, "_git": state}
        cores = float(cfg["latency"]["cores"])
        fn = latency_profile.with_options(gpu=cfg["latency"]["gpu"], cpu=(cores, cores),
                                          memory=int(cfg["latency"]["memory_gib"]) * 1024)  # fmt: skip
        with app.run(detach=True):
            record = wait_for(fn.spawn(config, {"_git": state}, scoring, digests, rungs))
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    kind = "compare" if rungs == ["compare"] else "profile"
    name = f"{kind}-{record['category']}-rungs{'-'.join(map(str, rungs))}-{stamp}.json"
    out = {**record, **provenance(cfg, seed=int(cfg["latency"]["seed"]))}
    return write_result(Path(cfg["paths"]["results_dir"]) / "latency" / name, out)
