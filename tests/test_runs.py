"""End-to-end run functions on a small synthetic dataset, and the held-out guard's reach."""

import json
import re
from pathlib import Path

import polars as pl
import pytest
from conftest import random_sessions

from gvcr.config import load_config
from gvcr.data import sessions_to_events
from gvcr.heldout import read_test_full
from gvcr.prepare import prepare_data
from gvcr.runs import covisit_cache_dir, make_covisit_submission, run_covisit_valid
from gvcr.split import MS_PER_DAY
from gvcr.submission import submit_to_kaggle

START_TS = 1_659_304_800_000
SCHEMA = {
    "session": pl.Int64,
    "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
}
REPO = Path(__file__).parent.parent


def write_events(sessions, path, offset=0):
    for s in sessions:
        s["session"] += offset
    path.parent.mkdir(parents=True, exist_ok=True)
    sessions_to_events(pl.DataFrame(sessions, schema=SCHEMA)).write_parquet(path)


@pytest.fixture
def cfg(rng, tmp_path):
    gaps = (0, 1_000, 60_000, 3_600_000)
    data = tmp_path / "data"
    train = [
        s
        for s in random_sessions(rng, 1500, 120, START_TS, 27 * MS_PER_DAY, gaps=gaps)
        if s["events"]
    ]
    test = [
        s
        for s in random_sessions(
            rng, 200, 120, START_TS + 28 * MS_PER_DAY, 6 * MS_PER_DAY, gaps=gaps
        )
        if s["events"]
    ]
    write_events(train, data / "processed" / "train.parquet")
    write_events(test, data / "processed" / "kaggle_test.parquet", offset=10_000)
    write_events(test, data / "heldout" / "test_full.parquet")
    overrides = {
        "paths": {"data_dir": str(data), "results_dir": str(tmp_path / "results")},
        "covisit": {"n_session_chunks": 3, "n_aid_parts": 2},
    }
    cfg = load_config(REPO / "configs" / "m1.toml", overrides=overrides)
    prepare_data(cfg)
    return cfg


def test_valid_run_writes_traceable_results_and_reuses_cache(cfg, tmp_path):
    out = run_covisit_valid(cfg)
    files = sorted((tmp_path / "results" / "valid").glob("*.json"))
    assert {f.name.split("-")[0] for f in files} == {"popularity", "covisit_rules"}
    r = json.loads(
        (
            tmp_path
            / "results"
            / "valid"
            / f"covisit_rules-{out['covisit_rules']['config_hash']}.json"
        ).read_text()
    )
    for key in (
        "commit",
        "dirty",
        "seed",
        "config",
        "config_hash",
        "code_digest",
        "covisit_cache",
        "environment",
    ):
        assert key in r
    assert (
        "rules"
        not in json.loads(next(f for f in files if f.name.startswith("popularity")).read_text())[
            "config"
        ]
    )
    cache = covisit_cache_dir(cfg, "valid")
    assert sorted(p.name for p in cache.glob("*.parquet")) == [
        "buy2buy.parquet",
        "carts_orders.parquet",
        "clicks.parquet",
    ]
    stamp = (cache / "clicks.parquet").stat().st_mtime_ns
    again = run_covisit_valid(cfg)
    assert (cache / "clicks.parquet").stat().st_mtime_ns == stamp  # read from the cache
    assert again["covisit_rules"]["metrics"] == out["covisit_rules"]["metrics"]


def test_dev_run_scores_a_subsample_and_writes_nothing(cfg, tmp_path):
    full = run_covisit_valid(cfg)
    for f in (tmp_path / "results" / "valid").glob("*.json"):
        f.unlink()
    dev = run_covisit_valid(cfg, dev=True)
    assert 0 < dev["covisit_rules"]["sessions"] < full["covisit_rules"]["sessions"]
    assert not list((tmp_path / "results" / "valid").glob("*.json"))


def test_submission_sidecar_reaches_the_heldout_log(cfg, tmp_path):
    path = make_covisit_submission(cfg)
    assert path.with_suffix(".json").exists()
    entry = submit_to_kaggle({**cfg, "smoke": True}, path, "test", allow_heldout=True)
    assert entry["dry_run"] and entry["file_provenance"]["config_hash"] in path.name


def test_test_week_reads_are_logged(cfg, tmp_path):
    events = read_test_full(cfg, allow_heldout=True)
    log = (tmp_path / "results" / "heldout_log.jsonl").read_text().splitlines()
    entry = json.loads(log[-1])
    assert entry["kind"] == "test_full_read" and entry["events"] == events.height


def test_test_week_is_read_only_through_the_guard():
    """Only heldout.py reads the full test week's path (others call its guarded reader);
    prepare.py takes its counts; paths.py names it."""
    allowed = {
        "src/gvcr/heldout.py",
        "src/gvcr/prepare.py",
        "src/gvcr/paths.py",
        "src/gvcr/smoke.py",
    }
    files = [*REPO.glob("src/**/*.py"), *REPO.glob("scripts/*"), *REPO.glob("notebooks/*.ipynb")]
    offenders = [
        str(f.relative_to(REPO))
        for f in files
        if f.is_file()
        and str(f.relative_to(REPO)) not in allowed
        and re.search(r"\.test_full\b|otto-recsys-test|heldout/", f.read_text())
    ]
    assert offenders == ["scripts/download_data.sh"]  # it only downloads into data/heldout/


def test_strict_setting_uses_training_events_only(cfg):
    from gvcr.runs import _inputs, run_candidate_recall

    strict_cfg = {**cfg, "eval": {**cfg["eval"], "setting": "strict"}}
    allowed_c, history = _inputs(cfg, "valid")
    allowed_s, _ = _inputs(strict_cfg, "valid")
    visible = pl.read_parquet(history).select("session").unique()
    assert allowed_s.join(visible.lazy(), on="session").select(pl.len()).collect().item() == 0
    assert allowed_c.join(visible.lazy(), on="session").select(pl.len()).collect().item() > 0
    assert covisit_cache_dir(strict_cfg, "valid") != covisit_cache_dir(cfg, "valid")
    assert run_candidate_recall(strict_cfg)["total"] > 0


def test_strict_week_and_padding_use_training_events_only(cfg):
    from gvcr.covisit import to_seconds
    from gvcr.rules import popular
    from gvcr.runs import _inputs, _week_events, covisit_ladder_predictions

    strict_cfg = {**cfg, "eval": {**cfg["eval"], "setting": "strict"}}
    allowed, history_path = _inputs(strict_cfg, "valid")
    visible = to_seconds(pl.read_parquet(history_path))
    week = _week_events(strict_cfg, allowed, visible)
    assert week.join(visible.select("session").unique(), on="session").height == 0
    end = allowed.select(pl.col("ts").max()).collect().item()
    assert week["ts"].min() > end - 7 * 24 * 3600
    preds = covisit_ladder_predictions(strict_cfg, "valid")
    assert preds["popularity"]["clicks"][0].to_list() == popular(week, 0)
    top_k = int(cfg["gbdt"]["candidate_top_k"])
    assert covisit_cache_dir(strict_cfg, "valid", top_k) != covisit_cache_dir(cfg, "valid", top_k)


def test_tower_checkpoint_key_ignores_scoring_only_settings():
    from gvcr.runs import tower_train_key

    base = load_config(REPO / "configs/m1.toml")
    rescored = load_config(
        REPO / "configs/m1.toml",
        overrides={"two_tower": {"delays_s": [0], "eval_query_chunk": 512, "gpu": "L4"}},
    )
    retrained = load_config(REPO / "configs/m1.toml", overrides={"two_tower": {"n_uniform": 8}})
    other_split = load_config(REPO / "configs/m1.toml", overrides={"split": {"seed": 7}})
    assert tower_train_key(rescored) == tower_train_key(base)
    assert tower_train_key(retrained) != tower_train_key(base)
    assert tower_train_key(other_split) != tower_train_key(base)


def test_frozen_tower_keys_and_the_earlier_ones_with_the_switch_off():
    """The frozen configuration's keys as its files are named (docs/design.md, 6.1-f); with
    reject_session_targets=false those of the configuration frozen on 2026-12-02 and of the
    GBDT run and four-week models built on it; the ablation's result hashes as reported."""
    from gvcr.config import config_hash, parse_overrides
    from gvcr.runs import (
        TOWER_SECTIONS,
        click_slices_key,
        gbdt_sections,
        tower_checkpoint_name,
        tower_train_key,
    )
    from gvcr.tower_launch import ABLATION, variant_overrides

    def load(*items, extra=None):
        return load_config(REPO / "configs/m1.toml", overrides=extra or parse_overrides(items))

    def keys(cfg):
        result = config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS})
        four_weeks = tower_checkpoint_name(cfg, 0, "full_train")
        return tower_train_key(cfg), result, click_slices_key(cfg), four_weeks

    frozen = load_config(REPO / "configs/m1.toml")
    assert frozen["two_tower"]["reject_session_targets"] is True
    assert keys(frozen) == (
        "ecec1e59bf",
        "f5650a3345",
        "acc2428476",
        "two_tower-train-full_train-f451f6b02e-seed0.pt",
    )
    earlier = load("two_tower.reject_session_targets=false")
    assert "reject_session_targets" not in earlier["two_tower"]  # as before the switch existed
    assert keys(earlier) == (
        "53fd3d19fc",
        "bd89483d8b",
        "6fc903d320",
        "two_tower-train-full_train-2540ec4763-seed0.pt",
    )
    gbdt = load("gbdt.n_tower=20", "two_tower.reject_session_targets=false")
    assert config_hash("gbdt", gbdt_sections(gbdt)) == "e2e9fd0d6a"  # Kaggle late submission 3
    reported = {
        "base": "6625ae0e6b",
        "logq": "86a4a4a9f8",
        "mixed": "e9999a6bda",
        "full": "2acb3f88c1",
    }
    for name in ABLATION:  # run with delays_s=[0]
        cfg = load(extra=variant_overrides(name, {"two_tower": {"delays_s": [0]}}))
        assert config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS}) == reported[name]


@pytest.fixture
def modal_refused(monkeypatch):
    """Fail instead of starting a Modal app: the guards under test must stop a call first."""
    import gvcr.modal_app

    def refuse(*args, **kwargs):
        raise AssertionError("a guard let the call reach Modal")

    monkeypatch.setattr(gvcr.modal_app.app, "run", refuse)


def test_test_week_score_refuses_a_second_evaluation_of_the_rung(modal_refused):
    """The rung's test week was scored on 2026-12-02 (results/m1/test/); a configuration frozen
    later gets no test-week number (docs/design.md, 4.5)."""
    from gvcr.heldout import HeldoutAccessError
    from gvcr.tower_launch import score_test_week

    with pytest.raises(HeldoutAccessError, match="once per rung"):  # before anything reaches Modal
        score_test_week("configs/m1.toml", allow_heldout=True)


def test_two_tower_run_and_ann_on_its_checkpoint(cfg, tmp_path):
    from gvcr.config import _merge
    from gvcr.runs import run_ann_valid, run_two_tower_valid, tower_checkpoint_name

    small = {
        "two_tower": {
            "dim": 8,
            "hidden": 8,
            "epochs": 1,
            "batch_sessions": 64,
            "n_uniform": 16,
            "delays_s": [0, 60],
            "eval_query_chunk": 64,
        },
        "ann": {
            "m": 8,
            "ef_construction": 50,
            "ef_search": [8, 400],
            "sample_sessions": 50,
            "latency_queries": 20,
        },
        "click_slices": {"sample_sessions": 50},
    }
    cfg = _merge(cfg, small)
    ckpt_dir = tmp_path / "ckpt"
    out = run_two_tower_valid(cfg, 0, "cpu", ckpt_dir)
    assert set(out["metrics"]) == {"delay_0s", "delay_60s"}
    assert out["metrics"]["delay_0s"]["no_context_share"] == 0.0
    assert 0 <= out["metrics"]["delay_60s"]["no_context_share"] <= 1
    ckpt = ckpt_dir / tower_checkpoint_name(cfg, 0)
    assert out["checkpoint"] == ckpt.name and ckpt.exists()
    # Scoring at other delays reuses the trained model.
    again = run_two_tower_valid(_merge(cfg, {"two_tower": {"delays_s": [0]}}), 0, "cpu", ckpt_dir)
    assert again["metrics"]["delay_0s"] == out["metrics"]["delay_0s"]

    # A checkpoint stored before reject_session_targets existed loads as off, and not as on.
    import torch

    from gvcr.runs import load_tower

    assert cfg["two_tower"]["reject_session_targets"] is True  # the frozen configuration
    state = torch.load(ckpt, weights_only=False)
    del state["params"]["reject_session_targets"]
    torch.save(state, tmp_path / "older.pt")
    off = _merge(cfg, {})
    del off["two_tower"]["reject_session_targets"]  # as load_config leaves a switch that is off
    load_tower(off, tmp_path / "older.pt", 0)
    with pytest.raises(ValueError, match="other settings"):
        load_tower(cfg, tmp_path / "older.pt", 0)

    # The same model as a candidate source for the GBDT.
    from gvcr.runs import gbdt_sections, run_candidate_recall, run_tower_topk, tower_topk_path

    topk = run_tower_topk(cfg, "valid", "cpu", ckpt_dir)
    assert Path(topk["path"]) == tower_topk_path(cfg, "valid")[0] and topk["sessions"] > 0
    lists = pl.read_parquet(topk["path"])
    assert lists.group_by("session").len()["len"].unique().to_list() == [40]
    with_tower = _merge(cfg, {"gbdt": {"n_tower": 10}})
    assert "two_tower" in gbdt_sections(with_tower) and "two_tower" not in gbdt_sections(cfg)
    from gvcr.runs import tower_source_record

    assert tower_source_record(cfg, ("valid",)) is None
    record = tower_source_record(with_tower, ("valid",))
    assert record["valid"]["top_lists"] == Path(topk["path"]).name
    assert run_candidate_recall(with_tower)["total"] >= run_candidate_recall(cfg)["total"]

    ann = run_ann_valid(cfg, ckpt)
    wide = ann["by_ef_search"]["400"]
    assert wide["overlap_at_k"] == pytest.approx(1.0)  # ef above the catalogue size: exact
    assert wide["click_protocol"] == ann["exact"]["click_protocol"]
    assert 0 < ann["sample_targets"] and ann["items"] > 0

    # Click recall by kind of target: the same sample and search as the HNSW comparison's
    # exact side, so the plain recall is the same, and the kinds add up to it.
    from gvcr.runs import run_click_slices_valid

    sliced = run_click_slices_valid(cfg, ckpt, 0)
    kinds = sliced["slices"]["by_kind"]
    assert sliced["click_protocol"] == ann["exact"]["click_protocol"]
    assert kinds["all"]["recall"] == pytest.approx(sliced["click_protocol"]["recall"], abs=1e-12)
    parts = [kinds[kind]["targets"] for kind in ("last", "earlier", "new")]
    assert min(parts) > 0 and sum(parts) == sliced["sample_targets"]
    assert kinds["repeat"]["targets"] == parts[0] + parts[1]
    assert kinds["new"]["recall_history"] == 0.0 and kinds["last"]["recall_history"] == 1.0
    assert kinds["all"]["recall_history_then_model"] >= kinds["all"]["recall_history"]
    # A model trained on all four weeks has seen the validation week: refused by its name.
    with pytest.raises(ValueError, match="validation week"):
        run_click_slices_valid(cfg, ckpt.with_name(tower_checkpoint_name(cfg, 0, "full_train")), 0)


def test_four_week_training_and_the_guarded_test_week_score(cfg, tmp_path):
    from gvcr.config import _merge
    from gvcr.heldout import HeldoutAccessError
    from gvcr.runs import run_two_tower_full_train, run_two_tower_test, tower_checkpoint_name

    small = {
        "two_tower": {
            "dim": 8,
            "hidden": 8,
            "epochs": 1,
            "batch_sessions": 64,
            "n_uniform": 16,
            "seeds": [0, 1],
            "eval_query_chunk": 64,
        }
    }
    cfg = _merge(cfg, small)
    ckpt_dir = tmp_path / "ckpt"
    first = run_two_tower_full_train(cfg, 0, "cpu", ckpt_dir)
    assert first["checkpoint"] == tower_checkpoint_name(cfg, 0, "full_train")
    assert first["checkpoint"] != tower_checkpoint_name(cfg, 0)  # not the validation model
    with pytest.raises(HeldoutAccessError):
        run_two_tower_test(cfg, "cpu", ckpt_dir)
    with pytest.raises(FileNotFoundError):  # all seeds together, or none
        run_two_tower_test(cfg, "cpu", ckpt_dir, allow_heldout=True)
    run_two_tower_full_train(cfg, 1, "cpu", ckpt_dir)
    out = run_two_tower_test(cfg, "cpu", ckpt_dir, allow_heldout=True)
    assert set(out["metrics"]["per_seed"]) == {"0", "1"} and out["test_targets"] > 0
    log = (Path(cfg["paths"]["results_dir"]) / "heldout_log.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["kind"] == "test_full_read"


@pytest.mark.parametrize(
    "extra",
    [
        {"two_tower": {"n_uniform": 8192}},
        {"eval": {"k": 50}},
        {"paths": {"results_dir": "elsewhere"}},  # would move the check for an earlier score
    ],
)
def test_test_week_score_refuses_overrides_of_the_frozen_configuration(extra, modal_refused):
    from gvcr.heldout import HeldoutAccessError
    from gvcr.tower_launch import score_test_week

    with pytest.raises(HeldoutAccessError):
        score_test_week("configs/m1.toml", extra)  # guard first
    with pytest.raises(ValueError, match="no overrides"):  # before anything reaches Modal
        score_test_week("configs/m1.toml", extra, allow_heldout=True)


def _numpy_session_vector(arrays: dict, clicks: list[int]):
    """The GRU and projection written out from the exported arrays: what the C++ path computes.
    PyTorch gate order (reset r, update z, new n):
        r = sigmoid(W_ir x + b_ir + W_hr h + b_hr)
        z = sigmoid(W_iz x + b_iz + W_hz h + b_hz)
        n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
        h = (1 - z) * n + z * h
    and the session vector is normalise(W_out h + b_out)."""
    import numpy as np

    def sigmoid(v):
        return 1 / (1 + np.exp(-v))

    hidden = arrays["gru_w_hh"].shape[1]
    h = np.zeros(hidden, np.float64)
    for aid in clicks:
        x = arrays["item_embedding"][aid + 1].astype(np.float64)
        gi = arrays["gru_w_ih"] @ x + arrays["gru_b_ih"]
        gh = arrays["gru_w_hh"] @ h + arrays["gru_b_hh"]
        r = sigmoid(gi[:hidden] + gh[:hidden])
        z = sigmoid(gi[hidden : 2 * hidden] + gh[hidden : 2 * hidden])
        n = np.tanh(gi[2 * hidden :] + r * gh[2 * hidden :])
        h = (1 - z) * n + z * h
    v = arrays["out_w"] @ h + arrays["out_b"]
    return v / np.linalg.norm(v)


def test_serving_export_round_trips_and_matches_a_plain_gru(cfg, tmp_path):
    import numpy as np

    from gvcr.config import _merge
    from gvcr.runs import run_two_tower_valid
    from gvcr.serving_export import export_serving

    small = {
        "two_tower": {
            "dim": 8,
            "hidden": 8,
            "epochs": 1,
            "batch_sessions": 64,
            "n_uniform": 16,
            "delays_s": [0],
            "eval_query_chunk": 64,
        },
        "ann": {"m": 8, "ef_construction": 50},
        "serving": {"parity_sessions": 30, "ef_search": 400},
    }
    cfg = _merge(cfg, small)
    ckpt_dir = tmp_path / "ckpt"
    run_two_tower_valid(cfg, 0, "cpu", ckpt_dir)
    out = export_serving(cfg, ckpt_dir)
    manifest = json.loads((out / "manifest.json").read_text())
    arrays = {
        stem: np.fromfile(out / a["file"], dtype="<f4").reshape(a["shape"])
        for stem, a in manifest["arrays"].items()
    }
    assert arrays["item_embedding"].shape == (manifest["n_items"], manifest["dim"])
    assert arrays["gru_w_hh"].shape == (3 * manifest["hidden"], manifest["hidden"])
    rows = [json.loads(line) for line in (out / "parity.jsonl").read_text().splitlines()]
    assert len(rows) == 30 == manifest["parity"]["sessions"]
    for row in rows:
        assert len(row["clicks"]) >= 2 and len(row["exact"]) == manifest["k"]
        expected = _numpy_session_vector(arrays, row["clicks"])
        assert np.allclose(expected, row["vector"], atol=1e-5)
        assert row["ann"] == row["exact"]  # ef above the catalogue size: exact


needs_serving_bin = pytest.mark.skipif(
    not __import__("os").environ.get("SERVING_BIN"),
    reason="set SERVING_BIN to the C++ build folder (serving/build) to run",
)


def _tiny_serving_export(cfg, tmp_path):
    from gvcr.config import _merge
    from gvcr.runs import run_two_tower_valid
    from gvcr.serving_export import export_serving

    small = {
        "two_tower": {
            "dim": 8,
            "hidden": 16,
            "epochs": 1,
            "batch_sessions": 64,
            "n_uniform": 16,
            "delays_s": [0],
            "eval_query_chunk": 64,
        },
        "ann": {"m": 8, "ef_construction": 50},
        "serving": {"parity_sessions": 50, "ef_search": 64},
    }
    cfg = _merge(cfg, small)
    run_two_tower_valid(cfg, 0, "cpu", tmp_path / "ckpt")
    return cfg, export_serving(cfg, tmp_path / "ckpt")


@needs_serving_bin
def test_cpp_service_matches_the_offline_model_on_a_tiny_export(cfg, tmp_path):
    import os
    import subprocess

    _, out = _tiny_serving_export(cfg, tmp_path)
    check = Path(os.environ["SERVING_BIN"]) / "parity_check"
    # GRU state products as matrix products at every step, and as row-by-row vector products
    for gemv_rows in ("1", "1000"):
        done = subprocess.run(
            [str(check), "--model", str(out), "--batch", "7", "--gru-gemv-rows", gemv_rows],
            check=False,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        summary = json.loads(done.stdout)
        assert summary["sessions"] == 50 and summary["identical_ann_lists"] == 1.0


def test_make_requests_writes_click_and_session_weighted_files(cfg):
    from gvcr.loadtest import make_requests
    from gvcr.paths import Paths

    window = int(cfg["two_tower"]["window"])
    files = {w: make_requests(cfg, w) for w in ("click", "session")}
    reqs = {
        w: [json.loads(x)["clicks"] for x in f.read_text().splitlines()] for w, f in files.items()
    }
    assert files["click"].name == "requests-click.jsonl"
    assert all(1 <= len(c) <= window for c in reqs["click"] + reqs["session"])
    clicks = (
        pl.scan_parquet(Paths.from_config(cfg).valid / "valid_full.parquet")
        .filter(pl.col("type") == 0)
        .select(pl.len())
        .collect()
        .item()
    )
    assert len(reqs["click"]) == min(clicks, int(cfg["serving"]["requests"]))


def _thread_count(pid):
    import subprocess

    task = Path(f"/proc/{pid}/task")
    if task.exists():
        return len(list(task.iterdir()))
    ps = subprocess.run(["ps", "-M", "-p", str(pid)], check=True, capture_output=True, text=True)
    return len(ps.stdout.strip().splitlines()) - 1  # one line per thread after the header


class _Serve:
    """A `serve` process on a free local port, stopped on exit."""

    def __init__(self, out, *extra):
        import os
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.cmd = [str(Path(os.environ["SERVING_BIN"]) / "serve"), "--model", str(out)]
        self.cmd += ["--host", "127.0.0.1", "--port", str(self.port), *extra]

    def __enter__(self):
        import subprocess
        import time
        import urllib.request

        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{self.url}/health", timeout=1)
                return self
            except OSError:
                assert self.proc.poll() is None, "serve exited"
                time.sleep(0.1)
        raise TimeoutError("serve did not start")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=10)

    def post(self, body: bytes) -> tuple[int, dict]:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(f"{self.url}/recommend", data=body, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, {}

    def recommend(self, clicks) -> list[int]:
        status, answer = self.post(json.dumps({"clicks": clicks}).encode())
        assert status == 200, (status, clicks)
        return answer["items"]


@needs_serving_bin
def test_cpp_batch_workers_survive_concurrent_requests(cfg, tmp_path):
    # Several idle batch workers wake for the same queued requests; the ones that find the queue
    # already taken must wait again, not exit (an empty batch used to stop a worker). Every
    # answer must still be the offline model's list.
    import time
    from concurrent.futures import ThreadPoolExecutor

    _, out = _tiny_serving_export(cfg, tmp_path)
    rows = [json.loads(line) for line in (out / "parity.jsonl").read_text().splitlines()]
    extra = ["--threads", "16", "--batch-workers", "4", "--max-wait-us", "5000"]
    with _Serve(out, *extra) as srv, ThreadPoolExecutor(16) as pool:
        before = _thread_count(srv.proc.pid)
        for _ in range(5):  # bursts with the workers idle in between
            results = list(pool.map(srv.recommend, [r["clicks"] for r in rows]))
            assert results == [r["ann"] for r in rows]
            time.sleep(0.05)
        assert _thread_count(srv.proc.pid) == before


@needs_serving_bin
def test_cpp_service_handles_long_and_empty_sessions_and_rejects_bad_input(cfg, tmp_path):
    import torch

    from gvcr.runs import load_tower, tower_checkpoint_name

    small, out = _tiny_serving_export(cfg, tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    window, n_items, k = manifest["window"], manifest["n_items"], manifest["k"]
    clicks = json.loads((out / "parity.jsonl").read_text().splitlines()[0])["clicks"]
    sc = small["serving"]
    seed = int(sc["model_seed"])
    name = tower_checkpoint_name(small, seed, sc["model_data"])
    model = load_tower(small, tmp_path / "ckpt" / name, seed)
    with torch.no_grad():
        scores = model.item_vectors() @ model.empty_session()
    scores[0] = float("-inf")  # padding slot
    empty_expected = (scores.topk(k).indices - 1).tolist()

    with _Serve(out) as srv:
        long = (clicks * (window // len(clicks) + 2))[: window + 9]
        assert srv.recommend(long) == srv.recommend(long[-window:])  # only the last `window`
        assert srv.recommend([]) == empty_expected  # the empty-session vector, as offline
        bad = [
            b"not json",
            b"{}",
            b'{"clicks": 3}',
            b'{"clicks": ["1"]}',
            b'{"clicks": [1.5]}',  # would be read as aid 1
            b'{"clicks": [-1]}',
            json.dumps({"clicks": [n_items - 1]}).encode(),  # slot n_items is past the end
            b'{"clicks": [9223372036854775807]}',  # aid + 1 overflows
            b'{"clicks": [18446744073709551615]}',  # above INT64_MAX
        ]
        for body in bad:
            assert srv.post(body)[0] == 400, body
        assert srv.post(json.dumps({"clicks": [0] * 30000}).encode())[0] == 413  # over 64 KiB
        assert srv.recommend([n_items - 2])  # the last item is served


@needs_serving_bin
def test_cpp_service_refuses_bad_options_and_a_taken_port(cfg, tmp_path):
    import subprocess

    _, out = _tiny_serving_export(cfg, tmp_path)
    for extra in (["--batch-worker", "4"], ["--max-batch", "0"], ["--batch-workers", "0"]):
        srv = _Serve(out, *extra)
        done = subprocess.run(srv.cmd, check=False, capture_output=True, text=True, timeout=60)
        assert done.returncode != 0, extra
    with _Serve(out) as first:
        second = _Serve(out)
        second.cmd[second.cmd.index("--port") + 1] = str(first.port)
        done = subprocess.run(second.cmd, check=False, capture_output=True, text=True, timeout=60)
        assert done.returncode != 0 and "cannot listen" in done.stderr
        assert first.recommend([0])  # the first server still answers


needs_valkey = pytest.mark.skipif(
    not __import__("os").environ.get("VALKEY_ADDR"),
    reason="set VALKEY_ADDR (host:port of a Valkey server the test may write to) to run",
)


class _Valkey:
    """Just enough of the Valkey protocol to set and delete keys (RESP2, one reply per call)."""

    def __init__(self, addr):
        import socket

        host, port = addr.rsplit(":", 1)
        self.addr = addr
        self.sock = socket.create_connection((host, int(port)), timeout=5)
        self.file = self.sock.makefile("rb")

    def call(self, *args: bytes) -> bytes:
        out = b"*%d\r\n" % len(args) + b"".join(b"$%d\r\n%s\r\n" % (len(a), a) for a in args)
        self.sock.sendall(out)
        line = self.file.readline()
        assert line[:1] in (b"+", b":"), line
        return line

    def set_window(self, session, last_ts, count, aids):
        import struct

        value = struct.pack(f"<qi{len(aids)}i", last_ts, count, *aids)
        self.call(b"SET", b"s:%d" % session, value)

    def set_raw(self, session, value: bytes):
        self.call(b"SET", b"s:%d" % session, value)

    def delete(self, *sessions):
        self.call(b"DEL", *[b"s:%d" % s for s in sessions])


def _post(srv, path, payload) -> tuple[int, dict]:
    import urllib.error
    import urllib.request

    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    req = urllib.request.Request(f"{srv.url}{path}", data=body, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


@needs_serving_bin
@needs_valkey
def test_cpp_requests_by_session_read_the_store_and_merge_the_click(cfg, tmp_path):
    import os
    from concurrent.futures import ThreadPoolExecutor

    _, out = _tiny_serving_export(cfg, tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    window, n_items = manifest["window"], manifest["n_items"]
    rows = [json.loads(line) for line in (out / "parity.jsonl").read_text().splitlines()]
    store = _Valkey(os.environ["VALKEY_ADDR"])
    base = 900_000_000  # session ids of this test, far above OTTO's
    sessions = [base + i for i in range(len(rows))]
    extra_ids = [base - i for i in range(1, 8)]
    store.delete(*sessions, *extra_ids)

    def by_session(session, click=None):
        payload = {"session": session} | ({"click": click} if click else {})
        status, answer = _post(srv, "/recommend/session", payload)
        assert status == 200, (status, payload)
        return answer["items"]

    extra = ["--valkey", store.addr, "--batch-workers", "3", "--max-wait-us", "2000"]
    try:
        with _Serve(out, *extra) as srv:
            # The store lacks the request's click: it is appended; the answer is the offline list.
            for s, r in zip(sessions, rows, strict=True):
                c = r["clicks"]
                store.set_window(s, 1_000 * (len(c) - 1), len(c) - 1, c[:-1])
            clicks = [{"aid": r["clicks"][-1], "count": len(r["clicks"])} for r in rows]
            with ThreadPoolExecutor(16) as pool:  # mixed into batches with each other
                got = list(pool.map(by_session, sessions, clicks))
            assert got == [r["ann"] for r in rows]
            r, s = rows[0], sessions[0]
            c = r["clicks"]
            # The store already counts the click: the stored window as it is.
            store.set_window(s, 5_000, len(c), c)
            assert by_session(s, {"aid": c[-1], "count": len(c)}) == r["ann"]
            # The store counts later clicks too (it is newer): the stored window as it is.
            assert by_session(s, {"aid": c[-2], "count": len(c) - 1}) == r["ann"]
            # The same item clicked twice in a row (the same time, too): the second is appended.
            store.set_window(extra_ids[0], 7_000, 2, [c[0], c[1]])
            assert by_session(extra_ids[0], {"aid": c[1], "count": 3}) == srv.recommend(
                [c[0], c[1], c[1]]
            )
            # A long session: the stored window holds the last `window` clicks; one more added.
            long = (c * (window // len(c) + 2))[:window]
            store.set_window(extra_ids[1], 9_000, window + 30, long)
            got = by_session(extra_ids[1], {"aid": c[0], "count": window + 31})
            assert got == srv.recommend(long[1:] + [c[0]])
            # No window stored: the click alone; without a click, the empty session.
            assert by_session(extra_ids[2], {"aid": c[0], "count": 1}) == srv.recommend([c[0]])
            assert by_session(extra_ids[2]) == srv.recommend([])
            # A request by clicks still works next to requests by session.
            assert srv.recommend(c) == r["ann"]
            # Bad bodies.
            for bad in (
                b"{}",
                b'{"session": "1"}',
                b'{"session": -1}',
                b'{"session": 1, "click": {"aid": 1}}',
                b'{"session": 1, "click": {"aid": 1.5, "count": 1}}',
                b'{"session": 1, "click": {"aid": 1, "count": 0}}',
                json.dumps({"session": 1, "click": {"aid": n_items - 1, "count": 1}}).encode(),
            ):
                assert _post(srv, "/recommend/session", bad)[0] == 400, bad
            # Malformed stored values fail that request only.
            import struct

            malformed = [
                b"\x00" * 13,  # not 12 + 4k bytes
                struct.pack("<qi1i", 5, 2, 0),  # count 2 but one aid
                struct.pack("<qi1i", -1, 1, 0),  # clicks without a time
                struct.pack("<qi1i", 5, 1, n_items - 1),  # an aid outside the catalogue
            ]
            for value in malformed:
                store.set_raw(extra_ids[3], value)
                assert _post(srv, "/recommend/session", {"session": extra_ids[3]})[0] == 500
            assert by_session(sessions[1]) == srv.recommend(rows[1]["clicks"][:-1])
            # The store closes the service's connections (as on a restart): the next requests
            # are answered on new ones.
            store.call(b"CLIENT", b"KILL", b"TYPE", b"normal", b"SKIPME", b"yes")
            assert (
                [by_session(s) for s in sessions[1:6]]
                == [  # windows written above
                    srv.recommend(x["clicks"][:-1]) for x in rows[1:6]
                ]
            )
            with urllib_request_open(f"{srv.url}/stats") as resp:
                stats = json.loads(resp.read())
            assert stats["store_batches"] > 0 and stats["store_keys"] >= len(rows)
            assert stats["store_failures"] == 0 and stats["store_read_us"]["p50"] > 0
            assert len(stats["store_read_us_histogram"]) == 16 * 40 + 1
            assert sum(stats["store_read_us_histogram"]) == stats["store_batches"]
    finally:
        store.delete(*sessions, *extra_ids)


def urllib_request_open(url):
    import urllib.request

    return urllib.request.urlopen(url, timeout=10)


@needs_serving_bin
def test_cpp_requests_by_session_need_a_reachable_store(cfg, tmp_path):
    import socket
    import subprocess

    _, out = _tiny_serving_export(cfg, tmp_path)
    with _Serve(out) as srv:  # no --valkey
        assert _post(srv, "/recommend/session", {"session": 1})[0] == 503
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    with _Serve(out, "--valkey", f"127.0.0.1:{closed}", "--valkey-timeout-ms", "200") as srv:
        assert _post(srv, "/recommend/session", {"session": 1})[0] == 503
        assert srv.recommend([0])  # requests by clicks are unaffected
        with urllib_request_open(f"{srv.url}/stats") as resp:
            assert json.loads(resp.read())["store_failures"] == 1  # the connection failed
    for bad in ("nohost", ":6379", "h:0", "h:70000", "h:63x"):
        srv = _Serve(out, "--valkey", bad)
        done = subprocess.run(srv.cmd, check=False, capture_output=True, text=True, timeout=60)
        assert done.returncode != 0 and "--valkey" in done.stderr, bad


@needs_serving_bin
def test_cpp_store_read_is_not_sent_again_after_a_timeout(cfg, tmp_path):
    import socket
    import threading

    _, out = _tiny_serving_export(cfg, tmp_path)
    accepted, stop = [], threading.Event()
    with socket.socket() as listener:  # a store that accepts connections and never answers
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        listener.settimeout(0.1)

        def accept():
            while not stop.is_set():
                try:
                    accepted.append(listener.accept()[0])
                except TimeoutError:
                    continue

        thread = threading.Thread(target=accept)
        thread.start()
        addr = f"127.0.0.1:{listener.getsockname()[1]}"
        extra = ["--valkey", addr, "--valkey-timeout-ms", "200", "--batch-workers", "1"]
        try:
            with _Serve(out, *extra) as srv:
                assert _post(srv, "/recommend/session", {"session": 1})[0] == 503
                assert len(accepted) == 1  # the timed-out MGET was not sent on a new connection
        finally:
            stop.set()
            thread.join()
            for conn in accepted:
                conn.close()
