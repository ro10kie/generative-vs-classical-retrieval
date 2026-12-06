"""Use of the test period (docs/design.md, 8.3-i): the flag, the log, refusals and void records."""

import json

import numpy as np
import pytest
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2.data import convert
from gvcr.m2.harness import HeldoutAccessError, load_dataset
from gvcr.m2.heldout import evaluate_test, log_path, read_log, standing_evaluations, void_result


@pytest.fixture
def cfg(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results")
    convert(cfg)
    return cfg


def _flat_fns(cfg, seeds=("0", "1")):
    n_items = load_dataset(cfg).n_items

    def flat(history, hist_len):
        return np.zeros((len(history), n_items), dtype=np.float32)

    return {s: flat for s in seeds}


def _run(cfg, role="final", config_hash="h1", **kw):
    return evaluate_test(
        cfg, "popularity", role, config_hash, {"x": 1}, _flat_fns(cfg), allow_heldout=True, **kw
    )


def test_needs_the_flag_and_a_clean_commit(cfg):
    with pytest.raises(HeldoutAccessError, match="allow_heldout"):
        evaluate_test(cfg, "popularity", "final", "h1", {}, _flat_fns(cfg))
    dirty = {**cfg, "_git": {"commit": "abc1234", "dirty": True}}
    with pytest.raises(HeldoutAccessError, match="commit"):
        _run(dirty)
    assert not log_path(cfg).exists()


def test_logs_once_and_refuses_a_second_evaluation(cfg):
    result = _run(cfg)
    assert result["seeds"] == ["0", "1"]
    assert result["metrics"]["all"]["recall@1"]["std"] == 0.0
    (entry,) = read_log(cfg)
    assert entry["kind"] == "test_evaluation" and entry["commit"] == "abc1234"
    with open(entry["result_file"]) as f:
        assert json.load(f)["role"] == "final"
    with pytest.raises(HeldoutAccessError, match="was evaluated"):
        _run(cfg)  # the same configuration
    with pytest.raises(HeldoutAccessError, match="final test evaluation"):
        _run(cfg, config_hash="h2")  # another configuration of the rung, after its final one
    _run(cfg, role="reference", config_hash="h0")  # the reference-size configuration, once
    with pytest.raises(HeldoutAccessError, match="reference test evaluation"):
        _run(cfg, role="reference", config_hash="h3")
    assert len(read_log(cfg)) == 2


def test_a_void_record_allows_the_evaluation_again(cfg):
    _run(cfg)
    first = standing_evaluations(cfg)[0]["id"]
    with pytest.raises(ValueError, match="fault"):
        void_result(cfg, first, " ")
    with pytest.raises(KeyError):
        void_result(cfg, "no-such-id", "a fault")
    void_result(cfg, first, "the history was cut after skipping unseen items")
    assert standing_evaluations(cfg) == []
    _run(cfg)
    kinds = [e["kind"] for e in read_log(cfg)]
    assert kinds == ["test_evaluation", "void", "test_evaluation"]
    with pytest.raises(KeyError):
        void_result(cfg, first, "again")  # already void
