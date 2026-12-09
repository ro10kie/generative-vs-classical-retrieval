"""Use of the test period (docs/design.md, 8.3-i): the flag, the log, refusals and void records."""

import datetime as dt
import json

import numpy as np
import pytest
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.config import config_hash
from gvcr.m2.data import convert
from gvcr.m2.harness import HeldoutAccessError, load_dataset
from gvcr.m2.heldout import (
    check_allowed,
    evaluate_test,
    log_count_read,
    log_path,
    read_log,
    standing_evaluations,
    void_result,
)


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


def _run(cfg, role="final", config=None, rung="sasrec"):
    return evaluate_test(cfg, rung, role, config or {"x": 1}, _flat_fns(cfg), allow_heldout=True)


def test_needs_the_flag_and_a_clean_commit(cfg):
    with pytest.raises(HeldoutAccessError, match="allow_heldout"):
        evaluate_test(cfg, "sasrec", "final", {}, _flat_fns(cfg))
    dirty = {**cfg, "_git": {"commit": "abc1234", "dirty": True}}
    with pytest.raises(HeldoutAccessError, match="commit"):
        _run(dirty)
    with pytest.raises(ValueError, match="rung"):
        _run(cfg, rung="sasrec_v2")
    assert not log_path(cfg).exists()


def test_logs_once_and_refuses_a_second_evaluation(cfg):
    result = _run(cfg)
    assert result["seeds"] == ["0", "1"]
    assert result["metrics"]["all"]["recall@1"]["std"] == 0.0
    (entry,) = read_log(cfg)
    assert entry["kind"] == "test_evaluation" and entry["commit"] == "abc1234"
    assert entry["category"] == "Video_Games"
    assert entry["config_hash"] == config_hash("sasrec", {"x": 1})  # computed, not passed in
    with open(entry["result_file"]) as f:
        assert json.load(f)["role"] == "final"
    with pytest.raises(HeldoutAccessError, match="was evaluated"):
        _run(cfg)  # the same configuration
    with pytest.raises(HeldoutAccessError, match="final test evaluation"):
        _run(cfg, config={"x": 2})  # another configuration of the rung, after its final one
    _run(cfg, role="reference", config={"x": 0})  # the reference-size configuration, once
    with pytest.raises(HeldoutAccessError, match="reference test evaluation"):
        _run(cfg, role="reference", config={"x": 3})
    assert len(read_log(cfg)) == 2


def test_the_result_and_its_log_entry_say_when_they_were_written(cfg):
    before = dt.datetime.now(dt.UTC).replace(microsecond=0)
    result = _run(cfg)
    after = dt.datetime.now(dt.UTC)
    (entry,) = read_log(cfg)
    assert entry["written_at"] == result["written_at"]
    assert before <= dt.datetime.fromisoformat(result["written_at"]) <= after
    # The time is taken once the evaluation has run, so it is not named as a start.
    assert "started_at" not in result and "started_at" not in entry


def test_reference_evaluations_only_where_a_published_number_is_read(cfg):
    with pytest.raises(HeldoutAccessError, match="no reference-size evaluation"):
        _run(cfg, role="reference", rung="popularity")
    home = {**cfg, "data": {"category": "Home_and_Kitchen"}}
    with pytest.raises(HeldoutAccessError, match="no reference-size evaluation"):
        check_allowed(home, "sasrec", "reference", "h")


def test_categories_are_kept_apart(cfg):
    _run(cfg)  # sasrec final on Video_Games
    home = {**cfg, "data": {"category": "Home_and_Kitchen"}}
    check_allowed(home, "sasrec", "final", config_hash("sasrec", {"x": 1}))  # not refused


def test_a_void_record_allows_the_evaluation_again_after_a_fix(cfg):
    _run(cfg)
    first = standing_evaluations(cfg)[0]["id"]
    with pytest.raises(ValueError, match="fault"):
        void_result(cfg, first, " ")
    with pytest.raises(KeyError):
        void_result(cfg, "no-such-id", "a fault")
    void_result(cfg, first, "the history was cut after skipping unseen items")
    assert standing_evaluations(cfg) == []
    with pytest.raises(HeldoutAccessError, match="still at its commit"):
        _run(cfg)  # nothing has changed since the voided evaluation
    fixed = {**cfg, "_git": {"commit": "def5678", "dirty": False}}
    _run(fixed)
    kinds = [e["kind"] for e in read_log(cfg)]
    assert kinds == ["test_evaluation", "void", "test_evaluation"]
    with pytest.raises(KeyError):
        void_result(cfg, first, "again")  # already void


def test_count_reads_are_logged_and_refuse_nothing(cfg):
    log_count_read(cfg, "case counts")
    (entry,) = read_log(cfg)
    assert entry["kind"] == "test_period_counts" and entry["category"] == "Video_Games"
    _run(cfg)  # a count read is not an evaluation


def test_the_test_table_leaves_out_voided_and_other_categories(cfg):
    from gvcr.m2.report import test_ladder

    _run(cfg, rung="popularity")
    _run(cfg, rung="covisit")
    covisit = next(e for e in standing_evaluations(cfg) if e["rung"] == "covisit")["id"]
    void_result(cfg, covisit, "a fault")
    table = test_ladder(cfg)
    assert table["rung"].to_list() == ["popularity", "random unseen items"]
    home = {**cfg, "data": {"category": "Home_and_Kitchen"}}
    assert test_ladder(home).is_empty()


def test_the_test_table_names_a_configuration_by_its_validation_hash(cfg):
    from gvcr.m2.report import test_ladder

    _run(cfg)  # SASRec: the log's key is its validation hash too
    extra = {"valid_config_hash": "0123456789"}
    evaluate_test(cfg, "two_tower", "final", {"x": 2}, _flat_fns(cfg), True, extra=extra)
    table = test_ladder(cfg)
    configs = dict(zip(table["rung"].to_list(), table["config"].to_list(), strict=True))
    assert configs["two_tower"] == "0123456789"
    assert configs["sasrec"] == config_hash("sasrec", {"x": 1})


def test_a_list_without_its_term_is_one_more_read_of_the_models_of_the_reported_list(
    cfg, monkeypatch
):
    """8.3-i with 8.11-j: where the extra reads are allowed, a trained rung has one evaluation
    of its list without the term, of the models of its reported list and of no others; and the
    untrained list is read once as a reference line."""
    from gvcr.m2 import heldout

    monkeypatch.setattr(heldout, "EXTRA_READS", {"Video_Games"})
    model = {"x": 1}

    def adds(beta, days=365, of=model):
        return {**of, "scoring": {"window": {"days": days, "beta": beta}}}

    _run(cfg, config=adds(0.5))
    with pytest.raises(HeldoutAccessError, match="was evaluated"):  # not under another role
        _run(cfg, role="without_term", config=adds(0.5))
    for unnamed in (model, adds(0.25), {**model, "scoring": {}}):  # logged as what it is
        with pytest.raises(ValueError, match="at a weight of 0"):
            _run(cfg, role="without_term", config=unnamed)
    with pytest.raises(HeldoutAccessError, match="not of the models of its final evaluation"):
        _run(cfg, role="without_term", config=adds(0.0, of={"x": 2}))
    assert len(read_log(cfg)) == 1
    _run(cfg, role="without_term", config=adds(0.0))
    with pytest.raises(HeldoutAccessError, match="has its without_term test evaluation"):
        _run(cfg, role="without_term", config=adds(0.0, days=30))  # once
    with pytest.raises(HeldoutAccessError, match="was evaluated"):
        _run(cfg, role="without_term", config=adds(0.0))
    # Whichever of the two is logged first, the other is of its models.
    _run(cfg, rung="two_tower", role="without_term", config=adds(0.0))
    with pytest.raises(HeldoutAccessError, match="not of the models of its without_term"):
        _run(cfg, rung="two_tower", config=adds(0.5, of={"x": 2}))
    _run(cfg, rung="two_tower", config=adds(0.5))
    # The reference line: the untrained list, once.
    line = {"-": _flat_fns(cfg)["0"]}
    evaluate_test(cfg, "text_neighbours", "reference_line", {"e": 1}, line, True)
    with pytest.raises(HeldoutAccessError, match="has its reference_line test evaluation"):
        evaluate_test(cfg, "text_neighbours", "reference_line", {"e": 2}, line, True)
    with pytest.raises(HeldoutAccessError, match="was evaluated"):
        evaluate_test(cfg, "text_neighbours", "reference_line", {"e": 1}, line, True)
    roles = [(e["rung"], e["role"]) for e in read_log(cfg)]
    assert roles == [
        ("sasrec", "final"), ("sasrec", "without_term"),
        ("two_tower", "without_term"), ("two_tower", "final"),
        ("text_neighbours", "reference_line"),
    ]  # fmt: skip
    # A smoke run makes these reads on any category; a real run only where 8.3-i names it.
    monkeypatch.setattr(heldout, "EXTRA_READS", set())
    assert heldout.extra_reads_allowed({**cfg, "smoke": True})
    assert not heldout.extra_reads_allowed(cfg)
    with pytest.raises(HeldoutAccessError, match="no without_term evaluation on Video_Games"):
        _run(cfg, rung="generative", role="without_term", config=adds(0.0))


def test_the_test_table_puts_a_rungs_reference_size_before_its_final_configuration(cfg):
    from gvcr.m2.report import test_ladder

    _run(cfg, role="final", config={"x": 1})  # logged first, shown second
    _run(cfg, role="reference", config={"x": 2})
    table = test_ladder(cfg)
    rows = list(zip(table["rung"].to_list(), table["configuration"].to_list(), strict=True))
    assert rows[:2] == [("sasrec", "reference size"), ("sasrec", "final")]


def test_extra_cannot_overwrite_the_record(cfg):
    with pytest.raises(ValueError, match="may not set"):
        evaluate_test(cfg, "sasrec", "final", {"x": 1}, _flat_fns(cfg), True, extra={"role": "x"})
    assert not log_path(cfg).exists()


def test_the_validation_table_keeps_a_category_and_leaves_out_the_tenth(tmp_path):
    from gvcr.m2.report import valid_table

    def write(name, category, tenth=False):
        block = {"cases": 1, "recall@10": 0.1, "ndcg@10": 0.1, "recall@50": 0.1, "ndcg@50": 0.1}
        r = {"config_hash": name, "category": category, "config": {}, "dirty": False,
             "metrics": {"all": block, "seen": block, "unseen": block},
             **({"cases_scored": "tenth"} if tenth else {})}  # fmt: skip
        (tmp_path / "valid").mkdir(exist_ok=True)
        (tmp_path / "valid" / f"covisit-{name}.json").write_text(json.dumps(r))

    write("a", "Video_Games")
    write("b", "Home_and_Kitchen")
    write("c", "Home_and_Kitchen", tenth=True)
    assert valid_table(tmp_path, "covisit", category="Video_Games")["config"].to_list() == ["a"]
    assert valid_table(tmp_path, "covisit", category="Home_and_Kitchen")["config"].to_list() == [
        "b"
    ]
    home_tenth = valid_table(tmp_path, "covisit", category="Home_and_Kitchen", on_tenth=True)
    assert home_tenth["config"].to_list() == ["c"]
