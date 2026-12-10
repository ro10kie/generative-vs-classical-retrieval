"""Configuration, held-out guards, submission files and result tables."""

import json

import polars as pl
import pytest

from gvcr.config import SWITCHES, config_hash, load_config
from gvcr.covisit import SPECS, specs_from_config
from gvcr.heldout import HeldoutAccessError, read_test_full
from gvcr.report import results_table, to_markdown, update_blocks, update_readme
from gvcr.rules import RuleParams
from gvcr.submission import submit_to_kaggle, write_submission


def test_config_values_equal_the_reproduced_notebook_defaults():
    cfg = load_config("configs/m1.toml")
    assert specs_from_config(cfg["covisit"]) == SPECS
    assert RuleParams.from_config(cfg["rules"]) == RuleParams()


def test_smoke_overlay_and_overrides():
    cfg = load_config("configs/m1.toml", smoke=True, overrides={"rules": {"pad": False}})
    assert cfg["smoke"] is True and cfg["paths"]["data_dir"] == "data/smoke"
    assert cfg["split"]["days"] == 7 and cfg["rules"]["pad"] is False
    assert cfg["_source"] == ["configs/m1.toml", "configs/m1_smoke.toml", "overrides"]


def test_a_file_that_extends_another_holds_only_what_differs(tmp_path):
    base = load_config("configs/m2.toml")
    home = load_config("configs/m2_home_and_kitchen.toml")
    assert home["data"] == {"category": "Home_and_Kitchen"} and "extends" not in home
    assert home["_source"] == ["configs/m2.toml", "configs/m2_home_and_kitchen.toml"]
    assert home["split"] == base["split"]
    assert home["eval"] == {**base["eval"], "select_on_tenth": True, "case_chunk": 1024}  # 8.9-d

    def changed(section):
        return {k for k in base[section] if home[section][k] != base[section][k]}

    def added(section):
        return set(home[section]) - set(base[section])

    # The three trained rungs' sections hold the configurations frozen on Home_and_Kitchen
    # (8.11-l, 8.11-m): what the search changed from Video_Games', and no key of what a reported
    # list adds to its scores, which is read from seed 0's records (8.11-n).
    assert changed("genret") == {"codebook", "collision_codes", "lr", "weight_decay", "dropout",
                                 "width", "ff", "max_steps", "eval_every", "patience"}  # fmt: skip
    assert changed("sasrec") == {"hidden", "inner", "dropout_hidden", "dropout_attn",
                                 "weight_decay", "max_epochs", "patience"}  # fmt: skip
    assert changed("content") == {"n_uniform", "batch_size", "max_epochs", "patience"}
    assert (added("genret"), added("sasrec")) == (set(), {"matmul_precision"})
    assert added("content") == {"logq", "prior_betas", "query_skip"}
    from gvcr.m2.runs import rung_config

    # the category is part of every rung's hash: no name is shared with Video_Games
    assert rung_config(home, "genret")[0] != rung_config(base, "genret")[0]
    chain = tmp_path / "chain.toml"
    chain.write_text('extends = "configs/m2_home_and_kitchen.toml"\n')
    with pytest.raises(ValueError, match="one level"):
        load_config(chain)


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_heldout_needs_explicit_permission(tmp_path):
    cfg = {
        "paths": {"data_dir": str(tmp_path), "results_dir": str(tmp_path / "r")},
        "kaggle": {"competition": "x"},
        "smoke": True,
    }
    with pytest.raises(HeldoutAccessError):
        read_test_full(cfg)
    with pytest.raises(HeldoutAccessError):
        submit_to_kaggle(cfg, tmp_path / "s.csv", "m")


def test_smoke_submission_is_a_logged_dry_run(tmp_path):
    cfg = {
        "paths": {"data_dir": str(tmp_path), "results_dir": str(tmp_path / "r")},
        "kaggle": {"competition": "x"},
        "smoke": True,
        "_source": ["t"],
    }
    entry = submit_to_kaggle(cfg, tmp_path / "s.csv", "m", allow_heldout=True)
    assert entry["dry_run"] is True
    logged = [
        json.loads(line) for line in (tmp_path / "r" / "heldout_log.jsonl").read_text().splitlines()
    ]
    assert logged[0]["kind"] == "kaggle_submission" and logged[0]["dry_run"] is True


def test_write_submission_checks_coverage(tmp_path):
    pred = pl.DataFrame(
        {"session": [1, 2], "clicks": [[5, 6], [7]], "carts": [[5], []], "orders": [[5], [8]]},
        schema={
            "session": pl.Int32,
            **{t: pl.List(pl.Int32) for t in ("clicks", "carts", "orders")},
        },
    )
    path = write_submission(pred, tmp_path / "s.csv", expected_sessions=2)
    rows = pl.read_csv(path)
    assert rows.columns == ["session_type", "labels"] and rows.height == 6
    assert rows.filter(pl.col("session_type") == "1_clicks")["labels"].item() == "5 6"
    with pytest.raises(ValueError):
        write_submission(pred, tmp_path / "t.csv", expected_sessions=3)


def test_results_table_skips_dirty_and_smoke_runs(tmp_path):
    base = {
        "config": {"rules": {"pad": True}},
        "sessions": 10,
        "commit": "abc",
        "config_hash": "h",
        "metrics": {
            "recall@20": {"clicks": 0.5, "carts": 0.4, "orders": 0.6, "total": 0.55},
            "ndcg@20": {"clicks": 0.3, "carts": 0.4, "orders": 0.5},
        },
    }
    (tmp_path / "valid").mkdir()
    for name, extra in {
        "a": {"rung": "covisit_rules"},
        "b": {"rung": "popularity"},
        "c": {"rung": "covisit_rules", "dirty": True},
        "d": {"rung": "covisit_rules", "smoke": True},
    }.items():
        (tmp_path / "valid" / f"{name}.json").write_text(json.dumps({**base, **extra}))
    table = results_table(tmp_path)
    assert table["rung"].to_list() == ["popularity", "covisit_rules"]
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- results:m1:start -->\nold\n<!-- results:m1:end -->\ny\n")
    update_readme(readme, table)
    text = readme.read_text()
    assert "old" not in text and to_markdown(table) in text and text.endswith("y\n")


def test_update_blocks_writes_a_table_into_every_file_that_holds_its_block(tmp_path):
    table = pl.DataFrame({"rung": ["popularity"], "score": [0.5]})
    results, readme = tmp_path / "results.md", tmp_path / "README.md"
    results.write_text("<!-- results:a:start -->\nold\n<!-- results:a:end -->\n"
                       "<!-- results:b:start -->\nold\n<!-- results:b:end -->\n")  # fmt: skip
    readme.write_text("<!-- results:a:start -->\nold\n<!-- results:a:end -->\nkept\n")
    written = update_blocks([results, readme], {"a": table, "b": pl.DataFrame()})
    assert written == {"a": [results, readme]}  # an empty table writes nothing
    assert to_markdown(table) in readme.read_text() and "kept" in readme.read_text()
    assert results.read_text().count(to_markdown(table)) == 1
    assert "old" in results.read_text()  # block b, left as it was
    with pytest.raises(ValueError, match="no file holds the block 'c'"):
        update_blocks([results, readme], {"c": table})


def test_click_slices_table_averages_the_seeds_of_a_configuration(tmp_path):
    from gvcr.report import SLICE_KINDS, click_slices_table

    def kinds(recall):
        m = {"share": 0.5, "recall_history": 0.4, "recall_history_then_model": 0.6, "targets": 10}
        return {kind: {**m, "recall": recall + i / 100} for i, kind in enumerate(SLICE_KINDS)}

    def result(config, seed, recall, n_uniform, **extra):
        return {
            "experiment": "click_slices",
            "config_hash": config,
            "config": {"two_tower": {"logq": True, "n_uniform": n_uniform}},
            "seed": seed,
            "commit": "abc",
            "slices": {"by_kind": kinds(recall)},
            **extra,
        }

    (tmp_path / "valid").mkdir()
    files = {
        "a0": result("a", 0, 0.30, 8),
        "a1": result("a", 1, 0.50, 8),
        "b0": result("b", 0, 0.70, 4),
        "dirty": result("a", 2, 0.90, 8, dirty=True),
        "other": {"experiment": "ann"},
    }
    for name, content in files.items():
        (tmp_path / "valid" / f"{name}.json").write_text(json.dumps(content))
    table = click_slices_table(tmp_path)
    # Configurations with more seeds first; inside one, the kinds in their fixed order.
    assert table["config"].to_list() == ["a"] * 5 + ["b"] * 5
    assert table["kind"].to_list() == SLICE_KINDS * 2
    assert table["seeds"].to_list() == [2] * 5 + [1] * 5
    first = table.row(0, named=True)
    assert first["recall_mean"] == pytest.approx(0.40) and first["history"] == pytest.approx(0.4)
    assert first["recall_sd"] == pytest.approx(0.1414213562)
    assert table.row(1, named=True)["recall_mean"] == pytest.approx(0.41)
    assert table.row(5, named=True)["recall_sd"] is None
    assert click_slices_table(tmp_path / "missing").is_empty()


def test_parse_overrides():
    from gvcr.config import parse_overrides

    assert parse_overrides(
        [
            "gbdt.num_boost_round=600",
            "gbdt.lgbm.learning_rate=0.1",
            "eval.setting=strict",
            "rules.pad=false",
        ]
    ) == {
        "gbdt": {"num_boost_round": 600, "lgbm": {"learning_rate": 0.1}},
        "eval": {"setting": "strict"},
        "rules": {"pad": False},
    }


def test_overrides_reject_malformed_and_unknown_keys():
    from gvcr.config import parse_overrides

    with pytest.raises(ValueError):
        parse_overrides(["gbdt.num_boost_round"])
    with pytest.raises(KeyError, match="gbdt.num_boost_rounds"):
        load_config("configs/m1.toml", overrides=parse_overrides(["gbdt.num_boost_rounds=600"]))
    cfg = load_config(
        "configs/m1.toml", overrides={"eval": {"setting": "strict"}, "_git": {"commit": "x"}}
    )
    assert cfg["eval"]["setting"] == "strict"


def test_every_variant_of_home_and_kitchens_rounds_is_a_valid_override():
    path = "configs/m2_home_and_kitchen.toml"
    rounds = load_config(path)["rounds"]
    assert set(rounds) <= {"sasrec", "genret", "content"}
    for rung, named in rounds.items():
        for name, variants in named.items():
            assert variants, f"{rung} {name} is empty"
            for variant in variants:  # a misspelt key is refused (gvcr.config)
                cfg = load_config(path, overrides={rung: variant})
                for k, v in variant.items():
                    if (rung, k) in SWITCHES and v is False:  # switched off: left out
                        assert k not in cfg[rung]
                    else:
                        assert cfg[rung][k] == v
                if rung == "content":  # and a value its module would refuse at the first pass
                    from gvcr.m2 import content

                    content.logq_mode(cfg[rung])
                    content.prior_betas(cfg[rung])
                if rung == "genret" and "dec_layers" in variant:
                    assert 1 <= variant["dec_layers"] != cfg[rung]["layers"]


def test_the_search_settings_are_optional_keys_and_the_skip_is_a_switch():
    from gvcr.m2.runs import rung_config

    path = "configs/m2.toml"
    plain = load_config(path)
    for rung, key, value in (("content", "prior_betas", [0, 1]), ("content", "query_skip", True),
                             ("genret", "dec_layers", 8), ("sasrec", "matmul_precision", "high")):  # fmt: skip
        assert key not in plain[rung]
        changed = load_config(path, overrides={rung: {key: value}})
        assert changed[rung][key] == value
        assert rung_config(changed, rung)[0] != rung_config(plain, rung)[0]
    # The beta a later seed reports at is a key, and no part of the configuration.
    fixed = load_config(path, overrides={"content": {"prior_betas": [0, 1], "prior_beta": 1}})
    grid = load_config(path, overrides={"content": {"prior_betas": [0, 1]}})
    assert fixed["content"]["prior_beta"] == 1
    assert rung_config(fixed, "content")[0] == rung_config(grid, "content")[0]
    # Switched off, the skip leaves the configuration as it was; it takes booleans only.
    off = load_config(path, overrides={"content": {"query_skip": False}})
    assert "query_skip" not in off["content"]
    assert rung_config(off, "content")[0] == rung_config(plain, "content")[0]
    with pytest.raises(ValueError, match="switch"):
        load_config(path, overrides={"content": {"query_skip": "yes"}})


def test_the_content_towers_correction_is_an_optional_key():
    from gvcr.m2.runs import rung_config

    plain = load_config("configs/m2.toml")
    assert "logq" not in plain["content"]  # left out: the correction per sampler, the old hash
    changed = load_config("configs/m2.toml", overrides={"content": {"logq": "mixture"}})
    assert changed["content"]["logq"] == "mixture"
    assert rung_config(changed, "content")[0] != rung_config(plain, "content")[0]
    with pytest.raises(KeyError, match="content.logQ"):
        load_config("configs/m2.toml", overrides={"content": {"logQ": "mixture"}})
    with pytest.raises(KeyError, match="sasrec.logq"):  # the key belongs to one section
        load_config("configs/m2.toml", overrides={"sasrec": {"logq": "mixture"}})


@pytest.mark.parametrize("value", ["False", "True", "1", "0"])
def test_a_switch_takes_true_or_false_and_off_is_left_out(value):
    from gvcr.config import parse_overrides

    switch = "two_tower.reject_session_targets"
    on = load_config("configs/m1.toml", overrides=parse_overrides([f"{switch}=true"]))
    off = load_config("configs/m1.toml", overrides=parse_overrides([f"{switch}=false"]))
    assert on["two_tower"]["reject_session_targets"] is True
    assert "reject_session_targets" not in off["two_tower"]  # off has one form, so one hash
    with pytest.raises(ValueError, match="switch"):  # a typed True or False arrives as a string
        load_config("configs/m1.toml", overrides=parse_overrides([f"{switch}={value}"]))


@pytest.mark.parametrize("value", ["false", '"yes"'])
def test_a_switch_in_the_configuration_file_is_checked_too(tmp_path, value):
    line = "reject_session_targets = true"
    with open("configs/m1.toml") as f:
        text = f.read()
    assert line in text
    path = tmp_path / "m1.toml"
    path.write_text(text.replace(line, f"reject_session_targets = {value}"))
    if value == "false":
        assert "reject_session_targets" not in load_config(path)["two_tower"]
    else:
        with pytest.raises(ValueError, match="switch"):
            load_config(path)


def test_a_smoke_run_of_home_and_kitchen_uses_the_stand_in_and_results_of_its_own():
    home = load_config("configs/m2_home_and_kitchen.toml", smoke=True)
    assert home["data"]["category"] == "Video_Games"  # Video_Games' stand-in
    assert home["paths"] == {"data_dir": "data/m2/smoke", "results_dir": "results/smoke/m2_home"}
    assert home["eval"]["select_on_tenth"] and home["genret"]["max_steps"] == 6  # tiny models
    assert home["_source"][-2:] == [
        "configs/m2_smoke.toml",
        "configs/m2_home_and_kitchen_smoke.toml",
    ]
