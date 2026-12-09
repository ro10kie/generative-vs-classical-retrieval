"""Home_and_Kitchen's configuration file against the records it produced (docs/design.md, 8.11):
the frozen sections name the final configurations, and every row of the rounds still names the
configuration it named when it ran."""

import tomllib
from pathlib import Path

import pytest

from gvcr.config import load_config
from gvcr.m2 import runs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/m2_home_and_kitchen.toml"
# The final configurations of 8.11-l and 8.11-m, by the hash their checkpoints and records carry.
FINAL = {"sasrec": "42645f98a3", "content": "980021a9d4", "genret": "ea6c24f00b"}
# Rows whose run wrote no validation record: the 2,000 steps at width 512 were read from the
# run's logged lines, because its launcher had ended (8.11-l).
WITHOUT_A_RECORD = {("genret", "pilot_width", 0)}


@pytest.fixture
def home(monkeypatch):
    monkeypatch.chdir(ROOT)  # the file names its parent and its folders from the repository's root
    return load_config(CONFIG)


def _record(cfg: dict, section: str, seed: int) -> Path:
    key = runs.rung_config(cfg, section)[0]
    folder = Path(cfg["paths"]["results_dir"]) / "valid"
    return folder / f"{runs.family(section)}-{key}-seed{seed}.json"


def test_the_frozen_sections_name_the_final_configurations_and_their_three_seeds(home):
    assert {s: runs.rung_config(home, s)[0] for s in FINAL} == FINAL
    for section in FINAL:
        assert [int(s) for s in home[section]["seeds"]] == [0, 1, 2]
        for seed in (0, 1, 2):
            assert _record(home, section, seed).exists(), (section, seed)
    plan = runs.final_test_plan(home)
    assert list(plan) == ["popularity", "covisit", "sasrec", "content", "genret", "text_neighbours"]
    for rung in ("popularity", "covisit", "text_neighbours"):
        assert (Path(home["paths"]["results_dir"]) / "valid" / f"{rung}-{plan[rung]}.json").exists()


def test_what_the_final_lists_add_is_what_each_seed_0_chose_on_validation(home):
    """8.11-m and 8.11-n: read from the records, never typed, and every seed validated with it."""
    assert runs.planned_scoring(home, runs.final_test_plan(home)) == {
        "sasrec": {"window": {"days": 365, "beta": 0.25}},
        "content": {"prior": {"days": 365, "beta": 0.5}},
        "genret": {"window": {"days": 365, "beta": 0.5, "beams": 200}},
    }
    assert not {"window_beta", "window_beams", "prior_beta"} & {
        key for section in FINAL for key in home[section]
    }


def test_every_row_of_the_rounds_still_names_the_run_it_named(home, monkeypatch):
    """A round's row is a set of overrides on top of the rung's section. The freeze changed the
    sections, so each row restates what it differs in: its configuration, and so the name of
    its records, is the one it had when it ran."""
    monkeypatch.chdir(ROOT)
    rounds = tomllib.loads(Path(CONFIG).read_text())["rounds"]
    assert set(rounds) == set(FINAL)
    named, missing = set(), []
    for rung, by_name in rounds.items():
        for name, rows in by_name.items():
            for index, row in enumerate(rows):
                cfg = load_config(CONFIG, overrides={rung: row})
                named.add((rung, runs.rung_config(cfg, rung)[0]))
                has_record = _record(cfg, rung, 0).exists()
                if has_record == ((rung, name, index) in WITHOUT_A_RECORD):
                    missing.append((rung, name, index))
    assert not missing
    # The final configuration of each rung is a row of its rounds, and no two rows are one run.
    assert {(rung, key) for rung, key in FINAL.items()} <= named
    assert len(named) == sum(len(rows) for by_name in rounds.values() for rows in by_name.values())
