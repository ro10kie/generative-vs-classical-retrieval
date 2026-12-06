"""Conversion of the official split files and the checks of docs/design.md, 8.3-a."""

import hashlib
import json

import polars as pl
import pytest
from m2_fixtures import (
    TEST_START,
    VALID_START,
    m2_config,
    official_lines,
    period_of,
    synthetic_sequences,
    write_split_files,
)

from gvcr.m2.data import PERIODS, M2Paths, convert, item_text_counts
from gvcr.m2.download import PinnedFile, verify


def _cfg(tmp_path):
    return m2_config(tmp_path / "data", tmp_path / "results")


def _convert(tmp_path, lines):
    write_split_files(tmp_path / "data", lines)
    return convert(_cfg(tmp_path))


def test_well_formed_files_convert_to_the_official_order(tmp_path):
    seqs = synthetic_sequences()
    record = _convert(tmp_path, official_lines(seqs))
    assert set(record["checks_failed_rows"].values()) == {0}
    paths = M2Paths.from_config(_cfg(tmp_path))
    users = pl.read_parquet(paths.users)
    items = pl.read_parquet(paths.items)
    inter = pl.read_parquet(paths.interactions)

    # Users and items are numbered in the order of their id strings.
    assert users["user_id"].to_list() == sorted(seqs)
    asins = sorted({asin for rows in seqs.values() for asin, _ in rows})
    assert items["parent_asin"].to_list() == asins
    assert items["item"].to_list() == list(range(len(asins)))

    # Every user's rows, in the official order, with positions 0..n-1 and the file's period.
    asin = dict(zip(items["item"], items["parent_asin"], strict=True))
    for user_index, user_id in enumerate(users["user_id"]):
        rows = inter.filter(pl.col("user") == user_index).sort("pos")
        expected = seqs[user_id]
        assert rows["pos"].to_list() == list(range(len(expected)))
        assert [asin[i] for i in rows["item"]] == [a for a, _ in expected]
        assert rows["ts"].to_list() == [t for _, t in expected]
        assert rows["period"].to_list() == [PERIODS.index(period_of(t)) for _, t in expected]
    assert inter.height == sum(len(r) for r in seqs.values())

    # Per item: first interaction, its period, training rows, all rows.
    for row in items.iter_rows(named=True):
        times = [t for rows in seqs.values() for a, t in rows if a == row["parent_asin"]]
        assert row["first_ts"] == min(times)
        assert row["first_period"] == PERIODS.index(period_of(min(times)))
        assert row["train_rows"] == sum(t < VALID_START for t in times)
        assert row["rows"] == len(times)
    late = items.filter(pl.col("parent_asin").str.starts_with("N_"))
    assert late["train_rows"].to_list() == [0, 0]
    assert late["first_period"].to_list() == [2, 1]  # N_TEST, N_VALID


def _corrupt(lines, period, index, fn):
    out = {p: list(v) for p, v in lines.items()}
    out[period][index] = fn(out[period][index])
    return out


def _fields(line):
    return line.split(",")


def _swap_history(line):
    user, item, rating, ts, history = _fields(line)
    parts = history.split(" ")
    parts[0], parts[1] = parts[1], parts[0]
    return ",".join([user, item, rating, ts, " ".join(parts)])


def _first_with_history(lines, period, n):
    return next(i for i, line in enumerate(lines[period]) if len(_fields(line)[4].split()) >= n)


@pytest.mark.parametrize(
    "check, corrupt",
    [
        (
            "history_not_earlier_rows",
            lambda lines: _corrupt(
                lines, "train", _first_with_history(lines, "train", 2), _swap_history
            ),
        ),
        (
            "ts_outside_file_period",
            # A training row moved to the validation file.
            lambda lines: {
                "train": lines["train"][1:],
                "valid": [lines["train"][0], *lines["valid"]],
                "test": lines["test"],
            },
        ),
        (
            "ts_decreasing_along_user",
            # The last row of a user gets a timestamp before its predecessor's (same period).
            lambda lines: _corrupt(
                lines,
                "valid",
                _first_with_history(lines, "valid", 5),
                lambda line: ",".join([*_fields(line)[:3], str(VALID_START), _fields(line)[4]]),
            ),
        ),
    ],
)
def test_each_check_catches_its_fault(tmp_path, check, corrupt):
    lines = corrupt(official_lines(synthetic_sequences()))
    write_split_files(tmp_path / "data", lines)
    with pytest.raises(ValueError, match=f"'{check}': [1-9]"):
        convert(_cfg(tmp_path))
    assert not M2Paths.from_config(_cfg(tmp_path)).interactions.exists()


def test_a_missing_row_breaks_positions_and_histories(tmp_path):
    seqs = synthetic_sequences()
    lines = official_lines(seqs)
    dropped = next(
        line for line in lines["train"] if line.startswith("U000,") and line.split(",")[4]
    )
    lines["train"].remove(dropped)
    write_split_files(tmp_path / "data", lines)
    with pytest.raises(ValueError, match="'positions_not_0_to_n': [1-9]"):
        convert(_cfg(tmp_path))


def test_a_repeated_pair_and_a_short_user_are_caught(tmp_path):
    seqs = synthetic_sequences()
    # User U009 reviews its first item again, later, with a correct history.
    seqs["U009"] = [*seqs["U009"], (seqs["U009"][0][0], TEST_START + 900)]
    # A user with four rows.
    seqs["U999"] = [("I000", 10), ("I001", 20), ("I002", 30), ("I003", 40)]
    write_split_files(tmp_path / "data", official_lines(seqs))
    with pytest.raises(ValueError) as err:
        convert(_cfg(tmp_path))
    assert "'repeated_user_item_pairs': 1" in str(err.value)
    assert "'users_below_5_rows': 1" in str(err.value)


def test_item_text_counts_blank_fields_as_missing(tmp_path):
    records = [
        {"parent_asin": "A", "title": "T", "description": ["d"], "features": [],
         "categories": ["c"], "details": {"x": 1}},
        {"parent_asin": "B", "title": "  ", "description": ["", " "], "features": ["f"],
         "categories": []},
        {"parent_asin": "Z", "title": "not in the catalogue", "description": ["d"],
         "features": [], "categories": []},
    ]  # fmt: skip
    meta = tmp_path / "meta.jsonl"
    meta.write_text("".join(json.dumps(r) + "\n" for r in records))
    items = pl.DataFrame({"parent_asin": ["A", "B", "C"], "train_rows": [1, 0, 2]})
    out = item_text_counts(meta, items)
    assert out["meta_records"] == 3
    assert out["all_items"] == {
        "items": 3,
        "has_record": 2,
        "has_title": 1,
        "has_description": 1,
        "has_title_and_description": 1,
        "has_features": 1,
        "has_categories": 1,
    }
    assert out["items_without_training_row"]["items"] == 1
    assert out["items_without_training_row"]["has_features"] == 1


def test_download_verification_rejects_a_changed_file(tmp_path):
    path = tmp_path / "f.csv"
    path.write_bytes(b"abc")
    good = PinnedFile("f.csv", 3, hashlib.sha256(b"abc").hexdigest())
    verify(path, good)
    with pytest.raises(ValueError, match="bytes"):
        verify(path, PinnedFile("f.csv", 4, good.sha256))
    with pytest.raises(ValueError, match="sha256"):
        verify(path, PinnedFile("f.csv", 3, hashlib.sha256(b"abd").hexdigest()))
