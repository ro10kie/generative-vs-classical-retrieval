"""The data record's cross-checks: histories against the official files, and the item order."""

import polars as pl
import pytest
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2.data import M2Paths, convert
from gvcr.m2.harness import load_dataset
from gvcr.m2.prepare import history_check, item_order


@pytest.fixture
def paths(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=3)
    convert(cfg)
    return cfg, M2Paths.from_config(cfg)


def test_histories_match_the_official_column(paths):
    cfg, p = paths
    out = history_check(p, load_dataset(cfg, allow_heldout=True), 3)
    for block in out.values():
        assert block["cases"] == block["file_rows_with_history"] == block["matched"]
        assert block["mismatches"] == 0
    assert sum(b["cases"] for b in out.values()) > 0


def test_a_wrong_item_mapping_is_caught(paths):
    cfg, p = paths
    items = pl.read_parquet(p.items)
    asins = items["parent_asin"].to_list()
    asins[0], asins[1] = asins[1], asins[0]  # two items' ids swapped in the item table
    items.with_columns(pl.Series("parent_asin", asins)).write_parquet(p.items)
    out = history_check(p, load_dataset(cfg, allow_heldout=True), 3)
    assert sum(b["mismatches"] for b in out.values()) > 0


def test_item_order_measures():
    items = pl.DataFrame(
        {
            "item": [2, 0, 3, 1],  # a hash order
            "parent_asin": ["A", "B", "C", "D"],  # string order follows first_ts
            "first_ts": [1, 2, 3, 4],
            "train_rows": [3, 2, 1, 0],
        }
    )
    out = item_order(items)
    assert out["spearman_first_ts_asin_order"] == pytest.approx(1.0)
    assert out["share_without_training_row_first_half_of_asin_order"] == 0.0


def test_prepare_refuses_histories_that_differ():
    from gvcr.m2.prepare import require_histories_match

    good = {"valid": {"cases": 3, "file_rows_with_history": 3, "matched": 3, "mismatches": 0}}
    require_histories_match(good)
    with pytest.raises(ValueError, match="differ"):
        require_histories_match({"valid": {**good["valid"], "mismatches": 1}})
    with pytest.raises(ValueError, match="differ"):
        require_histories_match({"valid": {**good["valid"], "matched": 2}})  # a dropped case


def test_prepare_hands_its_reads_of_the_test_period_to_the_given_log(paths):
    from gvcr.m2.heldout import read_log
    from gvcr.m2.prepare import prepare

    cfg, m2_paths = paths
    m2_paths.meta_file.parent.mkdir(parents=True, exist_ok=True)
    m2_paths.meta_file.write_text(
        '{"parent_asin": "I000", "title": "t", "features": [], "description": [], "categories": []}\n'
    )
    reads = []
    record = prepare(cfg, log=reads.append)
    assert len(reads) == 2 and reads[0].startswith("case counts")
    assert read_log(cfg) == []  # nothing appended to this log: the caller logs them
    assert record["history_check"] is not None
    prepare(cfg)  # by default each read goes to the held-out log
    assert [e["what"] for e in read_log(cfg)] == reads


def test_history_lengths_count_what_each_cap_cuts():
    import numpy as np

    from gvcr.m2.harness import Dataset
    from gvcr.m2.prepare import history_lengths

    # one user: rows at positions 0..5, the last two in validation; another: 0..2 in training
    pos = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2], dtype=np.int32)
    period = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0], dtype=np.int8)
    ds = Dataset(np.zeros(9, np.int32), np.zeros(9, np.int32), np.zeros(9, np.int64), pos, period,
                 np.ones(1, np.int32), np.zeros(1, np.int8))  # fmt: skip
    out = history_lengths(ds, (2, 4))
    assert out["train"]["cases"] == 5 and out["train"]["max"] == 3  # positions 1, 2, 3, 1, 2
    assert out["train"]["cut"]["2"] == {
        "cases": 1, "share_of_cases": 0.2, "share_of_history_items_left_out": 1 / 9,
    }  # fmt: skip
    assert out["valid"]["cut"]["4"]["cases"] == 1 and "test" not in out  # positions 4 and 5
