"""The smoke stand-in of milestone 2 holds training rows only (gvcr.m2.smoke)."""

import numpy as np
import polars as pl
from m2_fixtures import (
    VALID_START,
    m2_config,
    official_lines,
    synthetic_sequences,
    write_split_files,
)

from gvcr.m2.data import M2Paths, convert
from gvcr.m2.harness import check_layout, load_dataset
from gvcr.m2.smoke import make_smoke_data


def test_stand_in_holds_training_rows_split_again(tmp_path):
    write_split_files(tmp_path / "real", official_lines(synthetic_sequences()))
    real = m2_config(tmp_path / "real", tmp_path / "real_results")
    convert(real)
    smoke = m2_config(tmp_path / "smoke", tmp_path / "smoke_results")
    smoke |= {
        "smoke": True,
        "smoke_data": {"source_data_dir": str(tmp_path / "real"), "user_buckets": 2},
        "split": {"valid_start_ms": 400, "test_start_ms": 700},  # inside the training period
    }
    record = make_smoke_data(smoke)
    paths = M2Paths.from_config(smoke)
    inter = pl.read_parquet(paths.interactions)
    users = pl.read_parquet(paths.users)

    real_inter = pl.read_parquet(M2Paths.from_config(real).interactions)
    real_users = pl.read_parquet(M2Paths.from_config(real).users)
    assert inter["ts"].max() < VALID_START  # real training rows only
    assert 0 < users.height < real_users.height  # a sample of the users
    expected_period = np.where(inter["ts"] < 400, 0, np.where(inter["ts"] < 700, 1, 2))
    assert (inter["period"].to_numpy() == expected_period).all()
    assert set(inter["period"].unique()) == {0, 1, 2}
    check_layout(inter["user"].to_numpy(), inter["pos"].to_numpy())
    # A sampled user keeps every training row, in order.
    kept = set(users["user_id"])
    n_train = real_inter.join(real_users, on="user").filter(
        (pl.col("period") == 0) & pl.col("user_id").is_in(kept)
    )
    assert inter.height == n_train.height == record["rows"]
    load_dataset(smoke, allow_heldout=True)  # the harness accepts it
