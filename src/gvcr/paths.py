"""File locations, all derived from [paths] in the configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    data: Path
    results: Path

    @classmethod
    def from_config(cls, cfg: dict) -> Paths:
        return cls(Path(cfg["paths"]["data_dir"]), Path(cfg["paths"]["results_dir"]))

    # Inputs written by scripts/download_data.sh
    @property
    def raw_train(self) -> Path:
        return self.data / "raw" / "otto-recsys-train.jsonl"

    @property
    def raw_kaggle_test(self) -> Path:
        return self.data / "raw" / "competition" / "test.jsonl"

    @property
    def raw_test_full(self) -> Path:
        return self.data / "heldout" / "otto-recsys-test.jsonl"

    # Event tables
    @property
    def train(self) -> Path:
        return self.data / "processed" / "train.parquet"

    @property
    def kaggle_test(self) -> Path:
        return self.data / "processed" / "kaggle_test.parquet"

    @property
    def test_full(self) -> Path:
        """Held-out: read only through gvcr.heldout."""
        return self.data / "heldout" / "test_full.parquet"

    @property
    def stats(self) -> Path:
        return self.data / "processed" / "stats.json"

    @property
    def valid(self) -> Path:
        return self.data / "processed" / "valid"

    @property
    def cache(self) -> Path:
        return self.data / "processed" / "cache"

    @property
    def submissions(self) -> Path:
        return self.data / "submissions"
