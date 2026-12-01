"""Popularity and co-visitation + rules: validation scores or a Kaggle submission.

    uv run python scripts/run_covisit.py valid  [--dev] [--no-pad]
    uv run python scripts/run_covisit.py kaggle [--no-pad]

valid   Statistics from the cut training sessions plus the visible validation events
        (competition setting, decision 4.3-a); scores written to results/valid/.
kaggle  Statistics from all training events plus the visible Kaggle test events (refit on the
        full four weeks, decision 4.3-b); writes data/submissions/covisit*.csv.

--dev uses the fixed 10% development subsample (decision 4.2-b); its numbers are not reported.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import polars as pl

from gvcr.covisit import SPECS, build_matrix_chunked, to_seconds
from gvcr.data import TYPE_NAMES
from gvcr.metrics import ndcg_at_k, recall_at_k
from gvcr.rules import covisit_predictions, popular, popularity_predictions
from gvcr.split import dev_subsample

DATA = Path("data")


def git_commit() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "src", "scripts"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def build_matrices(allowed: pl.LazyFrame, out_dir: Path) -> dict[str, pl.DataFrame]:
    matrices = {}
    for name, spec in SPECS.items():
        path = out_dir / f"{name}.parquet"
        if not path.exists():
            t = time.time()
            rows = build_matrix_chunked(allowed, spec, path, out_dir / "_work", n_session_chunks=64)
            print(f"{name}: {rows:,} rows in {time.time() - t:.0f}s")
        matrices[name] = pl.read_parquet(path)
    return matrices


def to_submission(pred: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for t in TYPE_NAMES:
        parts.append(
            pred.select(
                session_type=pl.col("session").cast(pl.String) + f"_{t}",
                labels=pl.col(t).cast(pl.List(pl.String)).list.join(" "),
            )
        )
    return pl.concat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["valid", "kaggle"])
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--no-pad", action="store_true")
    args = parser.parse_args()

    if args.mode == "valid":
        base = DATA / "processed" / "valid"
        history_path = base / "valid_visible.parquet"
        allowed = pl.concat(
            [pl.scan_parquet(base / "train.parquet"), pl.scan_parquet(history_path)]
        )
        matrix_dir = base / "covisit"
    else:
        history_path = DATA / "processed" / "kaggle_test.parquet"
        allowed = pl.concat(
            [pl.scan_parquet(DATA / "processed" / "train.parquet"), pl.scan_parquet(history_path)]
        )
        matrix_dir = DATA / "processed" / "covisit_full"

    allowed = to_seconds(allowed)
    history = to_seconds(pl.read_parquet(history_path))
    matrices = build_matrices(allowed, matrix_dir)

    pad_clicks = [] if args.no_pad else popular(history, 0)
    pad_orders = [] if args.no_pad else popular(history, 2)
    full_history = history
    sessions = history.select("session").unique().sort("session")
    if args.dev:
        sessions = dev_subsample(sessions)
        history = history.join(sessions, on="session")

    t = time.time()
    preds = {
        "popularity": popularity_predictions(sessions, full_history),
        "covisit_rules" + ("_nopad" if args.no_pad else ""): covisit_predictions(
            history, matrices, pad_clicks, pad_orders
        ),
    }
    print(f"predictions in {time.time() - t:.0f}s")

    if args.mode == "kaggle":
        out = DATA / "submissions"
        out.mkdir(parents=True, exist_ok=True)
        for name, pred in preds.items():
            path = out / f"{name}-{git_commit()}.csv"
            to_submission(pred).write_csv(path)
            print(f"wrote {path}")
        return

    labels = pl.read_parquet(DATA / "processed" / "valid" / "valid_labels.parquet")
    labels = labels.join(sessions, on="session")
    meta = {
        "commit": git_commit(),
        "hardware": f"{platform.machine()} {platform.system()} {platform.release()}",
        "data": "OTTO otto/recsys-dataset v1; validation split 7 days, seed 42",
        "subsample": "dev 10%" if args.dev else "full",
        "sessions": labels.height,
    }
    results = {}
    for name, pred in preds.items():
        results[name] = {"recall@20": recall_at_k(labels, pred), "ndcg@20": ndcg_at_k(labels, pred)}
        print(name, json.dumps(results[name]))
    if not args.dev:
        out = Path("results") / "valid"
        out.mkdir(parents=True, exist_ok=True)
        for name, r in results.items():
            (out / f"{name}.json").write_text(json.dumps({**meta, **r}, indent=2) + "\n")


if __name__ == "__main__":
    main()
