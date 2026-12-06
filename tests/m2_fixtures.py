"""Synthetic split files in the official format (docs/design.md, 8.2), for milestone 2's tests."""

from __future__ import annotations

from pathlib import Path

from gvcr.m2.data import PERIODS

VALID_START = 1_000
TEST_START = 2_000
HEADER = "user_id,parent_asin,rating,timestamp,history"


def synthetic_sequences(n_users: int = 10, n_items: int = 8, per_user: int = 6) -> dict:
    """User id -> [(parent_asin, ts)], in the official order (timestamps never decrease).

    User u reviews items u, u+1, ..., u+per_user-1 (mod n_items), so every user has per_user rows
    and every item at least 5 (a 5-core, as the official files are). Timestamps spread over the
    three periods, with one tie per user."""
    sequences = {}
    for u in range(n_users):
        user_id = f"U{u:03d}"
        ts = 100 * u
        rows = []
        for j in range(per_user):
            item = f"I{(u + j) % n_items:03d}"
            rows.append((item, ts))
            if j != 1:  # rows 1 and 2 share a timestamp
                ts += 300 + 37 * ((u * 7 + j) % 5)
        sequences[user_id] = rows
    # Two items that first occur late, five users each (a 5-core): N_VALID in the validation
    # period, N_TEST in the test period. Neither has a training row.
    late = [user_id for user_id, rows in sequences.items() if rows[-1][1] < 1_900][:5]
    assert len(late) == 5
    for k, user_id in enumerate(late):
        sequences[user_id] += [("N_VALID", 1_900 + k), ("N_TEST", 2_500 + k)]
    return sequences


def period_of(ts: int) -> str:
    if ts >= TEST_START:
        return "test"
    if ts >= VALID_START:
        return "valid"
    return "train"


def official_lines(sequences: dict) -> dict[str, list[str]]:
    """The three files' rows, written as the dataset authors' timestamp_split.py writes them."""
    lines: dict[str, list[str]] = {p: [] for p in PERIODS}
    for user_id, rows in sequences.items():
        for i, (item, ts) in enumerate(rows):
            history = " ".join(asin for asin, _ in rows[:i])
            lines[period_of(ts)].append(f"{user_id},{item},5.0,{ts},{history}")
    return lines


def write_split_files(data_dir: Path, lines: dict[str, list[str]], category: str = "Video_Games"):
    folder = Path(data_dir) / "hf" / "benchmark" / "5core" / "timestamp_w_his"
    folder.mkdir(parents=True, exist_ok=True)
    for period in PERIODS:
        text = "\n".join([HEADER, *lines[period]]) + "\n"
        (folder / f"{category}.{period}.csv").write_text(text)


def m2_config(data_dir: Path, results_dir: Path, cap: int = 3) -> dict:
    return {
        "paths": {"data_dir": str(data_dir), "results_dir": str(results_dir)},
        "data": {"category": "Video_Games"},
        "split": {"valid_start_ms": VALID_START, "test_start_ms": TEST_START},
        "eval": {"history_cap": cap, "ks": [1, 3], "select": "ndcg@1", "case_chunk": 4},
        "_git": {"commit": "abc1234", "dirty": False},
        "_source": ["test"],
        "smoke": False,
    }
