"""Access to held-out data with public labels (docs/design.md, section 4.5).

Everything that reads the full test week or sends a Kaggle submission goes through this module.
Each such function takes `allow_heldout`, which defaults to False and must be passed explicitly,
and every use is appended to <results_dir>/heldout_log.jsonl. In smoke runs the paths point at
stand-in files built from training sessions (gvcr.smoke), so the real test week is never read.
"""

from __future__ import annotations

import json

import polars as pl

from gvcr.data import read_events
from gvcr.paths import Paths
from gvcr.provenance import provenance


class HeldoutAccessError(RuntimeError):
    pass


def require(allow_heldout: bool, what: str) -> None:
    if not allow_heldout:
        raise HeldoutAccessError(
            f"{what} uses held-out data with public labels (docs/design.md, section 4.5). "
            "Pass allow_heldout=True only for a configuration frozen on validation."
        )


def log_use(cfg: dict, kind: str, record: dict) -> dict:
    """Append one held-out use to the log and print the fields WORKLOG.md needs."""
    entry = {"kind": kind, **provenance(cfg, seed=None), **record}
    path = Paths.from_config(cfg).results / "heldout_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    print(f"logged to {path}; add to WORKLOG.md: {json.dumps(entry, default=str)}")
    return entry


def read_test_full(cfg: dict, allow_heldout: bool = False) -> pl.DataFrame:
    """The full test week (organizers' click-only protocol, section 4.4)."""
    require(allow_heldout, "read_test_full")
    events = read_events(Paths.from_config(cfg).test_full).collect()
    log_use(cfg, "test_full_read", {"events": events.height})
    return events
