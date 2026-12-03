"""Configuration files: one TOML file per milestone, plus an optional smoke overlay.

Scripts and notebooks both call `load_config`, so a run started from either uses the same values.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

SMOKE_OVERLAY = {"configs/m1.toml": "configs/m1_smoke.toml"}
# Override paths that may be absent from the configuration file.
OPTIONAL_KEYS = {("eval", "setting"), ("gbdt", "n_tower"), ("two_tower", "reject_session_targets")}
# Optional keys that are switches: absent means off, so the only value an override may give is
# true. A capitalised True or False would arrive as a (truthy) string, and an explicit false would
# give the configuration a second hash for the same settings.
SWITCHES = {("two_tower", "reject_session_targets")}
FREE_SECTIONS = {"_git", "paths"}


def _merge(base: dict, overlay: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, smoke: bool = False, overrides: dict | None = None) -> dict:
    """Read a configuration; with `smoke`, merge its smoke overlay on top; then `overrides`.

    The returned dict records where it came from under the key `_source`.
    """
    path = Path(path)
    cfg = tomllib.loads(path.read_text())
    sources = [path.as_posix()]
    if smoke:
        overlay = Path(SMOKE_OVERLAY[path.as_posix()])
        cfg = _merge(cfg, tomllib.loads(overlay.read_text()))
        sources.append(overlay.as_posix())
    if overrides:
        _check_keys(cfg, overrides)
        cfg = _merge(cfg, overrides)
        sources.append("overrides")
    cfg["_source"] = sources
    cfg["smoke"] = bool(smoke)
    return cfg


def config_hash(*sections: Any) -> str:
    """Short stable hash of configuration values (dict key order does not matter)."""
    blob = json.dumps(sections, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def _check_keys(base: dict, overrides: dict, prefix: tuple = ()) -> None:
    """Every overridden key must exist in the configuration, so a misspelt key fails instead of
    silently creating a setting nothing reads."""
    for key, value in overrides.items():
        path = (*prefix, key)
        if not prefix and key in FREE_SECTIONS:
            continue
        if path in SWITCHES and value is not True:
            raise ValueError(f"{'.'.join(path)} is a switch: set it to true or leave it out")
        if path in OPTIONAL_KEYS:
            continue
        if not isinstance(base, dict) or key not in base:
            raise KeyError(f"unknown configuration key {'.'.join(path)}")
        if isinstance(value, dict):
            _check_keys(base[key], value, path)


def parse_overrides(items: list[str]) -> dict:
    """`section.key=value` strings -> a nested overrides dict. Values are parsed as TOML values
    (numbers, booleans, quoted strings, arrays); anything else is kept as a string."""
    out: dict = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override {item!r} is not SECTION.KEY=VALUE")
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        node = out
        *parents, last = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    return out
