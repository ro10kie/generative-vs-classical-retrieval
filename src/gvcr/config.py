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

SMOKE_OVERLAY = {  # merged in this order on top of the configuration
    "configs/m1.toml": ["configs/m1_smoke.toml"],
    "configs/m2.toml": ["configs/m2_smoke.toml"],
    "configs/m2_home_and_kitchen.toml": [
        "configs/m2_smoke.toml",
        "configs/m2_home_and_kitchen_smoke.toml",
    ],
}
# Override paths that may be absent from the configuration file.
OPTIONAL_KEYS = {
    ("eval", "setting"),
    ("gbdt", "n_tower"),
    ("two_tower", "reject_session_targets"),
    ("content", "logq"),  # absent: the correction per sampler (gvcr.m2.content)
    ("sasrec", "matmul_precision"),  # absent: float32 products (gvcr.m2.sasrec)
    ("genret", "dec_layers"),  # absent: as many decoder layers as encoder layers (gvcr.m2.genret)
    ("genret", "tokenizer"),  # absent: residual k-means; "rqvae": the RQ-VAE of 8.12-f
    ("genret", "rqvae"),  # the RQ-VAE's settings, with tokenizer = "rqvae"
    ("genret", "image"),  # absent: text vectors alone; an image encoder: text and image (8.12-g)
    ("content", "prior_betas"),  # absent: no prior in the score (gvcr.m2.content, 8.11-e)
    ("content", "prior_beta"),  # absent: a run reports at its own best β
    ("content", "query_skip"),  # a switch: the query plus the last history item's vector
}
# Optional keys that are switches: absent means off. A switch takes true or false, as booleans (a
# capitalised True or False would arrive as a string). False is removed once the configuration is
# merged, so a switched-off configuration has one hash whether the switch is written or not.
SWITCHES = {("two_tower", "reject_session_targets"), ("content", "query_skip")}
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
    A file whose top-level key `extends` names another configuration file holds only what
    differs from it: that file is read first and this one merged on top.

    The returned dict records where it came from under the key `_source`.
    """
    path = Path(path)
    cfg = tomllib.loads(path.read_text())
    sources = [path.as_posix()]
    base = cfg.pop("extends", None)
    if base is not None:
        parent = tomllib.loads(Path(base).read_text())
        if "extends" in parent:
            raise ValueError(f"{base} extends another file itself: one level only")
        cfg = _merge(parent, cfg)
        sources = [Path(base).as_posix(), *sources]
    if smoke:
        for name in SMOKE_OVERLAY[path.as_posix()]:
            overlay = Path(name)
            cfg = _merge(cfg, tomllib.loads(overlay.read_text()))
            sources.append(overlay.as_posix())
    if overrides:
        _check_keys(cfg, overrides)
        cfg = _merge(cfg, overrides)
        sources.append("overrides")
    _drop_switches_that_are_off(cfg)
    cfg["_source"] = sources
    cfg["smoke"] = bool(smoke)
    return cfg


def config_hash(*sections: Any) -> str:
    """Short stable hash of configuration values (dict key order does not matter)."""
    blob = json.dumps(sections, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def _drop_switches_that_are_off(cfg: dict) -> None:
    """Remove every switch set to false, from the file or an override (see SWITCHES)."""
    for section, key in SWITCHES:
        node = cfg.get(section)
        if not isinstance(node, dict) or key not in node:
            continue
        if node[key] is False:
            del node[key]
        elif node[key] is not True:
            raise ValueError(f"{section}.{key} is a switch: set it to true or false")


def _check_keys(base: dict, overrides: dict, prefix: tuple = ()) -> None:
    """Every overridden key must exist in the configuration, so a misspelt key fails instead of
    silently creating a setting nothing reads."""
    for key, value in overrides.items():
        path = (*prefix, key)
        if not prefix and key in FREE_SECTIONS:
            continue
        if path in SWITCHES and not isinstance(value, bool):
            raise ValueError(f"{'.'.join(path)} is a switch: set it to true or false")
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
