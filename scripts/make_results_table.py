"""Regenerate the README results tables from the result files of a milestone.

    uv run python scripts/make_results_table.py [--milestone m1|m2]

m1: results/m1/ (same as notebooks/m1_07_results_table.ipynb; logic: gvcr.report).
m2: results/m2/: the data counts against SpecGR's Table A2, the ladder on validation as frozen
in configs/m2.toml, and every test-period evaluation (logic: gvcr.m2.report).
Only results produced at a clean commit (no uncommitted changes in src/, scripts/, configs/)
and outside smoke runs count.
"""

import argparse
from pathlib import Path

from gvcr.config import load_config
from gvcr.report import m1_tables, to_markdown, update_readme

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--milestone", default="m1", choices=["m1", "m2"])
args = parser.parse_args()

if args.milestone == "m1":
    tables = m1_tables(load_config("configs/m1.toml"))
else:
    from gvcr.m2.report import m2_tables

    tables = m2_tables(load_config("configs/m2.toml"))
for block, table in tables.items():
    print(f"{block}:\n{to_markdown(table)}\n")
    update_readme(Path("README.md"), table, block)
