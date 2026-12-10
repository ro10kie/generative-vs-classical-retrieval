"""Regenerate the results tables from the result files of a milestone: every table in
docs/results.md, and the headline ones again in README.md.

    uv run python scripts/make_results_table.py [--milestone m1|m2]

m1: results/m1/ (same as notebooks/m1_07_results_table.ipynb; logic: gvcr.report).
m2: results/m2/: the data counts against SpecGR's Table A2, the ladder on validation as frozen
in configs/m2.toml, and every test-period evaluation; then the same for Home_and_Kitchen as
frozen in configs/m2_home_and_kitchen.toml, with its counts against the dataset site's table;
checkpoint 4's tokenizer ablations on Video_Games, and its optimisation steps, timing campaign
(the newest pair of records), CPU configurations and checks of identical lists on
Home_and_Kitchen (logic: gvcr.m2.report). A table with no result yet leaves its blocks as they are.
Only results produced at a clean commit (no uncommitted changes in src/, scripts/, configs/)
and outside smoke runs count.
"""

import argparse
from pathlib import Path

from gvcr.config import load_config
from gvcr.report import m1_tables, to_markdown, update_blocks

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--milestone", default="m1", choices=["m1", "m2"])
args = parser.parse_args()

if args.milestone == "m1":
    tables = m1_tables(load_config("configs/m1.toml"))
else:
    from gvcr.m2.report import m2_checkpoint4_tables, m2_home_tables, m2_tables

    tables = m2_tables(load_config("configs/m2.toml"))
    tables |= m2_home_tables(load_config("configs/m2_home_and_kitchen.toml"))
    tables |= m2_checkpoint4_tables(load_config("configs/m2_home_and_kitchen.toml"))
written = update_blocks([Path("docs/results.md"), Path("README.md")], tables)
for block, table in tables.items():
    if block not in written:
        print(f"{block}: no result yet\n")
        continue
    print(f"{block} -> {', '.join(str(f) for f in written[block])}:\n{to_markdown(table)}\n")
