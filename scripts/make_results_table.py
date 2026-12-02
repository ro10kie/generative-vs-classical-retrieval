"""Regenerate the README results tables from the result files in results/m1/.

    uv run python scripts/make_results_table.py

Same as notebooks/m1_07_results_table.ipynb. Logic: gvcr.report. Only results produced at a
clean commit (no uncommitted changes in src/, scripts/, configs/) and outside smoke runs count.
"""

from pathlib import Path

from gvcr.config import load_config
from gvcr.report import m1_tables, to_markdown, update_readme

for block, table in m1_tables(load_config("configs/m1.toml")).items():
    print(f"{block}:\n{to_markdown(table)}\n")
    update_readme(Path("README.md"), table, block)
