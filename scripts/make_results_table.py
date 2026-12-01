"""Regenerate the README results table from the result files in results/m1/.

    uv run python scripts/make_results_table.py

Same as notebooks/m1_07_results_table.ipynb. Logic: gvcr.report. Only results produced at a
clean commit (no uncommitted changes in src/, scripts/, configs/) and outside smoke runs count.
"""

from pathlib import Path

from gvcr.config import load_config
from gvcr.paths import Paths
from gvcr.report import results_table, to_markdown, update_readme

table = results_table(Paths.from_config(load_config("configs/m1.toml")).results)
print(to_markdown(table))
update_readme(Path("README.md"), table)
