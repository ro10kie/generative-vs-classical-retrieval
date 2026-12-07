"""Run every experiment notebook of a milestone top to bottom on the smoke configuration.

    uv run python scripts/smoke_notebooks.py [--milestone m1|m2]

m1 (default): builds data/smoke/ from the real processed data if needed (gvcr.smoke), then
executes each notebooks/m1_*.ipynb with SMOKE=True and the held-out switches on (in smoke runs
they point at stand-in files and send nothing).
m2: builds data/m2/smoke/ from the real processed tables (gvcr.m2.smoke), empties the smoke
results and checkpoints of earlier smoke runs, then executes each notebooks/m2_*.ipynb with
SMOKE=True and ALLOW_HELDOUT=True, and EXPECT set to what the smoke configuration's test steps
evaluate: the stand-in's "test period" lies inside the real training period, so the real
validation and test periods are never read.
Executed copies go to a temporary folder; the committed notebooks are not modified. Run before
every checkpoint report.
"""

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import papermill as pm

from gvcr.config import load_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--milestone", default="m1", choices=["m1", "m2"])
args = parser.parse_args()

if args.milestone == "m1":
    from gvcr.smoke import make_smoke_data

    print("smoke data:", make_smoke_data(load_config("configs/m1.toml", smoke=True)))
    params = {"SMOKE": True, "SUBMIT_TO_KAGGLE": True}
    expect = {}
else:
    from gvcr.m2.smoke import make_smoke_data

    cfg = load_config("configs/m2.toml", smoke=True)
    home = load_config("configs/m2_home_and_kitchen.toml", smoke=True)
    for leftover in (
        Path(cfg["paths"]["results_dir"]),
        Path(home["paths"]["results_dir"]),
        Path(cfg["paths"]["data_dir"]) / "checkpoints",
    ):
        shutil.rmtree(leftover, ignore_errors=True)  # smoke outputs only (git-ignored)
    print("smoke data:", make_smoke_data(cfg))
    params = {"SMOKE": True, "ALLOW_HELDOUT": True}
    from gvcr.m2.runs import content_test_plan, final_test_plan, genret_test_plan

    expect = {
        "m2_04_generative_retriever.ipynb": genret_test_plan(cfg),
        "m2_05_content_two_tower.ipynb": content_test_plan(cfg),
        "m2_06_home_and_kitchen.ipynb": final_test_plan(home),
    }

failed = []
with tempfile.TemporaryDirectory() as out:
    for nb in sorted(Path("notebooks").glob(f"{args.milestone}_*.ipynb")):
        t = time.time()
        try:
            pm.execute_notebook(
                nb,
                Path(out) / nb.name,
                parameters={**params, **({"EXPECT": expect[nb.name]} if nb.name in expect else {})},
                cwd=".",
                kernel_name="python3",
                progress_bar=False,
            )
            print(f"ok    {nb.name} ({time.time() - t:.0f}s)")
        except pm.PapermillExecutionError as e:
            failed.append(nb.name)
            print(f"FAIL  {nb.name}: {e.ename}: {e.evalue}")
sys.exit(1 if failed else 0)
