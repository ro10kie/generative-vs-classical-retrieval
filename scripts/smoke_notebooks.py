"""Run every experiment notebook top to bottom on the smoke configuration.

    uv run python scripts/smoke_notebooks.py

Builds data/smoke/ from the real processed data if needed (gvcr.smoke), then executes each
notebooks/m1_*.ipynb with SMOKE=True and the held-out switches on (in smoke runs they point at
stand-in files and send nothing). Executed copies go to a temporary folder; the committed
notebooks are not modified. Run before every checkpoint report.
"""

import sys
import tempfile
import time
from pathlib import Path

import papermill as pm

from gvcr.config import load_config
from gvcr.smoke import make_smoke_data

print("smoke data:", make_smoke_data(load_config("configs/m1.toml", smoke=True)))
params = {"SMOKE": True, "SUBMIT_TO_KAGGLE": True, "RUN_HELDOUT": True}
failed = []
with tempfile.TemporaryDirectory() as out:
    for nb in sorted(Path("notebooks").glob("m1_*.ipynb")):
        t = time.time()
        try:
            pm.execute_notebook(
                nb,
                Path(out) / nb.name,
                parameters=params,
                cwd=".",
                kernel_name="python3",
                progress_bar=False,
            )
            print(f"ok    {nb.name} ({time.time() - t:.0f}s)")
        except pm.PapermillExecutionError as e:
            failed.append(nb.name)
            print(f"FAIL  {nb.name}: {e.ename}: {e.evalue}")
sys.exit(1 if failed else 0)
