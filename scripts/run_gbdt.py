"""GBDT re-ranker: candidate recall, validation scores, or a Kaggle submission file.

    uv run python scripts/run_gbdt.py recall [--dev] [--modal]
    uv run python scripts/run_gbdt.py valid  [--dev] [--modal]
    uv run python scripts/run_gbdt.py kaggle [--modal]

--modal runs the same package function on a Modal CPU container (gvcr.modal_app) against the
data on the `gvcr-data` volume; the result file is written here, with this checkout's commit.
Same as notebooks/m1_03 (valid) and m1_06 (kaggle). Logic: gvcr.runs, gvcr.candidates,
gvcr.ranker.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import config_hash, load_config
from gvcr.paths import Paths
from gvcr.provenance import git_state, write_result
from gvcr.runs import GBDT_SECTIONS, make_gbdt_submission, run_candidate_recall, run_gbdt_valid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["recall", "valid", "kaggle"])
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--dev", action="store_true", help="10%% development subsample, not reported")
parser.add_argument("--modal", action="store_true", help="run on a Modal CPU container")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

cfg = load_config(args.config, smoke=args.smoke)
if not args.modal:
    if args.task == "recall":
        print(json.dumps(run_candidate_recall(cfg, dev=args.dev), indent=2))
    elif args.task == "valid":
        print(json.dumps(run_gbdt_valid(cfg, dev=args.dev)["metrics"], indent=2))
    else:
        make_gbdt_submission(cfg)
else:
    from gvcr.modal_app import app, remote

    task = {"recall": "candidate_recall", "valid": "gbdt_valid", "kaggle": "gbdt_kaggle"}[args.task]
    with app.run():
        out = remote.remote(task, args.config, {"_git": git_state()}, dev=args.dev)
    if args.task == "valid" and not args.dev:
        out["config_source"] = cfg["_source"]
        key = config_hash("gbdt", {s: cfg[s] for s in GBDT_SECTIONS})
        print(
            f"wrote {write_result(Paths.from_config(cfg).results / 'valid' / f'gbdt-{key}.json', out)}"
        )
    print(json.dumps(out.get("metrics", out), indent=2))
    if args.task == "kaggle":
        print(
            f"download: uv run modal volume get gvcr-data {Path(out['path']).relative_to('/data')} data/submissions/"
        )
