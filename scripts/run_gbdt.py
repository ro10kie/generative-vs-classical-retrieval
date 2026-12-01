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
import subprocess
import sys
from pathlib import Path

from gvcr.config import _merge, config_hash, load_config, parse_overrides
from gvcr.paths import Paths
from gvcr.provenance import file_digest, git_state, provenance, write_result
from gvcr.runs import GBDT_SECTIONS, make_gbdt_submission, run_candidate_recall, run_gbdt_valid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["recall", "valid", "kaggle"])
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--dev", action="store_true", help="10%% development subsample, not reported")
parser.add_argument("--modal", action="store_true", help="run on a Modal CPU container")
parser.add_argument("--strict", action="store_true", help="strict statistics setting (4.3-a)")
parser.add_argument("--smoke", action="store_true")
parser.add_argument(
    "--set",
    action="append",
    default=[],
    metavar="SECTION.KEY=VALUE",
    help="override a configuration value, e.g. --set gbdt.num_boost_round=600",
)
args = parser.parse_args()

overrides = _merge(
    {"eval": {"setting": "strict"}} if args.strict else {}, parse_overrides(args.set)
)
cfg = load_config(args.config, smoke=args.smoke, overrides=overrides or None)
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
        out = remote.remote(task, args.config, {**overrides, "_git": git_state()}, dev=args.dev)
    if args.task == "valid" and not args.dev:
        out["config_source"] = cfg["_source"]
        key = config_hash("gbdt", {s: cfg[s] for s in GBDT_SECTIONS})
        print(
            f"wrote {write_result(Paths.from_config(cfg).results / 'valid' / f'gbdt-{key}.json', out)}"
        )
    print(json.dumps(out.get("metrics", out), indent=2))
    if args.task == "kaggle":
        # Bring the file back and record how it was made, as for a local run.
        remote_path = Path(out["path"]).relative_to("/data")
        local = Paths.from_config(cfg).submissions / remote_path.name
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "modal",
                "volume",
                "get",
                "--force",
                "gvcr-data",
                f"/{remote_path}",
                str(local),
            ],
            check=True,
        )
        sections = {s: cfg[s] for s in GBDT_SECTIONS}
        sidecar = {
            "rung": "gbdt",
            "config_hash": config_hash("gbdt", sections),
            "config": sections,
            "data_stats_digest": file_digest(Paths.from_config(cfg).stats),
            "built_on": "modal",
            **provenance(cfg, seed=int(cfg["gbdt"]["seed"])),
        }
        print(f"wrote {local} and {write_result(local.with_suffix('.json'), sidecar)}")
