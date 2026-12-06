"""The test-period log of milestone 2 (docs/design.md, 8.3-i): list it, or mark an evaluation void.

    uv run python scripts/m2_heldout.py list
    uv run python scripts/m2_heldout.py void <evaluation id> --fault "<the fault that was fixed>"

`void` appends a record that names the evaluation and the pipeline fault; nothing in the log is
changed or removed. The voided configuration can then be evaluated on the test period again,
once, at a commit after the fix. Logic: gvcr.m2.heldout.
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.m2.heldout import read_log, void_result

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["list", "void"])
parser.add_argument("evaluation", nargs="?", default=None, help="void: the evaluation's id")
parser.add_argument("--fault", default="", help="void: the pipeline fault that was fixed")
parser.add_argument("--config", default="configs/m2.toml")
args = parser.parse_args()

cfg = load_config(args.config)
if args.mode == "list":
    voided = {e["voids"]: e["fault"] for e in read_log(cfg) if e["kind"] == "void"}
    for e in read_log(cfg):
        if e["kind"] == "test_evaluation":
            m = e["metrics"]["all"]
            state = f"VOID ({voided[e['id']]})" if e["id"] in voided else "standing"
            print(
                e["id"], e["commit"], json.dumps({k: m[k] for k in ("recall@50", "ndcg@50")}), state
            )
else:
    if not args.evaluation:
        parser.error("void needs the evaluation's id")
    print(json.dumps(void_result(cfg, args.evaluation, args.fault), indent=1))
