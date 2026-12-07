"""The final test step of a category whose data and checkpoints are on the Modal volume
(Home_and_Kitchen; docs/design.md, 8.3-i and 8.9-a): every rung's frozen configuration (popularity,
co-visitation, SASRec, the content two-tower, the generative retriever), all its seeds, on the test
period, once, scored on a Modal GPU and recorded and logged here.

    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml   # the plan
    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml --allow-heldout \
        --expect popularity=HASH --expect covisit=HASH --expect sasrec=HASH \
        --expect content=HASH --expect genret=HASH
    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml \
        --resume LAUNCH_ID   # a launch whose caller stopped: records the scores it kept
    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml \
        --close LAUNCH_ID --reason TEXT   # a launch with no call and no kept scores

Without --allow-heldout it prints the plan, each section's validation hash, and reads nothing.
The launch and its call are logged before the scores are computed, its outcome after; while a
launch has no outcome, no other launch is allowed, and --resume records the scores it kept on
the volume, with its commit, without reading the test period again.
--expect names every section's validation hash; anything else is refused before the test period
is read. Logic: gvcr.m2.launch.test_remote, gvcr.m2.runs.score_final_tests.
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.m2.launch import test_remote, test_remote_close, test_remote_resume
from gvcr.m2.runs import final_test_plan

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2_home_and_kitchen.toml")
parser.add_argument("--allow-heldout", action="store_true", help="read the test period, once")
parser.add_argument("--expect", action="append", default=[], help="SECTION=HASH, each section")
parser.add_argument("--resume", default=None, help="LAUNCH_ID of a launch without an outcome")
parser.add_argument("--close", default=None, help="LAUNCH_ID with no call and no kept scores")
parser.add_argument("--reason", default="", help="--close: why, after `modal app list`")
args = parser.parse_args()

if args.close:
    test_remote_close(args.config, args.close, args.reason)
    print(f"{args.close} closed as failed: {args.reason}")
elif args.resume:
    for result in test_remote_resume(args.config, args.resume):
        print(result["rung"], result["config_hash"], json.dumps(result["metrics"]["all"]))
elif not args.allow_heldout:
    print(json.dumps(final_test_plan(load_config(args.config)), indent=1))
else:
    if not args.expect:
        parser.error("--allow-heldout needs --expect SECTION=HASH for each section")
    expect = dict(e.split("=", 1) for e in args.expect)
    for result in test_remote(args.config, expect, allow_heldout=True):
        print(result["rung"], result["config_hash"], json.dumps(result["metrics"]["all"]))
