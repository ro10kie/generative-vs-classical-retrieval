"""The final test step of a category whose data and checkpoints are on the Modal volume
(Home_and_Kitchen; docs/design.md, 8.3-i and 8.9-a): every rung's frozen configuration (popularity,
co-visitation, SASRec, the content two-tower, the generative retriever), all its seeds, on the test
period, once, scored on a Modal GPU and recorded and logged here. A trained rung whose reported
list adds something to its model's scores is evaluated as that list and, as a second logged read,
without what is added: the content two-tower with its prior at the frozen β and on content alone
(8.11-e); SASRec and the decoder with the window's term at the frozen weight and without it, the
decoder at its frozen beam width both times (8.11-j, 8.11-d). The untrained text-neighbour list is
read once as a reference line (8.11-f).

    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml   # the plan
    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml --allow-heldout \
        --expect popularity=HASH --expect covisit=HASH --expect sasrec=HASH \
        --expect content=HASH --expect genret=HASH --expect text_neighbours=HASH \
        --scoring JSON
    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml \
        --resume LAUNCH_ID   # a launch whose caller stopped: records the scores it kept
    uv run python scripts/m2_test_remote.py --config configs/m2_home_and_kitchen.toml \
        --close LAUNCH_ID --reason TEXT   # a launch with no call and no kept scores

Without --allow-heldout it prints the plan and reads nothing: each section's validation hash;
what each section's reported list adds to its scores, read from what its seed 0 chose on
validation and held to every seed's records (never typed into the configuration), as the JSON
that --scoring takes; and every evaluation the step would log.
The launch and its call are logged before the scores are computed, its outcome after; while a
launch has no outcome, no other launch is allowed, and --resume records the scores it kept on
the volume, with its commit, without reading the test period again.
--expect names every section's validation hash, and --scoring what each list adds; anything
else is refused before the test period is read. Logic: gvcr.m2.launch.test_remote,
gvcr.m2.runs.score_final_tests.
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.m2.launch import test_remote, test_remote_close, test_remote_resume
from gvcr.m2.runs import final_evaluations, final_test_plan, planned_scoring

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2_home_and_kitchen.toml")
parser.add_argument("--allow-heldout", action="store_true", help="read the test period, once")
parser.add_argument("--expect", action="append", default=[], help="SECTION=HASH, each section")
parser.add_argument("--scoring", default=None, help="JSON: what each list adds, as the plan prints")
parser.add_argument("--resume", default=None, help="LAUNCH_ID of a launch without an outcome")
parser.add_argument("--close", default=None, help="LAUNCH_ID with no call and no kept scores")
parser.add_argument("--reason", default="", help="--close: why, after `modal app list`")
args = parser.parse_args()

if args.close:
    test_remote_close(args.config, args.close, args.reason)
    print(f"{args.close} closed as failed: {args.reason}")
elif args.resume:
    for result in test_remote_resume(args.config, args.resume):
        print(result["rung"], result["role"], result["config_hash"],
              json.dumps(result["metrics"]["all"]))  # fmt: skip
elif not args.allow_heldout:
    cfg = load_config(args.config)
    plan = final_test_plan(cfg)
    print(json.dumps(plan, indent=1))
    try:
        added = planned_scoring(cfg, plan)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as e:  # as the launch refuses
        print(f"not ready for the final step: {type(e).__name__}: {e}")
    else:
        print("--scoring", f"'{json.dumps(added)}'")
        for section, rung, role, _ in final_evaluations(cfg, plan, added):
            print(f"evaluation: {rung} {role} ({section})")
else:
    if not args.expect:
        parser.error("--allow-heldout needs --expect SECTION=HASH for each section")
    expect = dict(e.split("=", 1) for e in args.expect)
    scoring = json.loads(args.scoring) if args.scoring else None
    for result in test_remote(args.config, expect, allow_heldout=True, expect_scoring=scoring):
        print(result["rung"], result["role"], result["config_hash"],
              json.dumps(result["metrics"]["all"]))  # fmt: skip
