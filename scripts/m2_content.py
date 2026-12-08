"""The content two-tower of milestone 2 (docs/design.md, 8.8-f): training with validation scoring,
and error analysis.

    uv run python scripts/m2_content.py valid [--set KEY=VALUE] [--stage NAME | --variants JSON]
                                              [--seeds 0 1 2] [--gpu H100] [--smoke]
    uv run python scripts/m2_content.py slices --seed 0 --checkpoints DIR [--set KEY=VALUE]
                                               [--smoke]
    uv run python scripts/m2_content.py slices --seed 0 --modal [--set KEY=VALUE]
    uv run python scripts/m2_content.py prior [--modal | --checkpoints DIR] [--untrained]
                                              [--seed 0] [--set KEY=VALUE] [--days N]
    uv run python scripts/m2_content.py test --checkpoints DIR --allow-heldout   # last step, once
                                             --expect final=HASH

valid: one Modal GPU container per seed (and per variant), all in parallel; each trains the
towers over the item text vectors and keeps the pass with the best validation NDCG@10. Result
files are written here (gvcr.m2.launch). The smoke stand-in trains on the local CPU. --stage NAME
runs the variants of [content_tuning] NAME on top of [content], seed 0 unless --seeds says
otherwise; --variants '[{"dim": 64}, ...]' runs a list given here. Each variant goes on top of the
--set overrides; all run in parallel.
slices: the error analysis of a trained seed on validation (8.3-e), on the local CPU, from a local
checkpoint (copy it from the volume with
`uv run modal volume get gvcr-data /m2/checkpoints/<name> DIR`); with --modal, on a Modal GPU
from the checkpoint on the volume.
prior: nothing is trained; a trained seed's list, or with --untrained the text-neighbour list, is
scored on all validation cases with the popularity rung's prior at each β of 8.11-e, written to
<results_dir>/prior/. --days N counts the prior in another window (0: all training rows).
test: the frozen configuration, every seed, on the test period, once (8.3-i), on the local CPU;
--expect names its validation hash, and anything else is refused before any evaluation.
--round NAME runs the variants of [rounds.content] NAME of the configuration on top of the
rung's own section (Home_and_Kitchen's search, docs/design.md 8.11), seed 0 unless --seeds says
otherwise.
Same as notebooks/m2_05_content_two_tower.ipynb.
Logic: gvcr.m2.runs, gvcr.m2.content.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import load_config, parse_overrides
from gvcr.m2.launch import prior_remote, run_valid, slices_remote
from gvcr.m2.runs import (
    PRIOR_BETAS,
    content_slices,
    prior_sweep,
    run_content_test,
    write_prior_sweep,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["valid", "slices", "prior", "test"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--set", action="append", default=[], help="KEY=VALUE of [content]")
parser.add_argument("--stage", default=None, help="a stage of [content_tuning]")
parser.add_argument("--variants", default=None, help="a JSON list of overrides")
parser.add_argument("--round", default=None, help="valid: a list of [rounds.content] (8.11)")
parser.add_argument("--seeds", type=int, nargs="*", default=None)
parser.add_argument("--seed", type=int, default=0, help="slices: which seed")
parser.add_argument("--checkpoints", type=Path, default=None, help="slices, test: a folder")
parser.add_argument("--allow-heldout", action="store_true", help="test: read the test period")
parser.add_argument("--expect", action="append", default=[], help="test: final=HASH")
parser.add_argument("--gpu", default=None)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--modal", action="store_true", help="slices, prior: on a Modal GPU")
parser.add_argument("--untrained", action="store_true", help="prior: the text-neighbour list")
parser.add_argument("--days", type=int, default=None, help="prior: its window, if not the rung's")
args = parser.parse_args()

fixed = parse_overrides(args.set)
if args.mode == "test":
    if args.allow_heldout and not args.expect:
        parser.error("--allow-heldout needs --expect final=HASH")
    expect = dict(e.split("=", 1) for e in args.expect) or None
    cfg = load_config(args.config, smoke=args.smoke)
    result = run_content_test(
        cfg, args.checkpoints, allow_heldout=args.allow_heldout, expect=expect
    )
    print(result["role"], json.dumps(result["metrics"]["all"], indent=1))
elif args.mode == "prior" and args.modal:
    betas = list(PRIOR_BETAS)
    print(
        prior_remote(
            args.config, "content", args.seed, betas, args.untrained, variant=fixed, days=args.days
        )
    )
elif args.mode == "prior":
    if args.checkpoints is None and not args.untrained:
        parser.error("prior needs --modal, --checkpoints DIR or --untrained")
    changed = {"content": fixed} if fixed else {}
    if args.days is not None:
        changed["popularity"] = {"days": args.days}
    cfg = load_config(args.config, smoke=args.smoke, overrides=changed or None)
    record = prior_sweep(
        cfg, "content", args.seed, args.checkpoints, "cpu", list(PRIOR_BETAS), args.untrained
    )
    print(write_prior_sweep(cfg, record))
elif args.mode == "slices" and args.modal:  # the data and the checkpoint on the volume (8.9-a)
    print(slices_remote(args.config, "content", args.seed, variant=fixed))
elif args.mode == "slices":
    cfg = load_config(
        args.config, smoke=args.smoke, overrides={"content": fixed} if fixed else None
    )
    out = content_slices(cfg, "content", args.seed, args.checkpoints, "cpu")
    print(out["config_hash"], json.dumps(out["metrics"]["all"]))
else:
    listed = None
    if args.stage:
        listed = load_config(args.config, smoke=args.smoke)["content_tuning"][args.stage]
    elif args.round:  # on top of [content] itself, seed 0 unless --seeds says otherwise
        listed = load_config(args.config, smoke=args.smoke)["rounds"]["content"][args.round]
    elif args.variants:
        listed = json.loads(args.variants)
    variants = [fixed | v for v in listed] if listed else [fixed]
    one_seed = args.stage or args.round
    seeds = args.seeds if args.seeds is not None else ([0] if one_seed else None)
    run_valid(args.config, "content", variants, seeds, smoke=args.smoke, gpu=args.gpu)
