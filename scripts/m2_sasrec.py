"""SASRec of milestone 2 (docs/design.md, 8.4): training with validation scoring, error analysis,
and the test-period evaluation.

    uv run python scripts/m2_sasrec.py valid [--section sasrec_reference|sasrec] [--set KEY=VALUE]
                                             [--stage NAME | --variants JSON] [--seeds 0 1 2]
                                             [--gpu L4] [--smoke]
    uv run python scripts/m2_sasrec.py slices --section sasrec --seed 0 --checkpoints DIR
                                              [--set KEY=VALUE] [--smoke]
    uv run python scripts/m2_sasrec.py slices --modal [--window] [--round NAME | --variants JSON]
                                              [--set KEY=VALUE] [--seed 0] [--config ...]
    uv run python scripts/m2_sasrec.py window [--round NAME | --variants JSON] [--set KEY=VALUE]
                                              [--seed 0] [--smoke]
    uv run python scripts/m2_sasrec.py test --checkpoints DIR --allow-heldout   # last step, once

valid: one Modal GPU container per seed (and per --set variant), all in parallel; result files
are written here (gvcr.m2.launch). The smoke stand-in trains on the local CPU. --set KEY=VALUE
overrides a key of the section, for example --set hidden=128; give it several times.
--stage NAME runs the variants of that stage of [sasrec_tuning] in configs/m2.toml on top of
[sasrec_reference], seed 0 unless --seeds says otherwise; --variants '[{"hidden": 128}, ...]'
runs a list given here, on top of --section. Each variant goes on top of the --set overrides;
all run in parallel.
slices: the error analysis of a trained seed on validation (8.3-e), from a local checkpoint
(copy it from the volume with `uv run modal volume get gvcr-data /m2/checkpoints/<name> DIR`).
With --modal, on a Modal GPU from the checkpoint on the volume, for each variant named as for
window. With --window as well, the list analysed is the one the configuration reports: the
model's scores with the window's term at the weight its seed 0 chose (8.11-j), read from that
record; the analysis is written only if it repeats the seed's own record of that list.
test: the reference-size and the frozen configuration, every seed, on the test period, once each
(8.3-i). --round NAME runs the variants of [rounds.sasrec] NAME of the configuration on top of the
rung's own section (Home_and_Kitchen's search, docs/design.md 8.11), seed 0 unless --seeds says
otherwise.
window: the kept models of the same variants scored with the window's term (8.11-j), one Modal
GPU container each, after their runs have finished and written their records. Seed 0 chooses
its weight on the cases the run selected on; another --seed is scored at the weight its seed 0
chose, read from that record. Records go to <results_dir>/window/.
Same as notebooks/m2_03_sasrec.ipynb. Logic: gvcr.m2.runs.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import load_config, parse_overrides
from gvcr.m2.launch import run_valid, slices_remote, window_remote
from gvcr.m2.runs import run_sasrec_test, sasrec_slices

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["valid", "slices", "window", "test"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--section", default="sasrec", choices=["sasrec_reference", "sasrec"])
parser.add_argument("--set", action="append", default=[], help="KEY=VALUE of the section")
parser.add_argument("--stage", default=None, help="valid: a stage of [sasrec_tuning]")
parser.add_argument("--variants", default=None, help="valid: a JSON list of overrides")
parser.add_argument("--round", default=None, help="valid: a list of [rounds.sasrec] (8.11)")
parser.add_argument("--seeds", type=int, nargs="*", default=None)
parser.add_argument("--seed", type=int, default=0, help="slices, window: which seed")
parser.add_argument("--gpu", default=None)
parser.add_argument("--checkpoints", type=Path, default=None)
parser.add_argument("--allow-heldout", action="store_true", help="test: read the test period")
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--modal", action="store_true", help="slices: on a Modal GPU, volume data")
parser.add_argument("--window", action="store_true",
                    help="slices --modal: the list with the window's term (8.11-j)")  # fmt: skip
args = parser.parse_args()
if args.window and not (args.mode == "slices" and args.modal):
    parser.error("--window is for slices --modal")

if args.mode == "valid":
    fixed = parse_overrides(args.set)
    listed, section = None, args.section
    if args.stage:
        listed = load_config(args.config, smoke=args.smoke)["sasrec_tuning"][args.stage]
        section = "sasrec_reference"  # stages vary the reference-size configuration
    elif args.round:  # on top of the section itself, seed 0 unless --seeds says otherwise
        listed = load_config(args.config, smoke=args.smoke)["rounds"]["sasrec"][args.round]
    elif args.variants:
        listed = json.loads(args.variants)
    variants = [fixed | v for v in listed] if listed else [fixed]
    one_seed = args.stage or args.round
    seeds = args.seeds if args.seeds is not None else ([0] if one_seed else None)
    run_valid(args.config, section, variants, seeds, smoke=args.smoke, gpu=args.gpu)
elif args.mode == "window":  # the kept models with the window's term (8.11-j)
    unread = {"--seeds": args.seeds, "--stage": args.stage, "--gpu": args.gpu,
              "--checkpoints": args.checkpoints, "--allow-heldout": args.allow_heldout,
              "--modal": args.modal}  # fmt: skip
    if any(v not in (None, False) for v in unread.values()):
        parser.error(f"window does not read {[k for k, v in unread.items() if v]}")
    fixed = parse_overrides(args.set)
    listed = None
    if args.round:
        listed = load_config(args.config, smoke=args.smoke)["rounds"]["sasrec"][args.round]
    elif args.variants:
        listed = json.loads(args.variants)
    variants = [fixed | v for v in listed] if listed else [fixed]
    for path in window_remote(args.config, args.section, variants, args.seed, smoke=args.smoke):
        print(path)
elif args.mode == "slices" and args.modal:  # the data and the checkpoint on the volume (8.9-a)
    fixed = parse_overrides(args.set)
    listed = None
    if args.round:
        listed = load_config(args.config)["rounds"]["sasrec"][args.round]
    elif args.variants:
        listed = json.loads(args.variants)
    for variant in [fixed | v for v in listed] if listed else [fixed]:
        print(slices_remote(args.config, args.section, args.seed, variant=variant,
                            window=args.window))  # fmt: skip
elif args.mode == "slices":
    fixed = parse_overrides(args.set)
    cfg = load_config(
        args.config, smoke=args.smoke, overrides={args.section: fixed} if fixed else None
    )
    out = sasrec_slices(cfg, args.section, args.seed, args.checkpoints, "cpu")
    print(out["config_hash"], json.dumps(out["metrics"]["all"]))
else:
    cfg = load_config(args.config, smoke=args.smoke)
    for result in run_sasrec_test(cfg, args.checkpoints, allow_heldout=args.allow_heldout):
        print(result["role"], json.dumps(result["metrics"]["all"], indent=1))
