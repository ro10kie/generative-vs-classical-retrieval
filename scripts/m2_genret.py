"""The semantic-ID generative retriever of milestone 2 (docs/design.md, 8.8): tokenizer, decoder
training and validation scoring.

    uv run python scripts/m2_genret.py valid [--section genret_reference|genret] [--set KEY=VALUE]
                                             [--stage NAME | --variants JSON] [--seeds 0 1 2]
                                             [--gpu L4] [--smoke]
    uv run python scripts/m2_genret.py codes [--section genret] [--seed 0] [--smoke]
    uv run python scripts/m2_genret.py codes --reconstruction --seeds 0 1 2   # 8.12-f's statistics
    uv run python scripts/m2_genret.py codes --modal --seeds 0 1 2 [--set KEY=VALUE] [--config ...]
    uv run python scripts/m2_genret.py codes --modal --ablation NAME --gpu H100 --seeds 0 1 2
    uv run python scripts/m2_genret.py slices --section genret_reference --seed 0
                                              --checkpoints DIR [--set KEY=VALUE] [--smoke]
    uv run python scripts/m2_genret.py slices --modal [--window] [--round NAME | --variants JSON]
                                              [--set KEY=VALUE] [--seed 0] [--config ...]
    uv run python scripts/m2_genret.py window [--round NAME | --variants JSON] [--set KEY=VALUE]
                                              [--seed 0] [--beam-widths 50 100 200]
                                              [--not-apart 0.0003] [--smoke]
    uv run python scripts/m2_genret.py test --checkpoints DIR --allow-heldout   # last step, once
                                            --expect reference=HASH --expect final=HASH

valid: one Modal GPU container per seed (and per variant), all in parallel; each fits its seed's
tokenizer, trains the decoder and keeps the step with the best validation NDCG@10. Result files
are written here (gvcr.m2.launch). The smoke stand-in trains on the local CPU. --stage NAME runs
the variants of [genret_tuning] NAME on top of [genret_reference], seed 0 unless --seeds says
otherwise. codes: the seed's semantic IDs and how they fill the code space, on the local CPU;
with --modal, each seed in a Modal CPU container, its semantic IDs kept on the volume for
training (Home_and_Kitchen's tokenizer is too slow and too large for the laptop, 8.9-e).
slices: the error analysis of a trained seed on validation (8.3-e, 8.8-h), on the local CPU,
from a local checkpoint (copy it from the volume with
`uv run modal volume get gvcr-data /m2/checkpoints/<name> DIR`). With --modal, on a Modal GPU
from the checkpoint on the volume, for each variant named as for window. With --window as well,
the list analysed is the one the configuration reports: decoded with the beam width its seed 0
chose and with the window's term at that seed's weight (8.11-d, 8.11-j), both read from that
record; the analysis is written only if it repeats the seed's own record of that list.
test: the reference-size and the frozen configuration, every seed, on the test period, once each
(8.3-i), on the local CPU. --expect names the validation hash of each role to be evaluated;
anything else is refused before any evaluation. --ablation NAME runs the row of [ablations.genret] NAME on top of [genret], every seed of the
section (checkpoint 4's tokenizer ablations, docs/design.md 8.12-f and 8.12-g). --round NAME runs
the variants of [rounds.genret] NAME of the configuration on top of the
rung's own section (Home_and_Kitchen's search, docs/design.md 8.11), seed 0 unless --seeds says
otherwise.
window: the kept models of the same variants with the window's term added to the scores of the
items their beam search lists (8.11-j), one Modal GPU container each, after their runs have
finished and written their records. Seed 0 chooses its weight on the cases the run selected on;
another --seed is scored at the weight its seed 0 chose, read from that record. With
--beam-widths, seed 0 also chooses the beam width its lists are decoded with (8.11-d): each width
is decoded on the same cases and takes the weight that suits it, and widths that are less than
--not-apart apart in the selection metric are ordered by the recall of a whole list; another
--seed is decoded with the width its seed 0 chose. Records go to <results_dir>/window/.
Same as
notebooks/m2_04_generative_retriever.ipynb.
Logic: gvcr.m2.runs, gvcr.m2.genret_train.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import load_config, parse_overrides
from gvcr.m2.harness import catalogue, load_dataset
from gvcr.m2.launch import codes_remote, run_valid, slices_remote, window_remote
from gvcr.m2.runs import (
    collision_groups,
    genret_codes,
    genret_slices,
    run_genret_test,
    write_codes_record,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["valid", "codes", "slices", "window", "test"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--section", default="genret", choices=["genret_reference", "genret"])
parser.add_argument("--set", action="append", default=[], help="KEY=VALUE of the section")
parser.add_argument("--stage", default=None, help="valid: a stage of [genret_tuning]")
parser.add_argument("--variants", default=None, help="valid: a JSON list of overrides")
parser.add_argument("--round", default=None, help="valid: a list of [rounds.genret] (8.11)")
parser.add_argument("--ablation", default=None,
                    help="valid: a row of [ablations.genret] (8.12-f, 8.12-g)")  # fmt: skip
parser.add_argument("--seeds", type=int, nargs="*", default=None)
parser.add_argument("--seed", type=int, default=0, help="codes, slices, window: which seed")
parser.add_argument("--beam-widths", type=int, nargs="+", default=None,
                    help="window, seed 0: the beam widths to choose among (8.11-d)")  # fmt: skip
parser.add_argument("--not-apart", type=float, default=None,
                    help="window, with --beam-widths: what is no difference (8.11-a)")  # fmt: skip
parser.add_argument("--reconstruction", action="store_true",
                    help="codes: residual k-means' rebuilt-vector error, for 8.12-f's table")  # fmt: skip
parser.add_argument("--gpu", default=None)
parser.add_argument("--modal", action="store_true", help="codes, slices: on Modal")
parser.add_argument("--window", action="store_true",
                    help="slices --modal: the list with the window's term (8.11-j)")  # fmt: skip
parser.add_argument("--checkpoints", type=Path, default=None, help="slices, test: a folder")
parser.add_argument("--allow-heldout", action="store_true", help="test: read the test period")
parser.add_argument("--expect", action="append", default=[], help="test: ROLE=HASH, each role")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
if args.window and not (args.mode == "slices" and args.modal):
    parser.error("--window is for slices --modal")

fixed = parse_overrides(args.set)
if args.mode == "test":
    if args.allow_heldout and not args.expect:
        parser.error("--allow-heldout needs --expect ROLE=HASH for each role to be evaluated")
    expect = dict(e.split("=", 1) for e in args.expect) or None
    cfg = load_config(args.config, smoke=args.smoke)
    for result in run_genret_test(
        cfg, args.checkpoints, allow_heldout=args.allow_heldout, expect=expect
    ):
        print(result["role"], json.dumps(result["metrics"]["all"], indent=1))
elif args.mode == "window":  # the kept models with the window's term (8.11-j)
    unread = {"--seeds": args.seeds, "--stage": args.stage, "--gpu": args.gpu,
              "--checkpoints": args.checkpoints, "--allow-heldout": args.allow_heldout,
              "--modal": args.modal, "--expect": args.expect}  # fmt: skip
    if any(v not in (None, False, []) for v in unread.values()):
        parser.error(f"window does not read {[k for k, v in unread.items() if v]}")
    listed = None
    if args.round:
        listed = load_config(args.config, smoke=args.smoke)["rounds"]["genret"][args.round]
    elif args.variants:
        listed = json.loads(args.variants)
    variants = [fixed | v for v in listed] if listed else [fixed]
    for path in window_remote(args.config, args.section, variants, args.seed, smoke=args.smoke,
                              beam_widths=args.beam_widths, not_apart=args.not_apart):  # fmt: skip
        print(path)
elif args.mode == "codes" and args.modal:
    listed = [fixed]
    if args.ablation:  # an ablation's tokenizer alone (8.12-f): an RQ-VAE wants --gpu
        rows = load_config(args.config)["ablations"]["genret"][args.ablation]
        listed = [fixed | v for v in rows]
    for out in codes_remote(args.config, args.section, args.seeds or [args.seed], listed,
                            gpu=args.gpu):  # fmt: skip
        print(json.dumps(out, indent=1))
elif args.mode == "slices" and args.modal:  # the data and the checkpoint on the volume (8.9-a)
    listed = None
    if args.round:
        listed = load_config(args.config)["rounds"]["genret"][args.round]
    elif args.variants:
        listed = json.loads(args.variants)
    for variant in [fixed | v for v in listed] if listed else [fixed]:
        print(slices_remote(args.config, args.section, args.seed, variant=variant,
                            window=args.window))  # fmt: skip
elif args.mode in ("codes", "slices"):
    cfg = load_config(
        args.config, smoke=args.smoke, overrides={args.section: fixed} if fixed else None
    )
    if args.mode == "codes" and args.reconstruction:
        from gvcr.m2.runs import kmeans_reconstruction
        from gvcr.provenance import write_result

        for seed in args.seeds or [args.seed]:
            rec = kmeans_reconstruction(cfg, args.section, seed)
            name = f"{rec['category']}-{rec['config_hash']}-seed{seed}-reconstruction.json"
            print(write_result(Path(cfg["paths"]["results_dir"]) / "codes" / name, rec))
            print(json.dumps(rec["codes"]))
    elif args.mode == "codes":
        ds = load_dataset(cfg)
        codes, stats = genret_codes(cfg, args.section, args.seed, ds)
        stats["collision_group_sizes"] = collision_groups(codes, catalogue(ds, "valid"))
        print(write_codes_record(cfg, args.section, args.seed, stats))
        print(json.dumps(stats, indent=1))
    else:
        out = genret_slices(cfg, args.section, args.seed, args.checkpoints, "cpu")
        print(out["config_hash"], json.dumps(out["metrics"]["all"]))
        print(json.dumps(out["code_depth"], indent=1))
        print(json.dumps(out["seen_target_collision_group"], indent=1))
else:
    listed, section = None, args.section
    if args.stage:
        listed = load_config(args.config, smoke=args.smoke)["genret_tuning"][args.stage]
        section = "genret_reference"  # stages vary the reference-size configuration
    elif args.round:  # on top of the section itself, seed 0 unless --seeds says otherwise
        listed = load_config(args.config, smoke=args.smoke)["rounds"]["genret"][args.round]
    elif args.ablation:  # on top of the section itself, every seed of it
        listed = load_config(args.config, smoke=args.smoke)["ablations"]["genret"][args.ablation]
    elif args.variants:
        listed = json.loads(args.variants)
    variants = [fixed | v for v in listed] if listed else [fixed]
    one_seed = args.stage or args.round
    seeds = args.seeds if args.seeds is not None else ([0] if one_seed else None)
    run_valid(args.config, section, variants, seeds, smoke=args.smoke, gpu=args.gpu)
