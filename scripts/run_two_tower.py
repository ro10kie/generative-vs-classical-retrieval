"""Two-tower retriever on Modal: sequences, validation runs, top lists for the GBDT, four-week
training and the one test-week evaluation (organizers' click-only protocol).

    uv run python scripts/run_two_tower.py sequences                  # build the sequence caches
    uv run python scripts/run_two_tower.py valid                      # the frozen configuration
    uv run python scripts/run_two_tower.py valid --all-variants       # the ablation, 4 x 3 seeds
    uv run python scripts/run_two_tower.py topk --mode valid          # top lists for the GBDT
    uv run python scripts/run_two_tower.py full                       # train on all four weeks
    uv run python scripts/run_two_tower.py test --allow-heldout       # the one test-week score
    ... --set two_tower.reject_session_targets=false    # the configuration frozen on 2026-12-02
    ... --gpu L4 --set two_tower.epochs=1 --set two_tower.max_train_sessions=200000   # debugging

The test-week score was taken once, on 2026-12-02, for the configuration frozen then; the command
now refuses (docs/design.md, 4.5).

Same as notebooks m1_04 and m1_05. Logic: gvcr.tower_launch (variants, Modal jobs, result
files), gvcr.runs, gvcr.two_tower, gvcr.tower_eval.
"""

import argparse

from gvcr.config import parse_overrides
from gvcr.tower_launch import (
    ABLATION,
    VARIANTS,
    build_sequences,
    make_topk,
    score_test_week,
    train_and_score,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["sequences", "valid", "topk", "full", "test"])
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--variant", choices=list(VARIANTS), default="final")
parser.add_argument("--all-variants", action="store_true")
parser.add_argument("--seeds", type=int, nargs="+")
parser.add_argument("--gpu", help="Modal GPU type; default: two_tower.gpu in the configuration")
parser.add_argument("--mode", choices=["valid", "kaggle"], default="valid", help="for topk")
parser.add_argument(
    "--allow-heldout",
    action="store_true",
    help="test: read the test week (docs/design.md, 4.5); done once, on 2026-12-02, refused since",
)
parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
args = parser.parse_args()
extra = parse_overrides(args.set)

if args.task == "sequences":
    print(build_sequences(args.config, extra))
elif args.task == "topk":
    print(make_topk(args.config, args.mode, extra))
elif args.task == "test":
    score_test_week(args.config, extra, allow_heldout=args.allow_heldout)
else:
    variants = ABLATION if args.all_variants else [args.variant]
    data = "full" if args.task == "full" else "valid"
    train_and_score(args.config, variants, args.seeds, extra, data, args.gpu)
