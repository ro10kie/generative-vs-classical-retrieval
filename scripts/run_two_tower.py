"""Two-tower retriever on the validation split, scored on the organizers' click protocol.

    uv run python scripts/run_two_tower.py sequences                  # build the sequence cache
    uv run python scripts/run_two_tower.py topk --mode valid          # top lists for the GBDT
    uv run python scripts/run_two_tower.py valid                      # the frozen configuration
    uv run python scripts/run_two_tower.py valid --all-variants       # the ablation, 4 x 3 seeds
    ... --gpu L4 --set two_tower.epochs=1 --set two_tower.max_train_sessions=200000   # debugging

Runs go to Modal GPU containers in parallel (gvcr.modal_app.train_tower); result files are
written here with this checkout's commit. Variants (docs/design.md, section 6.1-b):
base = in-batch only; logq = + logQ; mixed = + uniform negatives; full = both, all with 8,192
uniform negatives as in the ablation; final = the configuration file as frozen (full with 32,768).
Logic: gvcr.runs, gvcr.two_tower, gvcr.tower_eval.
"""

import argparse
import json
import time

from gvcr.config import _merge, config_hash, load_config, parse_overrides
from gvcr.paths import Paths
from gvcr.provenance import git_state, write_result
from gvcr.runs import TOWER_SECTIONS

VARIANTS = {
    "base": {"logq": False, "n_uniform": 0},
    "logq": {"logq": True, "n_uniform": 0},
    "mixed": {"logq": False, "n_uniform": 8192},
    "full": {"logq": True, "n_uniform": 8192},
    "final": {},
}
ABLATION = ["base", "logq", "mixed", "full"]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["sequences", "valid", "topk"])
parser.add_argument("--mode", choices=["valid", "kaggle"], default="valid", help="for topk")
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--variant", choices=list(VARIANTS), default="final")
parser.add_argument("--all-variants", action="store_true")
parser.add_argument("--seeds", type=int, nargs="+")
parser.add_argument("--gpu", help="Modal GPU type; default: two_tower.gpu in the configuration")
parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
args = parser.parse_args()

import modal

from gvcr.modal_app import app, remote, tower_topk, train_tower


def wait_for(call):
    """The spawned call's result. A dropped connection to Modal is retried: the remote run
    keeps going, and giving up here would lose its result."""
    while True:
        try:
            return call.get()
        except modal.exception.ConnectionError as e:
            print(f"connection to Modal lost ({e}); polling again in 30 s", flush=True)
            time.sleep(30)


extra = parse_overrides(args.set)
state = git_state()  # recorded once, before the runs
if args.task == "sequences":
    with app.run():
        print(remote.remote("tower_sequences", args.config, {"_git": state, **extra}))
    raise SystemExit
if args.task == "topk":
    with app.run():
        print(tower_topk.remote(args.config, {"_git": state, **extra}, args.mode))
    raise SystemExit

variants = ABLATION if args.all_variants else [args.variant]
jobs = []
for name in variants:
    overrides = _merge({"two_tower": VARIANTS[name]}, extra)  # --set wins over the variant
    cfg = load_config(args.config, overrides=overrides)
    seeds = args.seeds if args.seeds is not None else list(cfg["two_tower"]["seeds"])
    gpu = args.gpu or cfg["two_tower"]["gpu"]
    for seed in seeds:
        jobs.append((name, seed, cfg, overrides, gpu))

with app.run():
    calls = [
        (
            name,
            seed,
            cfg,
            train_tower.with_options(gpu=gpu).spawn(args.config, {**o, "_git": state}, seed),
        )
        for name, seed, cfg, o, gpu in jobs
    ]
    for name, seed, cfg, call in calls:
        out = wait_for(call)
        out["config_source"] = cfg["_source"]
        key = config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS})
        path = Paths.from_config(cfg).results / "valid" / f"two_tower-{key}-seed{seed}.json"
        write_result(path, out)
        recall = {d: round(m["recall"], 4) for d, m in out["metrics"].items()}
        print(f"{name} seed {seed}: {json.dumps(recall)} -> {path}")
