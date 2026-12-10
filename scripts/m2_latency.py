"""Checkpoint 4's timing campaign (docs/design.md, 8.12): the beam search's three rungs and half
precision, against the content two-tower's exact scoring on the GPU and an HNSW index on the
CPU, for the same 65,536 validation cases, on one Modal container.

    uv run python scripts/m2_latency.py run                 # the full grid on an H100 container
    uv run python scripts/m2_latency.py run --headline      # the headline rows on an L4 container
    uv run python scripts/m2_latency.py collect --launch ID --gpu H100!
    uv run python scripts/m2_latency.py run --smoke         # on this machine's CPU, the stand-in
    uv run python scripts/m2_latency.py profile --rungs 1   # where a rung spends a batch
    uv run python scripts/m2_latency.py compare             # rung 2 as it stands against rung 1
    uv run python scripts/m2_latency.py runs                # the last two runs side by side

run: launches one container with the GPU, cores and memory of [latency] and waits for it (about
an hour for the full grid); the record goes to <results_dir>/latency/. What the reported lists
add (the decoder's beam width and term, the tower's prior) is read from the validation records
of the timed seed, and the checkpoints must be the ones those records describe. --headline
times the ANN index at the ef the full grid's record chose, so the full grid runs first.
profile: where each named rung (0, 1, 2 or half) spends a batch, by part of the model and by
operator, at the settings of [latency.profile] (8.12-e, item 2), on the same GPU.
compare: one step of the optimisation: beam_search as committed (rung 2) against rung 1, timed
as the campaign times a row at the settings of [latency.profile], with the check of identical
lists; a change is kept if it gains more than a row's range over its repeats.
runs: prints the campaign's last two runs side by side, GPU by GPU, from their records on this
machine: the host CPUs, rerun-over-first-run ratios of cases a second, a request alone, the CPU
rows, the cost row, the index configurations' shares, and which checks differ (8.12-i).
collect: writes the record a campaign kept on the volume, if this process stopped before it
returned (`uv run modal app list` shows whether it still runs).
Logic: gvcr.m2.latency, gvcr.m2.launch.
"""

import argparse

from gvcr.m2.launch import latency_collect, latency_remote, profile_remote

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["run", "collect", "profile", "compare", "runs"])
parser.add_argument("--config", default="configs/m2_home_and_kitchen.toml")
parser.add_argument("--headline", action="store_true", help="run: the second GPU's rows")
parser.add_argument("--launch", default=None, help="collect: the launch's id")
parser.add_argument("--gpu", default=None, help="collect: the GPU it ran on, as requested")
parser.add_argument("--rungs", nargs="+", default=["1"], help="profile: 0, 1, 2 or half")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

if args.mode == "runs":
    from pathlib import Path

    from gvcr.config import load_config
    from gvcr.m2.report import run_comparison_text

    cfg = load_config(args.config)
    print(run_comparison_text(Path(cfg["paths"]["results_dir"]), cfg["data"]["category"]))
elif args.mode == "compare":
    print(profile_remote(args.config, ["compare"], smoke=args.smoke))
elif args.mode == "profile":
    rungs = [r if r == "half" else int(r) for r in args.rungs]
    print(profile_remote(args.config, rungs, smoke=args.smoke))
elif args.mode == "collect":
    if not (args.launch and args.gpu):
        parser.error("collect needs --launch and --gpu")
    print(latency_collect(args.config, args.launch, args.gpu))
else:
    print(latency_remote(args.config, headline=args.headline, smoke=args.smoke))
