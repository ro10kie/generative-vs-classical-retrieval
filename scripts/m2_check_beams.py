"""A check of the beam width (docs/design.md, 8.10), not an experiment: does a trained decoder
find more validation targets when it is decoded with more beams than the 50 its list holds? The
seed's checkpoint on the volume is scored on the validation cases its run selected on (all of
them on Video_Games, the fixed tenth on Home_and_Kitchen) with each beam width; the metrics are
those of the first 10 and 50 items of each list. It writes no result file and reads no test
period.

    uv run python scripts/m2_check_beams.py                      # both categories, seed 0
    uv run python scripts/m2_check_beams.py --config configs/m2.toml --beams 50 100 200
"""

import argparse
import json

import modal

from gvcr.m2.modal_app import REMOTE, REMOTE_M2, image, remote_overrides, volume

app = modal.App("gvcr-m2-check", image=image)


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=3600, volumes={REMOTE: volume})
def check(config: str, section: str, seed: int, beams: list[int]) -> dict:
    import os
    from pathlib import Path

    import torch

    from gvcr.config import load_config
    from gvcr.m2 import genret_train
    from gvcr.m2.harness import cases, evaluate, load_dataset
    from gvcr.m2.runs import _genret_valid_scorer, checkpoint_name, selection_cases

    os.chdir("/root")
    volume.reload()
    cfg = load_config(config, overrides=remote_overrides({}))
    c, ev = cfg[section], cfg["eval"]
    torch.set_float32_matmul_precision(str(c.get("matmul_precision", "highest")))  # as trained
    ds = load_dataset(cfg)
    cs = selection_cases(cfg, cases(ds, "valid", int(ev["history_cap"])))
    name = checkpoint_name(cfg, section, seed)
    model, codes = genret_train.load_best(Path(REMOTE_M2) / "checkpoints" / name, "cuda")
    out = {"category": cfg["data"]["category"], "checkpoint": name, "cases": len(cs), "beams": {}}
    for width in beams:
        chunk = max(1, int(c["eval_chunk"]) * 50 // width)  # the same beams in memory at once
        score = _genret_valid_scorer(model, codes, ds, width, "cuda")
        m = evaluate(score, ds, cs, [int(k) for k in ev["ks"]], chunk, "cuda")
        out["beams"][str(width)] = {
            group: {k: m[group][k] for k in ("ndcg@10", "recall@10", "recall@50")}
            for group in ("all", "seen", "unseen")
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+",
                        default=["configs/m2.toml", "configs/m2_home_and_kitchen.toml"])  # fmt: skip
    parser.add_argument("--section", default="genret")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beams", type=int, nargs="+", default=[50, 100, 200])
    args = parser.parse_args()
    with app.run():
        calls = [check.spawn(config, args.section, args.seed, args.beams) for config in args.config]
        for call in calls:
            print(json.dumps(call.get(), indent=1))


if __name__ == "__main__":
    main()
