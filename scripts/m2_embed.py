"""Encode every item's text with the pinned sentence-t5-base (docs/design.md, 8.8-a).

    uv run python scripts/m2_embed.py [--config configs/m2.toml] [--device cpu]
    uv run python scripts/m2_embed.py --config configs/m2_home_and_kitchen.toml --modal

Needs scripts/m2_download.py (the category, and --model sentence-t5-base). Writes
<data_dir>/processed/<category>/item_text_emb.npy (not committed) and
<results_dir>/embeddings/<category>.json. Logic: gvcr.m2.text.
--modal: on a Modal GPU in float32, into the volume, after scripts/m2_prepare.py --modal
(docs/design.md, 8.9-a); the record is written here (gvcr.m2.launch).
"""

import argparse

from gvcr.config import load_config
from gvcr.m2.launch import embed_remote
from gvcr.m2.text import describe, embed_items
from gvcr.provenance import git_state

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--device", default="cpu")
parser.add_argument("--modal", action="store_true", help="on a Modal GPU (8.9-a)")
args = parser.parse_args()

if args.modal:
    print(describe(embed_remote(args.config)))
    raise SystemExit

cfg = load_config(args.config)
cfg["_git"] = git_state()  # the commit it ran at, whatever changes while it runs
print(describe(embed_items(cfg, device=args.device)))
