"""Published numbers that milestone 2 is checked against (docs/design.md, 8.2 and 8.5).

Only numbers that code compares with are here; the full tables, with their sources, are in
docs/design.md.
"""

from __future__ import annotations

# The dataset site's 5-core tables (amazon-reviews-2023.github.io, read 2026-12-06; the
# Home_and_Kitchen rows on 2026-12-07 from data_processing/5core.html), in thousands. The site
# rounds to one decimal: below a million in thousands (814.6K), from a million on in millions
# (28.2M, here 28200.0), so a count of a million or more is compared in millions.
SITE_5CORE_K = {
    "Video_Games": {
        "users": 94.8,
        "items": 25.6,
        "interactions": 814.6,
        "train": 736.8,
        "valid": 34.5,
        "test": 43.2,
    },
    "Home_and_Kitchen": {
        "users": 2900.0,
        "items": 763.6,
        "interactions": 28200.0,
        "train": 21400.0,
        "valid": 3300.0,
        "test": 3600.0,
    },
}

# SpecGR (arXiv 2410.02939 v2), Table A2: training examples and evaluation cases after rows with
# an empty history are dropped, in thousands; the share of cases whose target has no training
# row; the items without a training row, as a share of all items.
SPECGR_TABLE_A2 = {
    "Video_Games": {
        "items_k": 25.6,
        "unseen_items_share": 0.103,
        "train_examples_k": 645.3,
        "valid_cases_k": 33.1,
        "valid_unseen_share": 0.279,
        "test_cases_k": 41.5,
        "test_unseen_share": 0.603,
    },
}

# SpecGR's configuration files (`unseen_start_index`, `test_start_index`): the items with a
# training row, and those first seen before the test period, on Video_Games.
SPECGR_ITEM_ORDER = {"Video_Games": {"train_items": 22_976, "valid_catalogue": 24_070}}

# SpecGR, Table 1, Video_Games, test period: SASRec (ID) Recall@50 and NDCG@50 over all cases,
# and checkpoint 1's floors (no more than 10% below them; docs/design.md, 8.5).
SPECGR_SASREC = {"Video_Games": {"recall@50": 0.0477, "ndcg@50": 0.0162}}
FLOOR_FACTOR = 0.9
