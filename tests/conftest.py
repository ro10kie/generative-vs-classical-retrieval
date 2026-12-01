import random
import sys
from pathlib import Path

import pytest

# The organizers' unmodified scripts import themselves as the package `src`.
sys.path.insert(0, str(Path(__file__).parent / "reference" / "otto_recsys"))


def random_sessions(
    rng: random.Random,
    n_sessions: int,
    n_items: int,
    start_ts: int,
    span_ms: int,
    max_len: int = 12,
    gaps: tuple[int, ...] = (0, 0, 1_000, 60_000, 3_600_000, 86_400_000),
) -> list[dict]:
    """Synthetic OTTO-format sessions: increasing timestamps with ties, item 0 included."""
    sessions = []
    for sid in range(n_sessions):
        n = rng.randint(1, max_len)
        ts = start_ts + rng.randint(0, span_ms)
        events = []
        for _ in range(n):
            ts += rng.choice(gaps)
            events.append(
                {
                    "aid": rng.randint(0, n_items - 1),
                    "ts": ts,
                    "type": rng.choices(["clicks", "carts", "orders"], weights=[6, 3, 1])[0],
                }
            )
        sessions.append({"session": sid, "events": events})
    return sessions


@pytest.fixture
def rng() -> random.Random:
    return random.Random(1234)
