"""The semantic tokenizer of milestone 2: residual k-means over item text vectors (docs/design.md,
8.1, 8.8-b and 8.8-c).

Fitting. Level 1 runs k-means on the vectors of the items with a training row; level 2 on what
is left of them after subtracting their level-1 centroid; and so on (8.3-c: only items with a
training row are fitted on). Each k-means starts from k-means++ seeds drawn with the run's seed
and iterates Lloyd's steps until no assignment changes or `max_iter` is reached; a cluster that
empties takes the point farthest from its centroid.

Assigning. Every item, with or without a training row, gets at level l the nearest centroid to
its residual at that level. Items whose codes agree at every level get a further code that
numbers them 0, 1, 2, ... in the order of the item index (a hash, 8.3-f), in two passes: first
the items of the validation catalogue, then the others, so that no code of an item of the
validation catalogue depends on which items appear in the test period (8.3-d).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def _sq_dist(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distances, [n, k]."""
    return (x * x).sum(1, keepdim=True) - 2 * x @ c.T + (c * c).sum(1)[None, :]


def kmeans(
    x: torch.Tensor, k: int, generator: torch.Generator, max_iter: int = 100
) -> torch.Tensor:
    """k centroids of the rows of x (float64), k-means++ seeding and Lloyd's iterations."""
    n = len(x)
    if n < k:
        raise ValueError(f"{n} points for {k} clusters")
    first = torch.randint(n, (1,), generator=generator).item()
    centroids = [x[first]]
    closest = _sq_dist(x, x[first][None]).squeeze(1).clamp_min(0)
    for _ in range(1, k):
        probs = (
            closest / closest.sum()
            if closest.sum() > 0
            else torch.full((n,), 1.0 / n, dtype=x.dtype)
        )
        pick = torch.multinomial(probs, 1, generator=generator).item()
        centroids.append(x[pick])
        closest = torch.minimum(closest, _sq_dist(x, x[pick][None]).squeeze(1).clamp_min(0))
    c = torch.stack(centroids)
    assign = None
    for _ in range(max_iter):
        dist = _sq_dist(x, c)
        new = dist.argmin(1)
        if assign is not None and torch.equal(new, assign):
            break
        assign = new
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros_like(c).index_add_(0, assign, x)
        c = sums / counts.clamp_min(1)[:, None].to(x.dtype)
        for empty in torch.nonzero(counts == 0).flatten().tolist():
            far = dist.gather(1, assign[:, None]).squeeze(1).argmax().item()
            c[empty] = x[far]
            dist[far] = 0  # not chosen twice
    return c


@dataclass(frozen=True)
class Tokenizer:
    centroids: list[np.ndarray]  # one [k, d] array per level

    @property
    def levels(self) -> int:
        return len(self.centroids)

    def assign(self, x: np.ndarray) -> np.ndarray:
        """Codes [n, levels] of any vectors, by the nearest centroid to the residual."""
        residual = torch.from_numpy(np.asarray(x, dtype=np.float64))
        out = []
        for c in self.centroids:
            ct = torch.from_numpy(c)
            code = _sq_dist(residual, ct).argmin(1)
            out.append(code.numpy())
            residual = residual - ct[code]
        return np.stack(out, axis=1).astype(np.int64)


def fit(x_train: np.ndarray, levels: int, k: int, seed: int, max_iter: int = 100) -> Tokenizer:
    generator = torch.Generator().manual_seed(seed)
    residual = torch.from_numpy(np.asarray(x_train, dtype=np.float64))
    centroids = []
    for _ in range(levels):
        c = kmeans(residual, k, generator, max_iter)
        centroids.append(c.numpy())
        residual = residual - c[_sq_dist(residual, c).argmin(1)]
    return Tokenizer(centroids)


def collision_codes(prefix: np.ndarray, first_pass: np.ndarray) -> np.ndarray:
    """For items in index order: the number of earlier items with the same prefix, counting the
    items of the first pass before any item of the second."""
    n = len(prefix)
    order = np.lexsort((np.arange(n), ~first_pass))  # first pass first, each in index order
    out = np.empty(n, dtype=np.int64)
    seen: dict[tuple, int] = {}
    for i in order:
        key = tuple(prefix[i])
        out[i] = seen.get(key, 0)
        seen[key] = out[i] + 1
    return out


def semantic_ids(
    vectors: np.ndarray,
    fitted_on: np.ndarray,
    first_pass: np.ndarray,
    levels: int,
    k: int,
    seed: int,
    max_iter: int = 100,
) -> tuple[np.ndarray, dict]:
    """Every item's codes [n_items, levels + 1] and counts of how the validation catalogue's
    codes fill the code space (`code_stats`). `fitted_on`: the items with a training row;
    `first_pass`: the validation catalogue."""
    if not first_pass[fitted_on].all():
        raise ValueError("every item fitted on must be in the first pass")
    tok = fit(vectors[fitted_on], levels, k, seed, max_iter)
    prefix = tok.assign(vectors)
    col = collision_codes(prefix, first_pass)
    codes = np.concatenate([prefix, col[:, None]], axis=1)
    return codes, code_stats(codes, first_pass, k)


def code_stats(codes: np.ndarray, items: np.ndarray, k: int) -> dict:
    """How the codes of `items` (a mask: the validation catalogue, so that no statistic of a
    record made before the test period counts items first seen in it, 8.8-i) fill the code
    space."""
    prefix, col = codes[items, :-1], codes[items, -1]
    levels = prefix.shape[1]
    groups = np.unique(prefix, axis=0, return_counts=True)[1]
    return {
        "items": int(items.sum()),
        "levels": levels,
        "codebook_size": k,
        "codes_used_per_level": [len(np.unique(prefix[:, l])) for l in range(levels)],
        "distinct_prefixes": len(groups),
        "items_sharing_a_prefix": int(groups[groups > 1].sum()),
        "largest_group": int(groups.max()),
        "collision_code_max": int(col.max()),
    }
