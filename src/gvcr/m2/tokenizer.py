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

import itertools
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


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


# --- The RQ-VAE variant (docs/design.md, 8.12-f) -------------------------------------------------
#
# SpecGR's RQ-VAE as its code and configuration describe it (Jamesding000/SpecGR at f0ded88:
# models/genrec/TIGER/rqvae.py and tokenizer.py, configs/base.yaml and Video_Games.yaml), read and
# written here; nothing of it is copied. An MLP encoder maps an item's text vector to a latent
# vector; three levels of codes quantise it, each the nearest code to what the levels before
# left; an MLP decoder rebuilds the text vector from the sum of the codes. The codes are passed on
# with a straight-through estimator, and the next level's residual is taken from the passed-on
# value, so that, as in SpecGR's code, the commitment terms of the later levels send no gradient
# to the encoder. A codebook takes no gradient: it follows an exponential moving average of the
# residuals assigned to its codes (with SpecGR's additive smoothing of the counts) and starts
# from a k-means of the training items' encoder outputs, level by level, before any training.
# Loss: the mean squared error of the rebuilt vector, plus `beta` times the sum over the levels
# of the mean squared distance between a level's input and its code.


def _mlp(sizes: list[int]) -> torch.nn.Sequential:
    """Linear layers of the given sizes with a ReLU after every layer but the last."""
    layers: list[torch.nn.Module] = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        layers.append(torch.nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


class RQVAE(torch.nn.Module):
    def __init__(self, sizes: list[int], levels: int, k: int, decay: float = 0.99,
                 eps: float = 1e-5, restart: torch.Generator | None = None):  # fmt: skip
        super().__init__()
        # With a generator: unused codes are restarted (8.12-f, the control), drawn with it.
        self.restart = restart
        self.encoder, self.decoder = _mlp(sizes), _mlp(sizes[::-1])
        self.levels, self.k, self.decay, self.eps = levels, k, decay, eps
        d = sizes[-1]
        self.register_buffer("codebooks", torch.zeros(levels, k, d))
        self.register_buffer("counts", torch.zeros(levels, k))  # moving averages of the counts
        self.register_buffer("sums", torch.zeros(levels, k, d))  # and of the assigned residuals

    @torch.no_grad()
    def init_codebooks(self, x: torch.Tensor, generator: torch.Generator, max_iter: int) -> None:
        """Each level's codebook: the k-means of what the levels before leave of the encoder's
        outputs of `x` (the training items), with the counts and sums of its clusters as the
        moving averages' first values."""
        residual = self.encoder(x).double()
        for level in range(self.levels):
            c = kmeans(residual.cpu(), self.k, generator, max_iter).to(residual.device)
            code = _sq_dist(residual, c).argmin(1)
            counts = torch.bincount(code, minlength=self.k).double()
            self.codebooks[level] = c.float()
            self.counts[level] = counts.float()
            self.sums[level] = (c * counts[:, None]).float()
            residual = residual - c[code]

    def quantize(self, z: torch.Tensor, update: bool):
        """The straight-through sum of the codes, the codes [n, levels], and the commitment
        terms' sum. With `update`, each codebook takes its moving-average step on the batch,
        after the batch's codes are chosen with it as it was."""
        residual, total, commitment, codes = z, torch.zeros_like(z), z.new_zeros(()), []
        for level in range(self.levels):
            book = self.codebooks[level]
            code = _sq_dist(residual, book).argmin(1)
            q = book[code]
            if update:
                self._ema(level, residual.detach(), code)
            commitment = commitment + F.mse_loss(q, residual)  # q is a buffer: no gradient
            passed = residual + (q - residual).detach()  # straight-through
            total = total + passed
            residual = residual - passed
            codes.append(code)
        return total, torch.stack(codes, 1), commitment

    @torch.no_grad()
    def _ema(self, level: int, x: torch.Tensor, code: torch.Tensor) -> None:
        onehot = F.one_hot(code, self.k).to(x.dtype)
        self.counts[level].mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        self.sums[level].mul_(self.decay).add_(onehot.T @ x, alpha=1 - self.decay)
        if self.restart is not None:  # a code whose moving-average count is below 1 is unused
            unused = torch.nonzero(self.counts[level] < 1.0).flatten()
            if len(unused):
                rows = torch.randint(len(x), (len(unused),), generator=self.restart)
                drawn = x[rows.to(x.device)]
                self.codebooks[level][unused] = drawn
                self.sums[level][unused] = 0.99 * drawn  # the sum and the count agree
                self.counts[level][unused] = 0.99
        n = self.counts[level].sum()
        smoothed = (self.counts[level] + self.eps) / (n + self.k * self.eps) * n
        self.codebooks[level] = self.sums[level] / smoothed[:, None]

    def forward(self, x: torch.Tensor, beta: float, update: bool):
        q, codes, commitment = self.quantize(self.encoder(x), update)
        return F.mse_loss(self.decoder(q), x) + beta * commitment, codes

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantize(self.encoder(x), update=False)[1]

    @torch.no_grad()
    def rebuild(self, codes: torch.Tensor) -> torch.Tensor:
        """The text vector the decoder rebuilds from the sum of the codes."""
        q = sum(self.codebooks[level][codes[:, level]] for level in range(self.levels))
        return self.decoder(q)


def fit_rqvae(x_train: np.ndarray, settings: dict, levels: int, k: int, seed: int,
              device: str = "cpu", max_iter: int = 100) -> RQVAE:  # fmt: skip
    """Train an RQ-VAE on the training items' vectors (8.3-c): Adagrad, shuffled batches, a
    fixed number of epochs; the network after the last epoch is kept, nothing is selected. The
    seed sets the network's first weights, the codebooks' k-means and the order of the batches
    (8.8-c). With `restart_unused` in the settings (the control of 8.12-f), at each step a
    code whose moving-average count has fallen below 1 is set to one of the batch's inputs to
    its level, drawn with a generator of its own seeded from the run's seed, with a count of
    0.99 and a sum of 0.99 times that input."""
    x = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(device)
    torch.manual_seed(seed)
    sizes = [x.shape[1], *(int(h) for h in settings["hidden"])]
    restart = torch.Generator().manual_seed(seed + 2) if settings.get("restart_unused") else None
    model = RQVAE(sizes, levels, k, float(settings.get("decay", 0.99)), restart=restart).to(device)
    gen = torch.Generator().manual_seed(seed)
    model.init_codebooks(x, gen, max_iter)
    opt = torch.optim.Adagrad(model.parameters(), lr=float(settings["lr"]))
    batch, beta = int(settings["batch_size"]), float(settings["beta"])
    order_gen = torch.Generator().manual_seed(seed + 1)
    model.train()
    for _ in range(int(settings["epochs"])):
        order = torch.randperm(len(x), generator=order_gen).to(device)
        for start in range(0, len(x), batch):  # the last batch may be smaller, as SpecGR's
            loss, _ = model(x[order[start : start + batch]], beta, update=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def rqvae_semantic_ids(vectors: np.ndarray, fitted_on: np.ndarray, first_pass: np.ndarray,
                       levels: int, k: int, seed: int, settings: dict, device: str = "cpu",
                       max_iter: int = 100) -> tuple[np.ndarray, dict]:  # fmt: skip
    """As `semantic_ids`, with an RQ-VAE in place of residual k-means: fitted on the items with a
    training row, applied to every item, and the same collision code (8.8-b). The statistics
    add the mean squared error of a vector rebuilt from its codes (`reconstruction_error`)."""
    if not first_pass[fitted_on].all():
        raise ValueError("every item fitted on must be in the first pass")
    model = fit_rqvae(vectors[fitted_on], settings, levels, k, seed, device, max_iter)
    x = torch.from_numpy(np.asarray(vectors, dtype=np.float32)).to(device)
    prefix = torch.cat([model.encode(x[s : s + 65536]) for s in range(0, len(x), 65536)])
    prefix = prefix.cpu().numpy().astype(np.int64)
    codes = np.concatenate([prefix, collision_codes(prefix, first_pass)[:, None]], axis=1)
    rebuilt = torch.cat([model.rebuild(torch.from_numpy(prefix[s : s + 65536]).to(device))
                         for s in range(0, len(x), 65536)]).cpu().numpy()  # fmt: skip
    stats = code_stats(codes, first_pass, k)
    stats["reconstruction_error"] = reconstruction_error(vectors, rebuilt, first_pass)
    return codes, stats


def reconstruction_error(vectors: np.ndarray, rebuilt: np.ndarray, items: np.ndarray) -> float:
    """The mean over `items` (a mask) of the squared distance between an item's vector and the
    vector rebuilt from its codes, divided by the dimension (8.12-f)."""
    diff = np.asarray(vectors, np.float64)[items] - np.asarray(rebuilt, np.float64)[items]
    return float((diff * diff).mean())


def kmeans_rebuilt(tok: Tokenizer, codes: np.ndarray) -> np.ndarray:
    """Residual k-means' rebuilt vectors: the sum of each item's centroids."""
    return sum(tok.centroids[level][codes[:, level]] for level in range(tok.levels))
