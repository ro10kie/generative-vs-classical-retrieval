"""Beam search over semantic IDs, constrained by a trie of the catalogue, with a KV cache
(docs/design.md, 8.8-e).

The trie. The catalogue's items, sorted by their codes, give per code position l a table of the
prefixes of length l that occur ("nodes") and, for each node and code, the node it leads to, or -1
where no item continues that way. At the last position the "node" reached is the item itself.

The search. Each case keeps `beams` partial codes. At position l every beam's next-code log-
probabilities (a log-softmax over the whole vocabulary, as the model was trained) are added to the
beam's score; codes the trie does not allow are set to -inf; the best `beams` of all extensions are
kept. A case starts with one live beam, so no path is counted twice. After the last position each
beam is an item of the catalogue, scored by the log-probability of its whole semantic ID; a beam
whose score is -inf (fewer paths than beams) holds no item.

The cache. The encoder runs once per case; its keys and values for cross-attention are computed
once per case and shared by all its beams: at a step the beams are the queries of one attention
over the case's encoder output. Each beam keeps its own self-attention keys and values, reordered
with the beams. A step therefore costs one position per beam.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from gvcr.m2.genret import DEC_START, SemanticDecoder


@dataclass(frozen=True)
class Trie:
    children: list[torch.Tensor]  # per position l: [nodes at l, size_l] -> node at l+1, or -1
    item_of_leaf: torch.Tensor  # [leaves] -> item index

    @classmethod
    def build(cls, codes: np.ndarray, items: np.ndarray, sizes: tuple[int, ...]) -> Trie:
        """codes [n_items, L] of every item; `items`: the indices of the catalogue's items."""
        c = codes[items]
        children = []
        node = np.zeros(len(items), dtype=np.int64)  # every item starts at the root
        for l, size in enumerate(sizes):
            key = node * size + c[:, l]
            uniq, nxt = np.unique(key, return_inverse=True)
            table = np.full((int(node.max()) + 1, size), -1, dtype=np.int64)
            table[uniq // size, uniq % size] = np.arange(len(uniq))
            children.append(torch.from_numpy(table))
            node = nxt
        if len(np.unique(node)) != len(items):
            raise ValueError("two items of the catalogue share a semantic ID")
        leaf_item = np.empty(len(items), dtype=np.int64)
        leaf_item[node] = items
        return cls(children, torch.from_numpy(leaf_item))

    def to(self, device) -> Trie:
        return Trie([t.to(device) for t in self.children], self.item_of_leaf.to(device))


def _layer_step(layer, x, mem_kv, mem_mask, cache):
    """One decoder layer for one new position of every beam. x [b, B, w]; mem_kv: this layer's
    cross-attention keys and values [b, h, T, d]; cache: (keys, values) [b*B, h, t, d] or None.

    The self-attention is one query a row over the row's positions so far (at most the length of
    a semantic ID), computed directly: products, a softmax and a sum over those few positions.
    It is the layer's attention (its projections, a scale of 1 / sqrt(head_dim)); SDPA's
    kernels, made for long sequences, spent most of a large batch on it (8.12-e)."""
    b, beams, w = x.shape
    sa = layer.self_attn
    h = layer.norm1(x).reshape(b * beams, 1, w)
    q = sa.split(sa.q(h))  # [b*B, heads, 1, d]
    k, v = sa.split(sa.k(h)), sa.split(sa.v(h))
    if cache is not None:
        k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
    weights = ((q * k).sum(-1) * sa.head_dim**-0.5).softmax(-1)  # [b*B, heads, t]
    a = (weights[..., None] * v).sum(2)  # [b*B, heads, d]
    x = x + layer.drop1(sa.out(a.reshape(b, beams, -1)))
    x = x + layer.drop2(layer.cross_attn(layer.norm2(x), *mem_kv, mask=mem_mask))
    return x + layer.drop3(layer.ff(layer.norm3(x))), (k, v)


@torch.no_grad()
def beam_search(
    model: SemanticDecoder,
    codes: torch.Tensor,
    n_items: torch.Tensor,
    trie: Trie,
    beams: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Items [b, beams] (-1 where a beam holds none) and their log-probabilities [b, beams], best
    first, for histories `codes` [b, max_items, L] with `n_items` [b].

    Rung (2) of checkpoint 4 (docs/design.md, 8.12-e): the search of checkpoint 2
    (`beam_search_checkpoint2`) with these changes, each kept because it was faster by more than
    the spread of its timings and returned the same lists:
    - the first position runs one row per case, the only live beam, and the caches are then
      expanded to the beams, instead of carrying `beams` rows of which all but one are dead;
    - the self-attention over the cache is computed directly (`_layer_step`).
    The head's output is cast to float32 before the log-softmax (a no-op in float32; under
    bfloat16 it keeps the log-probabilities in float32)."""
    model.eval()
    s = model.s
    device = codes.device
    b = len(codes)
    ids, lev, keep = model.encoder_input(codes, n_items)
    memory, mem_mask = model.encode(ids, lev, keep)
    mem_kv = model.memory_kv(memory)
    offsets = s.offsets
    width = 1  # live rows per case: one at the first position, `beams` after it
    score = torch.zeros((b, width), device=device)
    node = torch.zeros((b, width), dtype=torch.long, device=device)
    token = torch.full((b, width), DEC_START, dtype=torch.long, device=device)
    caches = [None] * len(model.decoder)
    rows = torch.arange(b, device=device)[:, None]
    for l, size in enumerate(s.sizes):
        x = model.embed_decoder(token.reshape(b * width, 1), l).reshape(b, width, -1)
        for i, layer in enumerate(model.decoder):
            x, caches[i] = _layer_step(layer, x, mem_kv[i], mem_mask, caches[i])
        logp = F.log_softmax(model.head(model.dec_norm(x)).float(), dim=-1)  # [b, width, vocab]
        logp = logp[..., offsets[l] : offsets[l] + size]
        child = trie.children[l][node.clamp_min(0)]  # [b, width, size]
        allowed = (child >= 0) & (node >= 0)[..., None]
        total = torch.where(allowed, score[..., None] + logp, -torch.inf).reshape(b, -1)
        if total.shape[1] < beams:  # fewer extensions than beams: the rest hold no item
            total = F.pad(total, (0, beams - total.shape[1]), value=-torch.inf)
        score, flat = total.topk(beams, dim=1)
        flat = flat.clamp_max(width * size - 1)  # a padded place: its score is -inf
        parent, code = flat // size, flat % size
        node = torch.where(torch.isfinite(score), child.reshape(b, -1)[rows, flat], -1)
        token = code + offsets[l]
        if l + 1 < len(s.sizes):  # after the last position the caches are not needed
            index = (rows * width + parent).reshape(-1)
            caches = [(k[index], v[index]) for k, v in caches]
        width = beams
    item = torch.where(node >= 0, trie.item_of_leaf[node.clamp_min(0)], -1)
    return item, score


class GraphedSearch:
    """`beam_search` replayed from a CUDA graph (docs/design.md, 8.12-e, change 3: the fixed cost
    of a request). A request alone spends most of its time launching the search's few hundred
    small kernels one by one from Python. A CUDA graph records them once, for one batch size,
    and a replay launches them all at once: the same kernels on the same inputs, so the same
    outputs. The search is recorded at the first call with a batch size and a matrix-product
    precision (a recording keeps the kernels it was made with: one made under TF32 replays TF32
    products whatever the precision set later), after warm-up runs on a side stream, as
    torch.cuda.graph asks; a call copies its inputs into the recorded input tensors, replays, and
    returns copies of the recorded outputs. One recording is kept at a time: another batch size
    or precision records anew, so that the memory a recording holds is bounded. The model's
    weights and the trie must not move while it is used."""

    def __init__(self, model: SemanticDecoder, trie: Trie, beams: int, search=None):
        self.model, self.trie, self.beams = model, trie, beams
        self.search = search or beam_search
        self.recorded: tuple | None = None  # ((batch, precision), graph, inputs, outputs...)

    def _record(self, codes: torch.Tensor, n_items: torch.Tensor) -> None:
        self.recorded = None  # the previous recording's memory is freed first
        torch.cuda.empty_cache()
        codes_in, n_in = codes.clone(), n_items.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up: lazy initialisation happens outside the graph
            for _ in range(3):
                self.search(self.model, codes_in, n_in, self.trie, self.beams)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            items, scores = self.search(self.model, codes_in, n_in, self.trie, self.beams)
        key = (len(codes), torch.get_float32_matmul_precision())
        self.recorded = (key, graph, codes_in, n_in, items, scores)

    @torch.no_grad()
    def __call__(self, codes: torch.Tensor, n_items: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.recorded is None or self.recorded[0] != (
            len(codes),
            torch.get_float32_matmul_precision(),
        ):
            self._record(codes, n_items)
        _, graph, codes_in, n_in, items, scores = self.recorded
        codes_in.copy_(codes)
        n_in.copy_(n_items)
        graph.replay()
        return items.clone(), scores.clone()


# Reference searches (docs/design.md, 8.12-e). The campaign of checkpoint 4 times three rungs of
# the same search, which return the same lists: (0) without a cache, (1) the search as checkpoint
# 2 left it, and (2) `beam_search` above, after the profiled changes. (0) and (1) are kept here
# for the timing campaign and the tests only; no scoring function calls them.


def _layer_step_checkpoint2(layer, x, mem_kv, mem_mask, cache):
    """Rung (1)'s decoder layer for one new position of every beam, as checkpoint 2 left it."""
    b, beams, w = x.shape
    h = layer.norm1(x).reshape(b * beams, 1, w)
    k = layer.self_attn.split(layer.self_attn.k(h))
    v = layer.self_attn.split(layer.self_attn.v(h))
    if cache is not None:
        k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
    a = layer.self_attn(h, k, v)
    x = x + layer.drop1(a.reshape(b, beams, w))
    x = x + layer.drop2(layer.cross_attn(layer.norm2(x), *mem_kv, mask=mem_mask))
    return x + layer.drop3(layer.ff(layer.norm3(x))), (k, v)


@torch.no_grad()
def beam_search_checkpoint2(
    model: SemanticDecoder,
    codes: torch.Tensor,
    n_items: torch.Tensor,
    trie: Trie,
    beams: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rung (1): `beam_search` as checkpoint 2 left it (commit a0f8b4f). The cache and the
    batching are those of the module's docstring; every position carries `beams` rows per case,
    also at the first, where only one is live."""
    model.eval()
    s = model.s
    device = codes.device
    b = len(codes)
    ids, lev, keep = model.encoder_input(codes, n_items)
    memory, mem_mask = model.encode(ids, lev, keep)
    mem_kv = model.memory_kv(memory)
    offsets = s.offsets
    score = torch.full((b, beams), -torch.inf, device=device)
    score[:, 0] = 0.0
    node = torch.zeros((b, beams), dtype=torch.long, device=device)
    token = torch.full((b, beams), DEC_START, dtype=torch.long, device=device)
    caches = [None] * len(model.decoder)
    rows = torch.arange(b, device=device)[:, None]
    for l, size in enumerate(s.sizes):
        x = model.embed_decoder(token.reshape(b * beams, 1), l).reshape(b, beams, -1)
        for i, layer in enumerate(model.decoder):
            x, caches[i] = _layer_step_checkpoint2(layer, x, mem_kv[i], mem_mask, caches[i])
        logp = F.log_softmax(model.head(model.dec_norm(x)), dim=-1)  # [b, B, vocab]
        logp = logp[..., offsets[l] : offsets[l] + size]
        child = trie.children[l][node.clamp_min(0)]  # [b, B, size]
        allowed = (child >= 0) & (node >= 0)[..., None]
        total = torch.where(allowed, score[..., None] + logp, -torch.inf).reshape(b, -1)
        score, flat = total.topk(beams, dim=1)
        parent, code = flat // size, flat % size
        node = torch.where(torch.isfinite(score), child.reshape(b, -1)[rows, flat], -1)
        token = code + offsets[l]
        if l + 1 < len(s.sizes):
            index = (rows * beams + parent).reshape(-1)
            caches = [(k[index], v[index]) for k, v in caches]
    item = torch.where(node >= 0, trie.item_of_leaf[node.clamp_min(0)], -1)
    return item, score


@torch.no_grad()
def beam_search_no_cache(
    model: SemanticDecoder,
    codes: torch.Tensor,
    n_items: torch.Tensor,
    trie: Trie,
    beams: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rung (0): the same search without a cache. The encoder runs once per case, but its output
    is repeated for every beam, so the cross-attention's keys and values are computed for every
    beam; at every position the decoder runs over the whole prefix of every beam (1 + 2 + ... +
    L positions in all). The beams, the trie and the top-k are those of rung (1)."""
    model.eval()
    s = model.s
    device = codes.device
    b = len(codes)
    ids, lev, keep = model.encoder_input(codes, n_items)
    memory, mem_mask = model.encode(ids, lev, keep)
    mem_kv = model.memory_kv(memory.repeat_interleave(beams, 0))  # [b*B, h, T, d] per layer
    mem_mask = mem_mask.repeat_interleave(beams, 0)
    offsets = s.offsets
    score = torch.full((b, beams), -torch.inf, device=device)
    score[:, 0] = 0.0
    node = torch.zeros((b, beams), dtype=torch.long, device=device)
    prefix = torch.full((b * beams, 1), DEC_START, dtype=torch.long, device=device)
    rows = torch.arange(b, device=device)[:, None]
    for l, size in enumerate(s.sizes):
        logits, _ = model.decode(prefix, 0, mem_kv, mem_mask)  # over the whole prefix
        logp = F.log_softmax(logits[:, -1], dim=-1).reshape(b, beams, -1)
        logp = logp[..., offsets[l] : offsets[l] + size]
        child = trie.children[l][node.clamp_min(0)]
        allowed = (child >= 0) & (node >= 0)[..., None]
        total = torch.where(allowed, score[..., None] + logp, -torch.inf).reshape(b, -1)
        score, flat = total.topk(beams, dim=1)
        parent, code = flat // size, flat % size
        node = torch.where(torch.isfinite(score), child.reshape(b, -1)[rows, flat], -1)
        kept = prefix.reshape(b, beams, -1)[rows, parent].reshape(b * beams, -1)
        prefix = torch.cat([kept, (code + offsets[l]).reshape(-1, 1)], 1)
    item = torch.where(node >= 0, trie.item_of_leaf[node.clamp_min(0)], -1)
    return item, score


def as_scores(items: torch.Tensor, scores: torch.Tensor, n_items: int) -> torch.Tensor:
    """The harness's form of the lists (8.3-f): each listed item's score, -inf elsewhere."""
    out = torch.full((len(items), n_items), -torch.inf, device=items.device)
    found = items >= 0
    rows = torch.arange(len(items), device=items.device)[:, None].expand_as(items)
    out[rows[found], items[found]] = scores[found]
    return out
