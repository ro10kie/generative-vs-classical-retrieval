"""Beam search constrained by a trie, with a KV cache (docs/design.md, 8.8-e)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gvcr.m2.beam import (
    Trie,
    as_scores,
    beam_search,
    beam_search_checkpoint2,
    beam_search_no_cache,
)
from gvcr.m2.genret import SemanticDecoder, Shape

SHAPE = Shape(sizes=(3, 3, 2), width=16, layers=2, heads=2, head_dim=8, ff=32, dropout=0.1,
              max_items=3)  # fmt: skip


def _setup(seed=0):
    torch.manual_seed(seed)
    model = SemanticDecoder(SHAPE).eval()
    rng = np.random.default_rng(seed)
    # Every one of the 18 possible semantic IDs is an item, in a shuffled order.
    all_ids = np.array([[a, b, c] for a in range(3) for b in range(3) for c in range(2)])
    codes = all_ids[rng.permutation(len(all_ids))]
    history = torch.from_numpy(codes[rng.integers(0, len(codes), (4, 3))])
    n_items = torch.tensor([3, 1, 2, 3])
    return model, codes, history, n_items


def _brute_force(model, codes, history, n_items, catalogue):
    """Every catalogue item's log-probability under teacher forcing, per case."""
    out = []
    for case in range(len(history)):
        target = torch.from_numpy(codes[catalogue])
        h = history[case : case + 1].expand(len(catalogue), -1, -1)
        n = n_items[case : case + 1].expand(len(catalogue))
        logp = F.log_softmax(model(h, n, target), -1)
        tokens = target + torch.tensor(SHAPE.offsets)
        out.append(logp.gather(2, tokens[..., None]).squeeze(-1).sum(1))
    return torch.stack(out)  # [cases, catalogue]


def test_enough_beams_give_the_exact_ranking():
    model, codes, history, n_items = _setup()
    catalogue = np.arange(len(codes))
    trie = Trie.build(codes, catalogue, SHAPE.sizes)
    items, scores = beam_search(model, history, n_items, trie, beams=len(catalogue))
    exact = _brute_force(model, codes, history, n_items, catalogue)
    for case in range(len(history)):
        order = torch.argsort(exact[case], descending=True)
        assert torch.allclose(scores[case], exact[case][order], atol=1e-5)
        assert set(items[case].tolist()) == set(catalogue.tolist())


def test_the_trie_keeps_lists_inside_the_catalogue():
    model, codes, history, n_items = _setup(1)
    catalogue = np.array([0, 3, 5, 6, 11, 17])
    trie = Trie.build(codes, catalogue, SHAPE.sizes)
    items, scores = beam_search(model, history, n_items, trie, beams=4)
    exact = _brute_force(model, codes, history, n_items, catalogue)
    for case in range(len(history)):
        assert set(items[case].tolist()) <= set(catalogue.tolist())
        assert len(set(items[case].tolist())) == 4
        assert (scores[case][:-1] >= scores[case][1:]).all()
    # More beams than catalogue items: the rest hold no item.
    items, scores = beam_search(model, history, n_items, trie, beams=8)
    assert (items[:, 6:] == -1).all() and torch.isinf(scores[:, 6:]).all()
    full = torch.sort(exact, descending=True).values
    assert torch.allclose(scores[:, :6], full, atol=1e-5)


def test_as_scores_puts_unlisted_items_at_minus_infinity():
    items = torch.tensor([[2, 0, -1]])
    scores = torch.tensor([[-0.5, -1.0, -torch.inf]])
    out = as_scores(items, scores, 4)
    assert out.tolist() == [[-1.0, -torch.inf, -0.5, -torch.inf]]


def test_a_shared_semantic_id_is_refused():
    codes = np.array([[0, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="share"):
        Trie.build(codes, np.arange(2), SHAPE.sizes)


# The three rungs of 8.12-e return the same lists: rung (1) is the search as checkpoint 2 left it,
# rung (0) the same search without a cache, rung (2) `beam_search`.

COLLIDING = Shape(sizes=(3, 2, 4), width=16, layers=2, heads=2, head_dim=8, ff=32, dropout=0.1,
                  max_items=3, dec_layers=3)  # fmt: skip


def _colliding_catalogue(rng, n=20):
    """Items whose first two codes are drawn with repetition, so that groups share them; the last
    position numbers the items of a group (8.8-b), as the collision code does."""
    from gvcr.m2.tokenizer import collision_codes

    prefix = rng.integers(0, 2, (n, 2))
    prefix[:, 0] = rng.integers(0, 3, n)
    col = collision_codes(prefix, np.ones(n, bool))
    keep = col < 4
    return np.concatenate([prefix, col[:, None]], 1)[keep]


@pytest.mark.parametrize("search", [beam_search, beam_search_no_cache])
@pytest.mark.parametrize("beams", [1, 3, 7, 40])
def test_every_rung_returns_the_lists_of_rung_one(search, beams):
    rng = np.random.default_rng(beams)
    torch.manual_seed(beams)
    model = SemanticDecoder(COLLIDING).eval()
    codes = _colliding_catalogue(rng)
    trie = Trie.build(codes, np.arange(len(codes)), COLLIDING.sizes)
    history = torch.from_numpy(codes[rng.integers(0, len(codes), (5, 3))])
    n_items = torch.tensor([3, 1, 2, 3, 1])
    ref_items, ref_scores = beam_search_checkpoint2(model, history, n_items, trie, beams)
    items, scores = search(model, history, n_items, trie, beams)
    assert torch.equal(items, ref_items)
    finite = torch.isfinite(ref_scores)
    assert torch.equal(torch.isfinite(scores), finite)
    assert torch.allclose(scores[finite], ref_scores[finite], atol=1e-5)
    if beams > len(codes):  # fewer paths than beams: the rest hold no item
        assert (items[:, len(codes) :] == -1).all()


def test_rung_one_with_enough_beams_is_exact():
    model, codes, history, n_items = _setup(2)
    catalogue = np.arange(len(codes))
    trie = Trie.build(codes, catalogue, SHAPE.sizes)
    _, scores = beam_search_checkpoint2(model, history, n_items, trie, len(catalogue))
    exact = _brute_force(model, codes, history, n_items, catalogue)
    assert torch.allclose(scores, torch.sort(exact, descending=True).values, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_the_graphed_search_returns_the_search_s_own_lists():
    from gvcr.m2.beam import GraphedSearch

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = SemanticDecoder(COLLIDING).cuda().eval()
    codes = _colliding_catalogue(rng)
    trie = Trie.build(codes, np.arange(len(codes)), COLLIDING.sizes).to("cuda")
    graphed = GraphedSearch(model, trie, 7)
    for b in (5, 3, 5):  # a new batch size records anew
        history = torch.from_numpy(codes[rng.integers(0, len(codes), (b, 3))]).cuda()
        n_items = torch.from_numpy(rng.integers(1, 4, b)).cuda()
        eager = beam_search(model, history, n_items, trie, 7)
        replayed = graphed(history, n_items)
        assert torch.equal(eager[0], replayed[0]) and torch.equal(eager[1], replayed[1])
    # A recording keeps its kernels: another precision records anew.
    before = torch.get_float32_matmul_precision()
    try:
        for precision in ("high", "highest"):
            torch.set_float32_matmul_precision(precision)
            graphed(history, n_items)
            assert graphed.recorded[0] == (len(history), precision)
    finally:
        torch.set_float32_matmul_precision(before)
