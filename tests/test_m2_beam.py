"""Beam search constrained by a trie, with a KV cache (docs/design.md, 8.8-e)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gvcr.m2.beam import Trie, as_scores, beam_search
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
