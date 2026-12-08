"""The semantic-ID decoder (docs/design.md, 8.8-d): its layers against PyTorch's own, and decoding
with a cache against decoding without one."""

import torch
from torch import nn

from gvcr.m2.genret import EOS, DecoderLayer, EncoderLayer, SemanticDecoder, Shape

SMALL = Shape(sizes=(5, 5, 5, 3), width=16, layers=2, heads=4, head_dim=4, ff=32, dropout=0.1,
              max_items=3)  # fmt: skip


def _copy_attention(ours, theirs: nn.MultiheadAttention):
    with torch.no_grad():
        w = theirs.in_proj_weight
        b = theirs.in_proj_bias
        d = ours.q.weight.shape[0]
        for i, lin in enumerate((ours.q, ours.k, ours.v)):
            lin.weight.copy_(w[i * d : (i + 1) * d])
            lin.bias.copy_(b[i * d : (i + 1) * d])
        ours.out.weight.copy_(theirs.out_proj.weight)
        ours.out.bias.copy_(theirs.out_proj.bias)


def _copy_ff_norms(ours, theirs, norms):
    with torch.no_grad():
        ours.ff.lin1.load_state_dict(theirs.linear1.state_dict())
        ours.ff.lin2.load_state_dict(theirs.linear2.state_dict())
        for mine, other in norms:
            mine.load_state_dict(other.state_dict())


def test_encoder_layer_matches_pytorch():
    torch.manual_seed(0)
    ours = EncoderLayer(SMALL).eval()
    theirs = nn.TransformerEncoderLayer(16, 4, 32, 0.1, activation="relu", batch_first=True,
                                        norm_first=True).eval()  # fmt: skip
    _copy_attention(ours.attn, theirs.self_attn)
    _copy_ff_norms(ours, theirs, [(ours.norm1, theirs.norm1), (ours.norm2, theirs.norm2)])
    x = torch.randn(3, 7, 16)
    keep = torch.tensor([[1] * 7, [1] * 5 + [0] * 2, [1] * 3 + [0] * 4], dtype=torch.bool)
    ours_out = ours(x, keep[:, None, None, :])
    theirs_out = theirs(x, src_key_padding_mask=~keep)
    for row, n in enumerate((7, 5, 3)):  # padded positions are not compared
        assert torch.allclose(ours_out[row, :n], theirs_out[row, :n], atol=1e-5)


def test_decoder_layer_matches_pytorch():
    torch.manual_seed(1)
    ours = DecoderLayer(SMALL).eval()
    theirs = nn.TransformerDecoderLayer(16, 4, 32, 0.1, activation="relu", batch_first=True,
                                        norm_first=True).eval()  # fmt: skip
    _copy_attention(ours.self_attn, theirs.self_attn)
    _copy_attention(ours.cross_attn, theirs.multihead_attn)
    _copy_ff_norms(ours, theirs, [(ours.norm1, theirs.norm1), (ours.norm2, theirs.norm2),
                                  (ours.norm3, theirs.norm3)])  # fmt: skip
    x, memory = torch.randn(2, 4, 16), torch.randn(2, 6, 16)
    keep = torch.tensor([[1] * 6, [1] * 4 + [0] * 2], dtype=torch.bool)
    kv = (ours.cross_attn.split(ours.cross_attn.k(memory)),
          ours.cross_attn.split(ours.cross_attn.v(memory)))  # fmt: skip
    ours_out, _ = ours(x, kv, keep[:, None, None, :])
    causal = nn.Transformer.generate_square_subsequent_mask(4)
    theirs_out = theirs(x, memory, tgt_mask=causal, memory_key_padding_mask=~keep)
    assert torch.allclose(ours_out, theirs_out, atol=1e-5)


def _model_and_inputs():
    torch.manual_seed(2)
    model = SemanticDecoder(SMALL).eval()
    codes = torch.randint(0, 3, (4, 3, 4))
    n_items = torch.tensor([3, 1, 2, 3])
    target = torch.randint(0, 3, (4, 4))
    return model, codes, n_items, target


def test_decoding_with_a_cache_gives_the_same_logits():
    model, codes, n_items, target = _model_and_inputs()
    full = model(codes, n_items, target)  # all four positions at once
    ids, lev, keep = model.encoder_input(codes, n_items)
    memory, mask = model.encode(ids, lev, keep)
    kv = model.memory_kv(memory)
    offsets = torch.tensor(SMALL.offsets)
    dec_ids = torch.cat([torch.full((4, 1), 3), (target + offsets)[:, :-1]], 1)
    caches, steps = None, []
    for p in range(4):
        logits, caches = model.decode(dec_ids[:, p : p + 1], p, kv, mask, caches)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_a_decoder_of_its_own_depth_decodes_the_same_with_a_cache():
    """8.11-d: `dec_layers` gives the decoder another depth than the encoder's."""
    import dataclasses

    deep = dataclasses.replace(SMALL, dec_layers=3)
    assert SMALL.decoder_layers == 2 and deep.decoder_layers == 3
    torch.manual_seed(0)
    model = SemanticDecoder(deep).eval()
    assert len(model.encoder) == 2 and len(model.decoder) == 3
    codes = torch.randint(0, 3, (4, 3, 4))
    n_items = torch.tensor([3, 1, 2, 3])
    target = torch.randint(0, 3, (4, 4))
    full = model(codes, n_items, target)
    ids, lev, keep = model.encoder_input(codes, n_items)
    memory, mask = model.encode(ids, lev, keep)
    kv = model.memory_kv(memory)
    assert len(kv) == 3
    dec_ids = torch.cat([torch.full((4, 1), 3), (target + torch.tensor(deep.offsets))[:, :-1]], 1)
    caches, steps = None, []
    for p in range(4):
        logits, caches = model.decode(dec_ids[:, p : p + 1], p, kv, mask, caches)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_leaving_the_decoders_depth_out_builds_the_same_model():
    import dataclasses

    torch.manual_seed(0)
    plain = SemanticDecoder(SMALL)
    torch.manual_seed(0)
    named = SemanticDecoder(dataclasses.replace(SMALL, dec_layers=SMALL.layers))
    a, b = plain.state_dict(), named.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_padding_after_the_history_changes_nothing():
    model, codes, n_items, target = _model_and_inputs()
    other = codes.clone()
    other[1, 1:] = 2  # items beyond the history's length are padding and must be ignored
    assert torch.allclose(model(codes, n_items, target)[1], model(other, n_items, target)[1])


def test_the_loss_trains():
    model, codes, n_items, target = _model_and_inputs()
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = model.loss(codes, n_items, target).item()
    for _ in range(50):
        opt.zero_grad()
        model.loss(codes, n_items, target).backward()
        opt.step()
    assert model.loss(codes, n_items, target).item() < first / 2


def test_the_end_token_has_its_own_level_whatever_the_history_length():
    model, codes, n_items, _ = _model_and_inputs()  # histories of 3, 1, 2 and 3 items
    ids, lev, _ = model.encoder_input(codes, n_items)
    at = 1 + n_items * model.s.length
    rows = torch.arange(len(codes))
    assert (ids[rows, at] == EOS).all()
    assert (lev[rows, at] == model.s.length).all()  # the special level, as the start token's
