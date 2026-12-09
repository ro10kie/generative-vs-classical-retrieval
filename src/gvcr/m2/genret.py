"""The semantic-ID decoder of milestone 2: an encoder-decoder of standard Transformer layers
(docs/design.md, 8.8-d), and its decoding with a KV cache.

Tokens. 0 is padding, 1 starts and 2 ends the encoder's input, 3 starts the decoder's. Code c at
position l of an item's semantic ID is token 4 + offset[l] + c, each position with its own block
(as SpecGR's tokenizer). The encoder reads [1] + the codes of the last 20 history items, oldest
first + [2]; the decoder reads [3, code_0, ..., code_{L-2}] and is trained to emit the L codes of
the target (teacher forcing, cross-entropy over the vocabulary).

Layers. Pre-LayerNorm: x + Dropout(Attention(LN(x))), then x + Dropout(FF(LN(x))), with a final
LN after each stack; ReLU feed-forward; learned absolute positions, plus in both stacks a learned
embedding of each token's code position. Attention has `heads` heads of `head_dim`, which need not
multiply to the model width (SpecGR's reference size: width 64, 4 heads of 64). The two stacks
have `layers` layers each, unless `dec_layers` gives the decoder another number (8.11-d).

Cache. For decoding, each decoder layer keeps the keys and values of the steps so far (self-
attention) and of the encoder's output (cross-attention, computed once per case); a step then
costs one position. `decode_step` with a cache and a full recomputation give the same logits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

PAD, BOS, EOS, DEC_START = 0, 1, 2, 3
FIRST_CODE = 4


@dataclass(frozen=True)
class Shape:
    sizes: tuple[int, ...]  # codes per position of a semantic ID
    width: int
    layers: int
    heads: int
    head_dim: int
    ff: int
    dropout: float
    max_items: int  # history items read
    dec_layers: int | None = None  # the decoder's layers, when they are not `layers` (8.11-d)

    @property
    def length(self) -> int:
        return len(self.sizes)

    @property
    def decoder_layers(self) -> int:
        return self.layers if self.dec_layers is None else self.dec_layers

    @property
    def vocab(self) -> int:
        return FIRST_CODE + sum(self.sizes)

    @property
    def offsets(self) -> list[int]:
        return [FIRST_CODE + sum(self.sizes[:l]) for l in range(self.length)]


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int, dropout: float):
        super().__init__()
        self.heads, self.head_dim, self.p = heads, head_dim, dropout
        inner = heads * head_dim
        self.q = nn.Linear(width, inner)
        self.k = nn.Linear(width, inner)
        self.v = nn.Linear(width, inner)
        self.out = nn.Linear(inner, width)

    def split(self, x: torch.Tensor) -> torch.Tensor:  # [b, n, inner] -> [b, h, n, d]
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, q_in, k, v, mask=None, causal=False) -> torch.Tensor:
        q = self.split(self.q(q_in))
        p = self.p if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p, is_causal=causal)
        b, h, n, d = a.shape
        return self.out(a.transpose(1, 2).reshape(b, n, h * d))


class FeedForward(nn.Module):
    def __init__(self, width: int, ff: int, dropout: float):
        super().__init__()
        self.lin1, self.lin2, self.drop = (
            nn.Linear(width, ff),
            nn.Linear(ff, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.lin2(self.drop(F.relu(self.lin1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, s: Shape):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(s.width), nn.LayerNorm(s.width)
        self.attn = Attention(s.width, s.heads, s.head_dim, s.dropout)
        self.ff = FeedForward(s.width, s.ff, s.dropout)
        self.drop1, self.drop2 = nn.Dropout(s.dropout), nn.Dropout(s.dropout)

    def forward(self, x, key_mask):
        h = self.norm1(x)
        a = self.attn(h, self.attn.split(self.attn.k(h)), self.attn.split(self.attn.v(h)), key_mask)
        x = x + self.drop1(a)
        return x + self.drop2(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, s: Shape):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(s.width) for _ in range(3))
        self.self_attn = Attention(s.width, s.heads, s.head_dim, s.dropout)
        self.cross_attn = Attention(s.width, s.heads, s.head_dim, s.dropout)
        self.ff = FeedForward(s.width, s.ff, s.dropout)
        self.drop1, self.drop2, self.drop3 = (nn.Dropout(s.dropout) for _ in range(3))

    def forward(self, x, memory_kv, memory_mask, cache=None):
        """x: the new positions [b, n, w]. cache: this layer's (keys, values) of earlier
        positions, or None. Returns the output and the keys and values including x's."""
        h = self.norm1(x)
        k, v = self.self_attn.split(self.self_attn.k(h)), self.self_attn.split(self.self_attn.v(h))
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        # Causal over all positions; with a cache the new positions are the last ones.
        n, total = x.shape[1], k.shape[2]
        causal = torch.ones(n, total, dtype=torch.bool, device=x.device).tril(total - n)
        x = x + self.drop1(self.self_attn(h, k, v, mask=causal))
        x = x + self.drop2(self.cross_attn(self.norm2(x), *memory_kv, mask=memory_mask))
        return x + self.drop3(self.ff(self.norm3(x))), (k, v)


class SemanticDecoder(nn.Module):
    def __init__(self, s: Shape):
        super().__init__()
        self.s = s
        self.embed = nn.Embedding(s.vocab, s.width, padding_idx=PAD)
        self.enc_pos = nn.Embedding(s.max_items * s.length + 2, s.width)
        self.dec_pos = nn.Embedding(s.length, s.width)
        self.level = nn.Embedding(s.length + 1, s.width)  # code position; the last row: special
        self.encoder = nn.ModuleList(EncoderLayer(s) for _ in range(s.layers))
        self.decoder = nn.ModuleList(DecoderLayer(s) for _ in range(s.decoder_layers))
        self.enc_norm, self.dec_norm = nn.LayerNorm(s.width), nn.LayerNorm(s.width)
        self.head = nn.Linear(s.width, s.vocab)
        self.drop = nn.Dropout(s.dropout)
        # Each code position's first token, on the model's device; not part of a checkpoint. Kept
        # here so that building the input copies nothing from the host (a CUDA graph records no
        # such copy, gvcr.m2.beam.GraphedSearch).
        self.register_buffer("code_offsets", torch.tensor(s.offsets), persistent=False)

    def encoder_input(self, codes: torch.Tensor, n_items: torch.Tensor):
        """codes [b, max_items, L] of the history, oldest first, left-aligned; n_items [b].
        Returns token ids [b, T], their code positions, and the padding mask."""
        b, m, L = codes.shape
        tokens = codes + self.code_offsets  # [b, m, L]
        present = torch.arange(m, device=codes.device)[None, :] < n_items[:, None]
        tokens = torch.where(present[..., None], tokens, PAD).reshape(b, m * L)
        level = torch.arange(L, device=codes.device).repeat(m)[None, :].expand(b, -1)
        bos = torch.full((b, 1), BOS, device=codes.device)
        ids = torch.cat([bos, tokens, torch.full((b, 1), PAD, device=codes.device)], 1)
        rows = torch.arange(b, device=codes.device)
        ids[rows, 1 + n_items * L] = EOS  # end token right after the last code
        lev = torch.cat([torch.full((b, 1), L, device=codes.device), level,
                         torch.full((b, 1), L, device=codes.device)], 1)  # fmt: skip
        lev[rows, 1 + n_items * L] = L  # the end token, not code position 0
        return ids, lev, ids != PAD

    def encode(self, ids, lev, keep):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.drop(self.embed(ids) + self.enc_pos(pos)[None] + self.level(lev))
        mask = keep[:, None, None, :]  # attend to real tokens only
        for layer in self.encoder:
            x = layer(x, mask)
        return self.enc_norm(x), mask

    def memory_kv(self, memory):
        return [(l.cross_attn.split(l.cross_attn.k(memory)), l.cross_attn.split(l.cross_attn.v(memory)))
                for l in self.decoder]  # fmt: skip

    def decode(self, dec_ids, start: int, memory_kv, mask, caches=None):
        """Run the decoder over positions start..start+n-1 (dec_ids [b, n]); returns logits
        [b, n, vocab] and the updated caches."""
        x = self.embed_decoder(dec_ids, start)
        new = []
        for i, layer in enumerate(self.decoder):
            x, kv = layer(x, memory_kv[i], mask, None if caches is None else caches[i])
            new.append(kv)
        return self.head(self.dec_norm(x)), new

    def embed_decoder(self, dec_ids: torch.Tensor, start: int) -> torch.Tensor:
        """Embeddings of decoder tokens at positions start, start + 1, ... ([b, n] -> [b, n, w])."""
        n = dec_ids.shape[1]
        pos = torch.arange(start, start + n, device=dec_ids.device)
        # The start token is special; the code at decoder position p is from code position p - 1.
        lev = torch.where(pos == 0, self.s.length, pos - 1)
        return self.drop(self.embed(dec_ids) + self.dec_pos(pos)[None] + self.level(lev)[None])

    def forward(self, codes, n_items, target):
        """Teacher-forced logits [b, L, vocab] for the target's codes [b, L]."""
        ids, lev, keep = self.encoder_input(codes, n_items)
        memory, mask = self.encode(ids, lev, keep)
        offsets = torch.tensor(self.s.offsets, device=target.device)
        start = torch.full((len(target), 1), DEC_START, device=target.device)
        dec_ids = torch.cat([start, (target + offsets)[:, :-1]], 1)
        logits, _ = self.decode(dec_ids, 0, self.memory_kv(memory), mask)
        return logits

    def loss(self, codes, n_items, target):
        logits = self.forward(codes, n_items, target)
        offsets = torch.tensor(self.s.offsets, device=target.device)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), (target + offsets).reshape(-1))
