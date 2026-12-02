"""Exact top-k retrieval with a trained two-tower model, on the organizers' click protocol
(docs/design.md, sections 4.4 and 6.3).

For every target position t of every sequence, the query is the session vector after position
t - 1 (the clicks before the target) and the prediction is the k items with the highest cosine
over the full catalogue (padding excluded; items already in the session allowed). Scored by
gvcr.click_protocol.score_click_predictions.

Feature delay (section 6.3b): with delay N seconds, the query for a target at time T is the
session vector after the last click at or before T - N; with no such click, the empty-session
vector. N = 0 is the plain protocol.
"""

from __future__ import annotations

import numpy as np
import torch

from gvcr.sequences import Sequences
from gvcr.two_tower import TwoTower


def query_positions(
    seq_ts: np.ndarray, lengths: np.ndarray, delay_s: int
) -> tuple[np.ndarray, ...]:
    """For a block of sequences: (row, t, j) for every target t >= 1, where j is the position
    whose session vector is the query (-1: empty session). `seq_ts` in milliseconds."""
    w = seq_ts.shape[1]
    pos = np.arange(w)
    rows, ts = np.nonzero((pos[None, :] >= 1) & (pos[None, :] < lengths[:, None]))
    if delay_s == 0:
        return rows, ts, ts - 1
    # j < t with ts[j] <= ts[t] - delay; the latest such j.
    t_time = seq_ts[rows, ts]
    ctx_time = seq_ts[rows]  # [m, w]
    ok = (pos[None, :] < ts[:, None]) & (ctx_time <= (t_time - 1000 * delay_s)[:, None])
    j = np.where(ok.any(1), w - 1 - np.argmax(ok[:, ::-1], axis=1), -1)
    return rows, ts, j


@torch.no_grad()
def query_vectors(
    model: TwoTower, seq: Sequences, delay_s: int = 0, device: str = "cpu", block: int = 1024
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(session ids, t, query vectors [m, d] float32) for all target positions of `seq`: the
    queries `top_k_targets` scores. For a sample of sequences (m x d floats in memory)."""
    model = model.to(device).eval()
    empty = model.empty_session().float()
    out_s, out_t, out_q = [], [], []
    for start in range(0, len(seq), block):
        sl = slice(start, start + block)
        states = model.session_states(torch.from_numpy(seq.items[sl]).to(device)).float()
        rows, ts, js = query_positions(seq.ts[sl], seq.lengths[sl], delay_s)
        r_t = torch.from_numpy(rows).to(device)
        queries = states[r_t, torch.from_numpy(np.maximum(js, 0)).to(device)]
        queries[torch.from_numpy(js < 0).to(device)] = empty
        out_s.append(seq.sessions[sl][rows])
        out_t.append(ts)
        out_q.append(queries.cpu().numpy())
    if not out_q:
        d = model.item.embedding_dim
        return np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros((0, d), np.float32)
    return np.concatenate(out_s), np.concatenate(out_t), np.concatenate(out_q)


@torch.no_grad()
def top_k_targets(
    model: TwoTower,
    seq: Sequences,
    k: int = 20,
    delay_s: int = 0,
    device: str = "cpu",
    block: int = 1024,
    query_chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(session ids, t, top-k item indices [m, k]) for all target positions of `seq`."""
    model = model.to(device).eval()
    dtype = torch.float16 if device == "cuda" else torch.float32
    items_t = model.item_vectors().to(dtype)  # [N, d]
    empty = model.empty_session().to(dtype)
    out_s, out_t, out_top = [], [], []
    for start in range(0, len(seq), block):
        sl = slice(start, start + block)
        items = torch.from_numpy(seq.items[sl]).to(device)
        states = model.session_states(items).to(dtype)  # [b, w, d]
        rows, ts, js = query_positions(seq.ts[sl], seq.lengths[sl], delay_s)
        r_t = torch.from_numpy(rows).to(device)
        j_t = torch.from_numpy(np.maximum(js, 0)).to(device)
        queries = states[r_t, j_t]
        no_context = torch.from_numpy(js < 0).to(device)
        queries[no_context] = empty
        for q0 in range(0, len(queries), query_chunk):
            scores = queries[q0 : q0 + query_chunk] @ items_t.T
            scores[:, 0] = float("-inf")  # padding is never a prediction
            out_top.append(scores.topk(k, dim=1).indices.int().cpu().numpy())
        out_s.append(seq.sessions[sl][rows])
        out_t.append(ts)
    if not out_top:
        return np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros((0, k), np.int32)
    return np.concatenate(out_s), np.concatenate(out_t), np.concatenate(out_top)


@torch.no_grad()
def session_top_k(
    model: TwoTower,
    seq: Sequences,
    k: int,
    device: str = "cpu",
    block: int = 1024,
    query_chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(session ids [n], item indices [n, k], cosines [n, k]) of each session's k best items
    after its last click: the query a recommendation for the session's next event would use."""
    model = model.to(device).eval()
    dtype = torch.float16 if device == "cuda" else torch.float32
    items_t = model.item_vectors().to(dtype)
    out_top, out_score = [], []
    for start in range(0, len(seq), block):
        sl = slice(start, start + block)
        states = model.session_states(torch.from_numpy(seq.items[sl]).to(device)).to(dtype)
        last = torch.from_numpy(seq.lengths[sl].astype(np.int64) - 1).to(device)
        queries = states[torch.arange(len(last), device=device), last]
        for q0 in range(0, len(queries), query_chunk):
            scores = queries[q0 : q0 + query_chunk] @ items_t.T
            scores[:, 0] = float("-inf")  # padding is never a prediction
            top = scores.topk(k, dim=1)
            out_top.append(top.indices.int().cpu().numpy())
            out_score.append(top.values.float().cpu().numpy())
    if not out_top:
        return np.zeros(0, np.int32), np.zeros((0, k), np.int32), np.zeros((0, k), np.float32)
    return seq.sessions, np.concatenate(out_top), np.concatenate(out_score)


def no_context_share(seq: Sequences, delay_s: int, block: int = 65_536) -> float:
    """Share of target positions with no click visible under the delay, which are scored with
    the empty-session vector (never fitted in training: no target sits at position 0)."""
    empty = total = 0
    for start in range(0, len(seq), block):
        sl = slice(start, start + block)
        _rows, _ts, js = query_positions(seq.ts[sl], seq.lengths[sl], delay_s)
        empty += int((js < 0).sum())
        total += len(js)
    return empty / total if total else 0.0
