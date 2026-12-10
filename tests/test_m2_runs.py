"""Run functions of the generative retriever and the content two-tower (docs/design.md, 8.8):
the error analysis of a trained decoder, the content tower's runs, and the provenance a launched
run records."""

import hashlib
import json

import numpy as np
import polars as pl
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2.data import M2Paths, convert
from gvcr.m2.harness import catalogue, load_dataset
from gvcr.m2.runs import (
    checkpoint_name,
    code_depth,
    content_slices,
    genret_slices,
    train_content_valid,
    train_genret_valid,
    write_sasrec_valid,
)
from gvcr.m2.text import embeddings_path

GENRET = {"collision_codes": 16, "levels": 2, "codebook": 3, "kmeans_iter": 20, "width": 16, "layers": 1, "heads": 2,
          "head_dim": 8, "ff": 32, "dropout": 0.1, "lr": 0.01, "warmup": 2, "weight_decay": 0.0,
          "batch_size": 8, "max_steps": 8, "eval_every": 4, "patience": 5, "beams": 3,
          "eval_chunk": 4, "seeds": [0]}  # fmt: skip
CONTENT = {"logq_items": "trained", "dim": 8, "hidden": 16, "item_hidden": 16, "temperature": 0.05, "n_uniform": 1000,
           "lr": 0.01, "batch_size": 8, "max_epochs": 2, "patience": 5, "seeds": [0]}  # fmt: skip


@pytest.fixture
def cfg(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=3)
    convert(cfg)
    ds = load_dataset(cfg)
    vectors = np.random.default_rng(0).standard_normal((ds.n_items, 6)).astype(np.float32)
    np.save(embeddings_path(M2Paths.from_config(cfg)), vectors)
    return {**cfg, "genret_reference": GENRET, "content": CONTENT}


def test_code_depth_counts_the_leading_codes_a_list_shares_with_the_target():
    codes = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
    listed = np.array([[3, -1], [2, 3], [1, 2], [2, 0], [-1, -1]])
    target = np.zeros(5, dtype=np.int64)  # item 0 every time
    assert code_depth(listed, codes, target).tolist() == [0, 1, 2, 3, 0]


def test_slices_of_a_trained_decoder_agree_with_its_training_run(cfg, tmp_path):
    out = train_genret_valid(cfg, "genret_reference", 0, "cpu", tmp_path / "ck")
    rec = genret_slices(cfg, "genret_reference", 0, tmp_path / "ck", "cpu")
    for k in ("ndcg@1", "recall@3"):
        assert rec["metrics"]["all"][k] == pytest.approx(out["metrics"]["all"][k])
    # The list holds max(ks) = beams items: a hit is a list item with all of the target's codes.
    full = str(rec["code_depth"]["positions"])
    assert rec["code_depth"]["all"][full] == pytest.approx(rec["metrics"]["all"]["recall@3"])
    assert rec["code_depth"]["seen_missed"][full] == 0.0
    groups = rec["first_code_rank"].values()
    assert sum(g["cases"] for g in groups) == rec["metrics"]["all"]["cases"]
    for g in groups:  # the shares of a group's ranks add up to one
        assert sum(v for k, v in g.items() if k != "cases") == pytest.approx(min(1, g["cases"]))
    assert (tmp_path / "results" / "slices" / f"genret-{rec['config_hash']}-seed0.json").exists()


def test_the_content_tower_trains_and_writes_its_record(cfg, tmp_path):
    out = train_content_valid(cfg, "content", 0, "cpu", tmp_path / "ck")
    assert out["checkpoint"] == checkpoint_name(cfg, "content", 0)
    assert out["checkpoint"].startswith("content-")
    assert (tmp_path / "ck" / out["checkpoint"]).exists()
    path = write_sasrec_valid(cfg, "content", 0, out)
    record = json.loads(path.read_text())
    assert path.name.startswith("content-") and record["rung"] == "content"
    assert record["config"]["content"]["dim"] == CONTENT["dim"] and "seeds" not in record["config"]


def test_slices_of_a_trained_content_tower_agree_with_its_training_run(cfg, tmp_path):
    out = train_content_valid(cfg, "content", 0, "cpu", tmp_path / "ck")
    rec = content_slices(cfg, "content", 0, tmp_path / "ck", "cpu")
    for k in ("ndcg@1", "recall@3"):
        assert rec["metrics"]["all"][k] == pytest.approx(out["metrics"]["all"][k])
    assert (tmp_path / "results" / "slices" / f"content-{rec['config_hash']}-seed0.json").exists()


def test_a_content_tower_with_a_prior_reports_its_beta_and_content_alone(cfg, tmp_path):
    from gvcr.m2.runs import prior_sweep, run_content_test, rung_config, write_prior_sweep

    plain_key = rung_config(cfg, "content")[0]
    cfg = {**cfg, "popularity": {"days": 0}}  # the window the prior counts in: all training rows
    section = dict(CONTENT, n_uniform=0, logq="none", prior_betas=[0, 0.5, 1])
    with_prior = {**cfg, "content": section}
    key, config = rung_config(with_prior, "content")
    assert key != plain_key and config["popularity"] == {"days": 0}
    assert rung_config({**with_prior, "popularity": {"days": 30}}, "content")[0] != key
    # The beta a later seed reports at is no part of the configuration.
    fixed = {**cfg, "content": dict(section, prior_beta=1)}
    assert rung_config(fixed, "content")[0] == key
    ck = tmp_path / "ck"
    out = train_content_valid(with_prior, "content", 0, "cpu", ck)
    kept = out["prior"]
    assert kept["beta"] == kept["best_beta"] and kept["days"] == cfg["popularity"]["days"]
    assert out["metrics"] == kept["by_beta"][f"{kept['beta']:g}"]["metrics"]
    assert out["content_alone"]["metrics"] == kept["by_beta"]["0"]["metrics"]
    at_one = train_content_valid(fixed, "content", 0, "cpu", ck)  # from the finished checkpoint
    assert at_one["prior"]["beta"] == 1.0 and at_one["metrics"] == kept["by_beta"]["1"]["metrics"]
    rec = content_slices(with_prior, "content", 0, ck, "cpu")
    assert rec["prior"]["beta"] == kept["beta"]
    for k in ("ndcg@1", "recall@3"):
        assert rec["metrics"]["all"][k] == pytest.approx(out["metrics"]["all"][k])
        alone = rec["content_alone"]["metrics"]["all"][k]
        assert alone == pytest.approx(out["content_alone"]["metrics"]["all"][k])
    assert set(rec["content_alone"]["slices"]) == set(rec["slices"])
    # Nothing trained: the kept model, and the untrained list, with the prior at every beta.
    sweep = prior_sweep(with_prior, "content", 0, ck, "cpu", [0.0, 1.0])
    assert set(sweep["by_beta"]) == {"0", "1"} and sweep["rung"] == "content"
    rows = sweep["by_beta"]["0"]["target_training_rows"]
    assert (
        sum(g["cases"] for g in rows.values()) == sweep["by_beta"]["0"]["metrics"]["all"]["cases"]
    )
    assert write_prior_sweep(with_prior, sweep).name == f"content-{key}-seed0-days0.json"
    untrained = prior_sweep(with_prior, "content", 0, None, "cpu", [0.0, 1.0], untrained=True)
    assert untrained["rung"] == "text_neighbours" and "checkpoint" not in untrained
    assert write_prior_sweep(with_prior, untrained).name.startswith("text_neighbours-")
    # A tower trained without a prior can be swept in any window: the window is the record's.
    train_content_valid(cfg, "content", 0, "cpu", ck)
    other = prior_sweep({**cfg, "popularity": {"days": 30}}, "content", 0, ck, "cpu", [0.0])
    assert other["prior"]["days"] == 30 and other["config_hash"] == plain_key
    assert write_prior_sweep(cfg, other).name == f"content-{plain_key}-seed0-days30.json"
    # The test step does not score a prior yet: it refuses before reading anything.
    with pytest.raises(NotImplementedError, match="prior"):
        run_content_test(with_prior, ck, allow_heldout=True, expect={"final": key})


@pytest.mark.parametrize("tenth", [False, True])
@pytest.mark.parametrize("fixed", [None, 4.0])
def test_a_prior_that_changes_ranks_is_recorded_as_an_independent_scoring_gives_it(
    cfg, tmp_path, monkeypatch, tenth, fixed
):
    """The window cuts the training rows, so the prior moves ranks and the betas keep different
    passes. Every number of the record is set against a scoring written here."""
    from gvcr.m2 import baselines, content, runs
    from gvcr.m2.harness import Cases, cases, evaluate, training

    monkeypatch.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    days, betas, ks = 450, [0, 0.25, 1, 4], [1, 3, 5]
    section = dict(CONTENT, n_uniform=0, logq="none", max_epochs=6, patience=9, prior_betas=betas)
    if fixed is not None:
        section["prior_beta"] = fixed
    ev = {**cfg["eval"], "ks": ks, "select": "ndcg@3"}
    cfg = {**cfg, "eval": ev, "popularity": {"days": days}, "content": section}
    ds = load_dataset(cfg)
    vectors = np.load(embeddings_path(M2Paths.from_config(cfg)))
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    # The prior from the rows themselves: training rows of the last `days` before the cut-off.
    start = cfg["split"]["valid_start_ms"]
    in_window = (ds.period == 0) & (ds.ts >= start - days)
    counts = np.bincount(ds.item[in_window], minlength=ds.n_items).astype(np.float64)
    assert 0 < in_window.sum() < (ds.period == 0).sum() and (counts[~ds.item_seen] == 0).all()
    prior = np.log((counts + 1) / (counts[counts > 0] + 1).sum())
    assert np.array_equal(runs.content_prior(cfg, "content", tr), prior)
    popularity = runs._popularity(cfg, tr)  # the popularity rung's own counts in that window
    assert np.array_equal(np.where(np.isfinite(popularity), popularity, 0), counts)

    def by_hand(weights, beta, cs):
        model = content.ContentTwoTower(6, section)
        model.load_state_dict(weights)
        model.eval()

        def fn(history, hist_len):
            with torch.no_grad():
                items = model.item_vectors(torch.from_numpy(vectors))
                h = torch.from_numpy(np.where(history >= 0, history, 0))
                q = model.queries(items[h], torch.from_numpy(hist_len.astype(np.int64)))
                return q @ items.T + np.float32(beta * 0.05) * torch.from_numpy(prior).float()

        return evaluate(fn, ds, cs, ks, 4)

    def half(cs, *_):
        keep = cs.user % 2 == 0
        return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                     cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip

    monkeypatch.setattr(runs, "development_tenth", half)
    if tenth:
        cfg = {**cfg, "eval": {**ev, "select_on_tenth": True}}
    selected_on = half(valid) if tenth else valid
    ck = tmp_path / "ck"
    out = train_content_valid(cfg, "content", 0, "cpu", ck)
    state = torch.load(ck / out["checkpoint"], weights_only=False)["state"]
    kept = state["by_beta"]
    assert len({e["best_epoch"] for e in kept.values()}) > 1  # the betas do keep different passes
    assert len({e["best"] for e in kept.values()}) > 1
    beta = state["best_beta"] if fixed is None else fixed
    entry, zero = kept[content.beta_key(beta)], kept["0"]
    assert out["prior"]["beta"] == beta and out["prior"]["days"] == days
    assert out["best_epoch"] == entry["best_epoch"]
    assert out["metrics"] == by_hand(entry["best_state"], beta, valid)
    assert out["content_alone"]["best_epoch"] == zero["best_epoch"]
    assert out["content_alone"]["metrics"] == by_hand(zero["best_state"], 0.0, valid)
    for key, e in out["prior"]["by_beta"].items():  # what the run selected on, beta by beta
        assert e["metrics"] == by_hand(kept[key]["best_state"], float(key), selected_on)
    if tenth:
        assert out["selection"]["cases"] == len(selected_on) < len(valid)
        assert out["selection"]["metrics"] == by_hand(entry["best_state"], beta, selected_on)
        alone = out["content_alone"]["selection"]["metrics"]
        assert alone == by_hand(zero["best_state"], 0.0, selected_on)
    else:
        assert "selection" not in out and "selection" not in out["content_alone"]
    rec = content_slices(cfg, "content", 0, ck, "cpu")
    assert rec["prior"]["beta"] == beta and rec["metrics"] == out["metrics"]
    assert rec["content_alone"]["metrics"] == out["content_alone"]["metrics"]
    json.dumps(out, default=str)  # the record serialises
    # Another seed reports at the beta seed 0 kept: without it, it is refused before training.
    if fixed is None:
        with pytest.raises(ValueError, match="set prior_beta"):
            train_content_valid(cfg, "content", 1, "cpu", ck)
        with pytest.raises(ValueError, match="set prior_beta"):
            content_slices(cfg, "content", 1, ck, "cpu")
        assert not (ck / checkpoint_name(cfg, "content", 1)).exists()
    # Nothing trained: a tower without a prior, swept in that window, and the untrained list.
    plain = {**cfg, "content": {k: v for k, v in section.items() if not k.startswith("prior")}}
    base = train_content_valid(plain, "content", 0, "cpu", tmp_path / "plain")
    weights = torch.load(tmp_path / "plain" / base["checkpoint"], weights_only=False)["state"]
    sweep = runs.prior_sweep(plain, "content", 0, tmp_path / "plain", "cpu", [0.0, 0.25, 4.0])
    for b in (0.0, 0.25, 4.0):
        row = sweep["by_beta"][content.beta_key(b)]["metrics"]
        assert row == by_hand(weights["best_state"], b, valid)
    untrained = runs.prior_sweep(plain, "content", 0, None, "cpu", [0.0, 4.0], untrained=True)
    reference = runs.baseline_valid_payload(plain, runs.TEXT_NEIGHBOURS)["metrics"]
    assert untrained["by_beta"]["0"]["metrics"] == reference != untrained["by_beta"]["4"]["metrics"]


@pytest.mark.parametrize("tenth", [False, True])
def test_a_decoder_list_with_the_window_term_is_recorded_as_a_scoring_by_hand_gives_it(
    cfg, tmp_path, monkeypatch, tenth
):
    """8.11-j for the decoder: the items its beam search lists take the term before they are
    ranked, and the search is unchanged. The list is longer than the largest K, so the term also
    changes which items the first K are. Every number is set against a scoring written here."""
    import shutil

    from gvcr.m2 import baselines, genret_train, runs
    from gvcr.m2.beam import Trie, beam_search
    from gvcr.m2.harness import MISS, Cases, cases, error_slices, metrics
    from gvcr.provenance import file_digest

    monkeypatch.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    days, betas, ks, beams = 300, [0, 0.25, 0.5, 0.75, 1, 1.5, 2], [1, 3, 5], 6
    section = dict(GENRET, beams=beams, seeds=[0, 1])
    ev = {**cfg["eval"], "ks": ks, "select": "ndcg@3"}
    cfg = {**cfg, "eval": ev, "popularity": {"days": days}, "genret_reference": section}
    ds = load_dataset(cfg)
    valid = cases(ds, "valid", 3)
    in_training = ds.period == 0
    in_window = in_training & (ds.ts >= cfg["split"]["valid_start_ms"] - days)
    c_all = np.bincount(ds.item[in_training], minlength=ds.n_items)
    c_window = np.bincount(ds.item[in_window], minlength=ds.n_items)
    assert 0 < in_window.sum() < in_training.sum()
    term = np.log((c_window + 1) / (c_all + 1)).astype(np.float32)
    assert (term[~ds.item_seen] == 0).all() and (term[ds.item_seen] < 0).any()

    def half(cs, *_):
        keep = cs.user % 2 == 0
        return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                     cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip

    monkeypatch.setattr(runs, "development_tenth", half)
    if tenth:
        cfg = {**cfg, "eval": {**ev, "select_on_tenth": True}}
    selected_on = half(valid) if tenth else valid
    ck = tmp_path / "ck"

    def trained(seed):
        out = train_genret_valid(cfg, "genret_reference", seed, "cpu", ck)
        write_sasrec_valid(cfg, "genret_reference", seed, out)
        model, codes = genret_train.load_best(ck / out["checkpoint"], "cpu")
        trie = Trie.build(codes, np.flatnonzero(catalogue(ds, "valid")), model.s.sizes)
        return out, (model, codes, trie)

    def ranks_by_hand(kept, beta, cs):
        """Each case's beam with beta times the term on its listed items, ranked here."""
        model, codes, trie = kept
        h = genret_train.history_codes(torch.from_numpy(codes), cs.history)
        n = torch.from_numpy(cs.hist_len.astype(np.int64))
        items, scores = (x.numpy() for x in beam_search(model, h, n, trie, beams))
        assert ((items >= 0).sum(1) > max(ks)).any()  # lists longer than the largest K
        ranks = np.empty(len(cs), dtype=np.int64)
        for i, target in enumerate(cs.target):
            listed = items[i] >= 0
            shifted = scores[i] + np.float32(beta) * term[np.where(listed, items[i], 0)]
            at = np.flatnonzero(listed & (items[i] == target))
            if len(at) == 0:
                ranks[i] = MISS
                continue
            mine = shifted[at[0]]
            higher = listed & (shifted > mine)
            tied_before = listed & (shifted == mine) & (items[i] < target)
            ranks[i] = 1 + higher.sum() + tied_before.sum()
        return ranks

    def by_hand(kept, beta, cs):
        ranks = ranks_by_hand(kept, beta, cs)
        rows = error_slices(ranks, ds, cs, ks)["target_training_rows"]
        return metrics(ranks, ds.item_seen[cs.target], ks), rows

    def parts(m):
        return {k: m[k] for k in ("all", "seen", "unseen")}

    out, kept = trained(0)
    loads, load = [], runs.load_dataset
    monkeypatch.setattr(runs, "load_dataset", lambda *a, **k: loads.append((a[1:], k)) or load(*a))
    rec = runs.window_scores(cfg, "genret_reference", 0, ck, "cpu", betas=betas)
    assert loads == [((), {})]  # the Dataset without the test period (8.3-i)
    json.dumps(rec)  # the record is plain JSON as it is
    tried = [by_hand(kept, b, selected_on)[0] for b in betas]
    values = [m["all"]["ndcg@3"] for m in tried]
    assert len(set(values)) > 1
    beta = betas[values.index(max(values))]  # the first of the best
    assert values.count(max(values)) > 1 or beta > 0  # a tie goes to the smaller beta
    sel = rec["selection"]
    assert sel["on"] == ("tenth" if tenth else "all") and sel["cases"] == len(selected_on)
    assert {k: parts(m) for k, m in sel["by_beta"].items()} == {
        f"{float(b):g}": parts(m) for b, m in zip(betas, tried, strict=True)
    }
    assert rec["window"] == {"days": days, "beta": beta, "chosen": True, "beams": beams}
    tuned, own = by_hand(kept, beta, valid), by_hand(kept, 0.0, valid)
    assert (parts(rec["metrics"]), rec["target_training_rows"]) == (parts(tuned[0]), tuned[1])
    assert parts(rec["own"]["metrics"]) == parts(own[0]) == parts(out["metrics"])
    assert rec["own"]["target_training_rows"] == own[1]
    # The term moves ranks, and it changes which items the first K are, not only their order.
    plain = ranks_by_hand(kept, 0.0, valid)
    moved = [b for b in betas if not np.array_equal(ranks_by_hand(kept, b, valid), plain)]
    assert len(moved) >= 3
    assert any((ranks_by_hand(kept, b, valid) <= 3).sum() != (plain <= 3).sum() for b in betas)
    assert rec["rung"] == "genret" and rec["section"] == "genret_reference" and rec["seed"] == 0
    assert rec["checkpoint"] == out["checkpoint"]
    assert rec["checkpoint_sha256_16"] == file_digest(ck / out["checkpoint"])
    path = runs.write_window_scores(cfg, rec)
    assert path.name == f"genret-{rec['config_hash']}-seed0-days{days}.json"
    assert json.loads(path.read_text())["own_against_run"] == 0.0

    # Seed 1 is scored at the beta seed 0 chose, whatever would suit it; here a beta that moves
    # its list is put in seed 0's place to see it used.
    with pytest.raises(ValueError, match="pass beta"):
        runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", betas=betas)
    out1, kept1 = trained(1)
    given = 1.5
    assert not np.array_equal(ranks_by_hand(kept1, given, valid), ranks_by_hand(kept1, 0.0, valid))
    path.write_text(json.dumps({**rec, "window": {**rec["window"], "beta": given}}))
    assert runs.seed0_beta(cfg, "genret_reference") == given
    with pytest.raises(ValueError, match="pass beams"):  # and the width seed 0 decoded with
        runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=given)
    assert runs.seed0_beams(cfg, "genret_reference") == beams
    rec1 = runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=given, beams=beams)
    assert "selection" not in rec1 and rec1["seed"] == 1
    assert rec1["window"] == {"days": days, "beta": given, "chosen": False, "beams": beams}
    tuned1 = by_hand(kept1, given, valid)
    assert (parts(rec1["metrics"]), rec1["target_training_rows"]) == (parts(tuned1[0]), tuned1[1])
    assert parts(rec1["own"]["metrics"]) == parts(out1["metrics"])
    assert rec1["checkpoint"] == out1["checkpoint"] != out["checkpoint"]
    assert runs.write_window_scores(cfg, rec1).name.endswith(f"-seed1-days{days}.json")

    # A run that has not finished is not scored.
    longer = {**cfg, "genret_reference": {**section, "max_steps": 16}}
    shutil.copy(ck / out["checkpoint"], ck / checkpoint_name(longer, "genret_reference", 0))
    with pytest.raises(RuntimeError, match="did not finish"):
        runs.window_scores(longer, "genret_reference", 0, ck, "cpu", betas=betas)


def test_the_weight_is_chosen_over_all_cases_and_is_the_smaller_on_a_tie():
    from gvcr.m2.runs import best_beta

    def tried(all_value, seen_value, other):
        return {"all": {"ndcg@3": all_value, "recall@5": other}, "seen": {"ndcg@3": seen_value},
                "unseen": {"ndcg@3": 0.0}}  # fmt: skip

    rows = [tried(0.2, 0.9, 0.9), tried(0.5, 0.1, 0.1), tried(0.5, 0.8, 0.2), tried(0.4, 0.3, 0.3)]
    assert best_beta([0.0, 0.5, 1.0, 2.0], rows, "ndcg@3") == 0.5
    assert best_beta([0.0, 0.5, 1.0, 2.0], rows, "recall@5") == 0.0
    assert best_beta([0.0, 0.5], [tried(0.3, 0.0, 0.0), tried(0.3, 0.9, 0.9)], "ndcg@3") == 0.0


def test_level_beam_widths_are_told_apart_by_the_recall_of_a_list_then_by_the_narrower():
    from gvcr.m2.runs import NOT_APART, best_width

    def tried(ndcg, recall):
        return {"all": {"ndcg@3": ndcg, "recall@5": recall}, "seen": {"ndcg@3": 9.0}}

    widths = [5, 10, 20]

    def chosen(*rows, **kwargs):
        return best_width(widths, [tried(*r) for r in rows], "ndcg@3", "recall@5", **kwargs)

    assert NOT_APART == 0.0003  # 8.11-a
    # Ahead by more than the threshold: kept, whatever the others recall.
    assert chosen((0.1, 0.9), (0.1, 0.8), (0.1006, 0.1)) == 20
    # Level on the metric: the recall of a whole list decides.
    assert chosen((0.1, 0.20), (0.10005, 0.30), (0.1001, 0.25)) == 10
    # A width that is behind by more than the threshold is out, however much it recalls.
    assert chosen((0.1, 0.99), (0.1006, 0.30), (0.1007, 0.20)) == 10
    # Level on both: the narrower beam.
    assert chosen((0.1001, 0.30), (0.1, 0.30), (0.10005, 0.30)) == 5
    assert chosen((0.1, 0.30), (0.1006, 0.40), (0.1006, 0.40)) == 10
    # The threshold is the caller's: what is apart under one is level under another.
    assert chosen((0.1, 0.9), (0.1, 0.8), (0.1006, 0.1), not_apart=0.001) == 5
    assert chosen((0.1, 0.20), (0.10005, 0.30), (0.1001, 0.25), not_apart=0.00002) == 20
    # A difference of exactly the threshold counts as one (binary fractions, so exact).
    assert chosen((0.5, 0.9), (0.75, 0.1), (0.25, 0.9), not_apart=0.25) == 10
    assert chosen((0.5, 0.9), (0.75, 0.1), (0.25, 0.9), not_apart=0.375) == 5


@pytest.mark.parametrize("tenth", [False, True])
def test_a_decoder_chooses_its_beam_width_with_its_weight_and_its_seeds_follow(
    cfg, tmp_path, monkeypatch, tenth
):
    """8.11-d with 8.11-j. Seed 0 decodes the cases it selected on with each width; every width
    takes the weight that suits it; `best_width` keeps one. All validation cases are then
    decoded with that width, and so is seed 1. A list longer than the largest K is read by its
    first K items after the term. Every number is set against a scoring written here."""
    from test_m2_rungs import _FakeWindowModal

    from gvcr.m2 import baselines, genret_train, launch, runs
    from gvcr.m2.beam import Trie, beam_search
    from gvcr.m2.harness import MISS, Cases, cases, metrics

    monkeypatch.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    days, betas, ks, own, widths = 300, [0, 0.5, 1, 2], [1, 3], 3, [3, 5, 9]
    section = dict(GENRET, beams=own, seeds=[0, 1])
    ev = {**cfg["eval"], "ks": ks, "select": "ndcg@3"}
    cfg = {**cfg, "eval": ev, "popularity": {"days": days}, "genret_reference": section}
    ds = load_dataset(cfg)
    valid = cases(ds, "valid", 3)
    in_training = ds.period == 0
    in_window = in_training & (ds.ts >= cfg["split"]["valid_start_ms"] - days)
    c_all = np.bincount(ds.item[in_training], minlength=ds.n_items)
    c_window = np.bincount(ds.item[in_window], minlength=ds.n_items)
    term = np.log((c_window + 1) / (c_all + 1)).astype(np.float32)

    def half(cs, *_):
        keep = cs.user % 2 == 0
        return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                     cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip

    monkeypatch.setattr(runs, "development_tenth", half)
    if tenth:
        cfg = {**cfg, "eval": {**ev, "select_on_tenth": True}}
    selected_on = half(valid) if tenth else valid
    ck = tmp_path / "data" / "checkpoints"  # where a smoke run keeps them

    def trained(seed):
        out = train_genret_valid(cfg, "genret_reference", seed, "cpu", ck)
        write_sasrec_valid(cfg, "genret_reference", seed, out)
        model, codes = genret_train.load_best(ck / out["checkpoint"], "cpu")
        trie = Trie.build(codes, np.flatnonzero(catalogue(ds, "valid")), model.s.sizes)
        return out, (model, codes, trie)

    def by_hand(kept, width, beta, cs=valid):
        """The cases' metrics: a beam of `width`, the term on its items, ranked here."""
        model, codes, trie = kept
        h = genret_train.history_codes(torch.from_numpy(codes), cs.history)
        n = torch.from_numpy(cs.hist_len.astype(np.int64))
        items, scores = (x.numpy() for x in beam_search(model, h, n, trie, width))
        ranks = np.full(len(cs), MISS, dtype=np.int64)
        for i, target in enumerate(cs.target):
            listed = items[i] >= 0
            shifted = scores[i] + np.float32(beta) * term[np.where(listed, items[i], 0)]
            at = np.flatnonzero(listed & (items[i] == target))
            if len(at):
                mine = shifted[at[0]]
                tied_before = listed & (shifted == mine) & (items[i] < target)
                ranks[i] = 1 + (listed & (shifted > mine)).sum() + tied_before.sum()
        m = metrics(ranks, ds.item_seen[cs.target], ks)
        return {k: m[k] for k in ("all", "seen", "unseen")}

    def parts(m):
        return {k: m[k] for k in ("all", "seen", "unseen")}

    def choose(**kwargs):
        return runs.window_scores(
            cfg, "genret_reference", 0, ck, "cpu", betas=betas, beam_widths=widths, **kwargs
        )

    # The choice, on the cases the run selected on, against the rule written out here.
    out, kept = trained(0)
    rec = choose()
    json.dumps(rec)  # the record is plain JSON as it is
    sel, suited = rec["selection"], []
    assert sel["on"] == ("tenth" if tenth else "all") and sel["cases"] == len(selected_on)
    assert list(sel["beam_widths"]) == [str(w) for w in widths]
    for w in widths:
        tried = [by_hand(kept, w, b, selected_on) for b in betas]
        values = [m["all"]["ndcg@3"] for m in tried]
        first_best = values.index(max(values))  # a tie goes to the smaller beta
        mine = sel["beam_widths"][str(w)]
        assert mine["beta"] == betas[first_best]
        assert 0 < mine["decoding_seconds"] <= mine["seconds"]
        assert {k: parts(m) for k, m in mine["by_beta"].items()} == {
            f"{float(b):g}": m for b, m in zip(betas, tried, strict=True)
        }
        suited.append((max(values), tried[first_best]["all"]["recall@3"], betas[first_best]))

    def kept_by_rule(not_apart):
        best = max(v for v, _, _ in suited)
        level = [i for i, (v, _, _) in enumerate(suited) if best - v < not_apart]
        return max(level, key=lambda i: (suited[i][1], -i))

    pick = kept_by_rule(runs.NOT_APART)
    width, beta = widths[pick], suited[pick][2]
    assert rec["window"] == {"days": days, "beta": beta, "chosen": True, "beams": width}
    assert sel["by_beta"] == sel["beam_widths"][str(width)]["by_beta"]
    assert (sel["not_apart"], sel["then_by"]) == (runs.NOT_APART, "recall@3")
    assert parts(rec["metrics"]) == by_hand(kept, width, beta)  # on every validation case
    assert parts(rec["own"]["metrics"]) == by_hand(kept, own, 0.0) == parts(out["metrics"])
    assert ("without_term" in rec) == (width != own)
    # With every width counted as level, the recall of a list decides alone.
    loose = choose(not_apart=10.0)
    assert loose["window"]["beams"] == widths[kept_by_rule(10.0)]
    assert loose["selection"]["not_apart"] == 10.0

    # A width that is not the run's is recorded with three lists: the wider one with the term,
    # the same without it, and the run's own. A width and a weight at which the wider list is
    # another list are put in the rule's place, so that each is told from the others.
    apart = [(w, b) for w in widths[1:] for b in betas
             if by_hand(kept, w, b) != by_hand(kept, own, b)]  # fmt: skip
    assert apart  # the fixture tells widths apart somewhere, or the rest would say little
    width, beta = apart[-1]
    told = []  # what the rule is asked with

    def put_width(widths, tried, metric, then_by, not_apart):
        told.append((metric, then_by, not_apart))
        return width

    with monkeypatch.context() as put:
        put.setattr(runs, "best_width", put_width)
        put.setattr(runs, "best_beta", lambda *_: beta)
        wide = choose()
        choose(not_apart=10.0)
        assert told == [("ndcg@3", "recall@3", runs.NOT_APART), ("ndcg@3", "recall@3", 10.0)]
        # Which decoding feeds which list: at β = 0 the fixture's widths list the same first
        # items, so each scoring is marked with the width it decoded with.
        build, score = runs._genret_valid_scorer, runs.evaluate_offsets

        def marked_scorer(model, codes, ds, beams, device):
            fn = build(model, codes, ds, beams, device)
            fn.width = beams
            return fn

        def marked_scores(fn, *args, **kwargs):
            return [{**m, "decoded_with": fn.width} for m in score(fn, *args, **kwargs)]

        put.setattr(runs, "_genret_valid_scorer", marked_scorer)
        put.setattr(runs, "evaluate_offsets", marked_scores)
        marked = choose()
    assert wide["window"] == {"days": days, "beta": beta, "chosen": True, "beams": width}
    assert parts(wide["metrics"]) == by_hand(kept, width, beta) != by_hand(kept, own, beta)
    assert parts(wide["without_term"]["metrics"]) == by_hand(kept, width, 0.0)
    assert parts(wide["own"]["metrics"]) == parts(out["metrics"])
    assert set(wide["without_term"]) == set(wide["own"]) == {"metrics", "target_training_rows"}
    assert marked["metrics"]["decoded_with"] == width
    assert marked["without_term"]["metrics"]["decoded_with"] == width
    assert marked["own"]["metrics"]["decoded_with"] == own
    path = runs.write_window_scores(cfg, wide)
    assert json.loads(path.read_text())["own_against_run"] == 0.0
    assert runs.seed0_beams(cfg, "genret_reference") == width
    # A seed 0 that keeps the run's own width records no third list.
    narrow = runs.window_scores(
        cfg, "genret_reference", 0, ck, "cpu", betas=betas, beam_widths=[own]
    )
    assert narrow["window"]["beams"] == own and "without_term" not in narrow
    assert parts(narrow["own"]["metrics"]) == parts(out["metrics"])

    # Seed 1 is decoded with the width seed 0 chose and scored at its weight; a pair at which
    # seed 1's wider list is another list is put in seed 0's record to see both used.
    out1, kept1 = trained(1)
    apart = [(w, b) for w in widths[1:] for b in betas
             if by_hand(kept1, w, b) != by_hand(kept1, own, b)]  # fmt: skip
    assert apart
    width, beta = apart[-1]
    path.write_text(
        json.dumps({**wide, "window": {**wide["window"], "beta": beta, "beams": width}})
    )
    assert runs.seed0_beams(cfg, "genret_reference") == width
    with pytest.raises(ValueError, match="pass beams"):
        runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=beta, beam_widths=widths)
    with pytest.raises(ValueError, match="pass beams"):
        runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=beta)
    rec1 = runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=beta, beams=width)
    assert "selection" not in rec1
    assert rec1["window"] == {"days": days, "beta": beta, "chosen": False, "beams": width}
    assert parts(rec1["metrics"]) == by_hand(kept1, width, beta)
    assert parts(rec1["without_term"]["metrics"]) == by_hand(kept1, width, 0.0)
    assert parts(rec1["own"]["metrics"]) == parts(out1["metrics"])
    # With another width than seed 0's, the run's own here, it is not recorded.
    other = runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=beta, beams=own)
    assert other["window"]["beams"] == own
    with pytest.raises(ValueError, match="another beam width"):
        runs.write_window_scores(cfg, other)
    follower = runs.write_window_scores(cfg, rec1)
    assert follower.name.endswith(f"-seed1-days{days}.json")
    assert runs.follower_records(cfg, "genret_reference") == [follower]
    # And seed 0's record is not replaced by another choice while seed 1's follows this one.
    before = path.read_text()
    with pytest.raises(ValueError, match="follows another beta or beam width"):
        runs.write_window_scores(cfg, narrow)
    assert path.read_text() == before

    # The launch sends seed 0 the widths and the threshold, and another seed the width that
    # seed 0's record names.
    fake = _FakeWindowModal(cfg, ck, monkeypatch)
    for kept_record in (path, follower):
        kept_record.unlink()
    first = launch.window_remote("x", "genret_reference", [{}], beam_widths=widths)
    assert fake.spawned[-1][3:] == (0, None, widths, None, runs.NOT_APART)
    sent = json.loads(first[0].read_text())  # chosen over the launch's own grid of weights
    assert list(sent["selection"]["beam_widths"]) == [str(w) for w in widths]
    later = launch.window_remote("x", "genret_reference", [{}], seed=1)
    chosen = (sent["window"]["beta"], sent["window"]["beams"])
    assert fake.spawned[-1][3:] == (1, chosen[0], None, chosen[1], runs.NOT_APART)
    followed = json.loads(later[0].read_text())
    assert followed["window"]["beams"] == chosen[1]
    assert parts(followed["metrics"]) == by_hand(kept1, chosen[1], chosen[0])
    later[0].unlink()
    again = launch.window_remote("x", "genret_reference", [{}], beam_widths=widths, not_apart=10.0)
    assert fake.spawned[-1][3:] == (0, None, widths, None, 10.0)
    assert json.loads(again[0].read_text())["selection"]["not_apart"] == 10.0
    # On the stand-in the same choice is made here, and nothing is sent.
    again[0].unlink()
    here = launch.window_remote("x", "genret_reference", [{}], smoke=True, beam_widths=widths)
    assert json.loads(here[0].read_text())["window"] == sent["window"]
    # What is asked about the beam is refused before anything is sent.
    spawned = len(fake.spawned)
    with pytest.raises(ValueError, match="its seed 0 chose"):
        launch.window_remote("x", "genret_reference", [{}], seed=1, beam_widths=widths)
    with pytest.raises(ValueError, match="rise"):
        launch.window_remote("x", "genret_reference", [{}], beam_widths=[9, 5])
    assert len(fake.spawned) == spawned

    # And by the scoring itself, before anything is read.
    with pytest.raises(ValueError, match="none is given"):
        runs.window_scores(cfg, "genret_reference", 0, ck, "cpu", betas=betas, beams=width)
    with pytest.raises(ValueError, match="rise"):
        runs.window_scores(cfg, "genret_reference", 0, ck, "cpu", betas=betas, beam_widths=[9, 5])
    with pytest.raises(ValueError, match="whole list of 3"):
        runs.window_scores(cfg, "genret_reference", 0, ck, "cpu", betas=betas, beam_widths=[2, 5])
    with pytest.raises(ValueError, match="SASRec has none"):
        runs.window_scores({**cfg, "sasrec": {}}, "sasrec", 0, ck, "cpu", beam_widths=[5])


def test_distinct_first_codes_counts_them_as_a_set_does():
    from gvcr.m2.runs import distinct_first_codes

    rng = np.random.default_rng(3)
    codes = rng.integers(0, 4, size=(30, 3))
    listed = rng.integers(-1, 30, size=(200, 7))
    listed[:3] = -1  # beams that hold nothing
    listed[3] = 5  # one that holds an item seven times
    listed[4] = [-1, 5, -1, 5, -1, -1, 5]  # and one with empty beams among one item's
    expected = [len({int(codes[j, 0]) for j in row if j >= 0}) for row in listed]
    assert distinct_first_codes(listed, codes).tolist() == expected
    assert expected[:5] == [0, 0, 0, 1, 1] and max(expected) == 4
    assert (listed[5:] == -1).any(1).sum() > 20  # many rows mix empty beams with items


def test_a_decoder_is_analysed_at_the_beam_and_the_weight_it_reports(cfg, tmp_path, monkeypatch):
    """8.3-e for the decoder's reported list (8.11-d, 8.11-j): decoded with the width seed 0
    chose, the term on its listed items, read by its first items. The beam is longer than the
    list, so a missed case can hold its target in the beam. Every share is set against a beam
    decoded and ranked here, and the analysis is written only when it repeats the seed's own
    record of that list."""
    from test_m2_rungs import _FakeSlicesModal

    from gvcr.m2 import baselines, genret_train, launch, runs
    from gvcr.m2.beam import Trie, beam_search
    from gvcr.m2.harness import MISS, cases, error_slices, metrics

    monkeypatch.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    days, betas, ks, own, widths = 300, [0, 0.5, 1, 2], [1, 3], 3, [3, 5, 9]
    section = dict(GENRET, beams=own, seeds=[0, 1])
    ev = {**cfg["eval"], "ks": ks, "select": "ndcg@3"}
    cfg = {**cfg, "eval": ev, "popularity": {"days": days}, "genret_reference": section}
    ds = load_dataset(cfg)
    valid = cases(ds, "valid", 3)
    seen = ds.item_seen[valid.target]
    in_training = ds.period == 0
    in_window = in_training & (ds.ts >= cfg["split"]["valid_start_ms"] - days)
    c_all = np.bincount(ds.item[in_training], minlength=ds.n_items)
    c_window = np.bincount(ds.item[in_window], minlength=ds.n_items)
    term = np.log((c_window + 1) / (c_all + 1)).astype(np.float32)
    ck = tmp_path / "data" / "checkpoints"  # where a smoke run keeps them

    def trained(seed):
        out = train_genret_valid(cfg, "genret_reference", seed, "cpu", ck)
        write_sasrec_valid(cfg, "genret_reference", seed, out)
        model, codes = genret_train.load_best(ck / out["checkpoint"], "cpu")
        trie = Trie.build(codes, np.flatnonzero(catalogue(ds, "valid")), model.s.sizes)
        return out, (model, codes, trie)

    def by_hand(kept, width, beta):
        """Each case's rank in its beam of `width` after the term, how many of the target's
        leading codes the beam reaches, and how many first codes it holds."""
        model, codes, trie = kept
        h = genret_train.history_codes(torch.from_numpy(codes), valid.history)
        n = torch.from_numpy(valid.hist_len.astype(np.int64))
        items, scores = (x.numpy() for x in beam_search(model, h, n, trie, width))
        ranks = np.full(len(valid), MISS, dtype=np.int64)
        depth, first = np.zeros(len(valid), dtype=np.int64), np.zeros(len(valid), dtype=np.int64)
        for i, target in enumerate(valid.target):
            listed = items[i] >= 0
            shifted = scores[i] + np.float32(beta) * term[np.where(listed, items[i], 0)]
            at = np.flatnonzero(listed & (items[i] == target))
            if len(at):
                mine = shifted[at[0]]
                tied_before = listed & (shifted == mine) & (items[i] < target)
                ranks[i] = 1 + (listed & (shifted > mine)).sum() + tied_before.sum()
            held = items[i][listed]
            first[i] = len({int(codes[j, 0]) for j in held})
            for j in held:
                same = 0
                while same < codes.shape[1] and codes[j, same] == codes[target, same]:
                    same += 1
                depth[i] = max(depth[i], same)
        return ranks, depth, first, codes.shape[1]

    def parts(m):
        return {k: m[k] for k in ("all", "seen", "unseen")}

    def shares(depth, chosen, positions):
        part = np.bincount(depth[chosen], minlength=positions + 1) / max(1, chosen.sum())
        return {"cases": int(chosen.sum()), **{str(d): float(v) for d, v in enumerate(part)}}

    out, kept = trained(0)
    key = runs.rung_config(cfg, "genret_reference")[0]
    folder = tmp_path / "results" / "slices"
    # The run's own list, as before: its beam is its list, so no missed case holds its target.
    plain = runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu")
    ranks, depth, first, positions = by_hand(kept, own, 0.0)
    assert "window" not in plain and parts(plain["metrics"]) == parts(out["metrics"])
    assert plain["slices"] == error_slices(ranks, ds, valid, ks)
    assert plain["code_depth"]["seen_missed"][str(positions)] == 0.0
    assert [p.name for p in folder.iterdir()] == [f"genret-{key}-seed0.json"]

    # A width and a weight at which the list is another than the run's own, and at which the
    # search finds targets that the cut then leaves out, are put in the rule's place, so that
    # the wider beam is told from the list and the list from the run's.
    def tells(width, beta):
        ranks, depth, _, positions = by_hand(kept, width, beta)
        cut = (seen & (ranks > max(ks)) & (depth == positions)).any()
        return cut and parts(metrics(ranks, seen, ks)) != parts(plain["metrics"])

    found = [(w, b) for w in widths[1:] for b in betas if tells(w, b)]
    assert found  # the fixture has such a pair, or the rest would say little
    width, beta = found[-1]
    with monkeypatch.context() as put:
        put.setattr(runs, "best_width", lambda *_: width)
        put.setattr(runs, "best_beta", lambda *_: beta)
        scored = runs.window_scores(
            cfg, "genret_reference", 0, ck, "cpu", betas=betas, beam_widths=widths
        )
    assert scored["window"] == {"days": days, "beta": beta, "chosen": True, "beams": width}
    rec = runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu", beta=beta, beams=width)
    ranks, depth, first, positions = by_hand(kept, width, beta)
    missed = ranks > max(ks)
    assert rec["window"] == {"days": days, "beta": beta, "beams": width}
    assert parts(rec["metrics"]) == parts(metrics(ranks, seen, ks)) == parts(scored["metrics"])
    assert parts(rec["metrics"]) != parts(plain["metrics"])
    assert rec["slices"] == error_slices(ranks, ds, valid, ks)
    assert rec["slices"]["target_training_rows"] == scored["target_training_rows"]
    assert rec["code_depth"] == {
        "positions": positions,
        "all": shares(depth, np.ones(len(valid), dtype=bool), positions),
        "seen": shares(depth, seen, positions),
        "seen_missed": shares(depth, seen & missed, positions),
        "unseen": shares(depth, ~seen, positions),
    }
    assert rec["code_depth"]["seen_missed"][str(positions)] > 0  # found by the search, then cut
    assert rec["listed_distinct_first_codes"] == {
        q: float(np.percentile(first, p)) for q, p in (("q25", 25), ("median", 50), ("q75", 75))
    }
    groups = rec["first_code_rank"]
    assert groups["seen_first_code_listed"]["cases"] == int((seen & (depth >= 1)).sum())
    assert groups["seen_first_code_not_listed"]["cases"] == int((seen & (depth == 0)).sum())
    assert len(list(folder.iterdir())) == 1  # returned, not written
    with pytest.raises(FileNotFoundError, match="no record of its list with the term"):
        runs.write_window_slices(cfg, rec)
    runs.write_window_scores(cfg, scored)
    path = runs.write_window_slices(cfg, rec)
    assert path == folder / f"genret-{key}-seed0-days{days}.json"
    assert json.loads(path.read_text())["against_window_record"] == 0.0
    # At the run's own width the same weight gives another list, which nobody reported.
    narrow = runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu", beta=beta, beams=own)
    assert parts(narrow["metrics"]) != parts(rec["metrics"])
    with pytest.raises(ValueError, match="analysed at beams"):
        runs.write_window_slices(cfg, narrow)
    # The weight and the width are one choice of seed 0: neither is given alone.
    for alone in ({"beta": beta}, {"beams": width}):
        with pytest.raises(ValueError, match="come together"):
            runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu", **alone)

    # A wider beam is decoded fewer cases at once: no more beams in memory than the run's.
    sizes, search = [], runs.beam_search

    def counted(model, history, *args):
        sizes.append((len(history), args[-1]))
        return search(model, history, *args)

    with monkeypatch.context() as put:
        put.setattr(runs, "beam_search", counted)
        runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu", beta=beta, beams=width)
        at_once = section["eval_chunk"] * own // width
        assert at_once < section["eval_chunk"]
        assert {n for n, _ in sizes[:-1]} == {at_once} and {w for _, w in sizes} == {width}
        sizes.clear()
        runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu")
        assert {n for n, _ in sizes[:-1]} == {section["eval_chunk"]}

    # The launch reads both from seed 0's record and sends them, for every seed.
    fake = _FakeSlicesModal(cfg, ck, monkeypatch)
    path.unlink()
    assert launch.slices_remote("x", "genret_reference", 0, window=True) == path
    assert fake.sent[-1][2:] == ("genret_reference", 0, beta, width)
    # What comes back is written only if it repeats the seed's record of that list.
    path.unlink()
    with monkeypatch.context() as put:
        put.setattr(runs, "seed0_beams", lambda *_: own)  # the launch asks for another width
        with pytest.raises(ValueError, match="analysed at beams"):
            launch.slices_remote("x", "genret_reference", 0, window=True)
    assert not path.exists() and fake.sent.pop()[2:] == ("genret_reference", 0, beta, own)
    assert launch.slices_remote("x", "genret_reference", 0, window=True) == path
    fake.sent.pop()
    kept1 = trained(1)[1]
    with pytest.raises(FileNotFoundError, match="no record of seed 1's list with the term"):
        launch.slices_remote("x", "genret_reference", 1, window=True)
    scored1 = runs.window_scores(cfg, "genret_reference", 1, ck, "cpu", beta=beta, beams=width)
    runs.write_window_scores(cfg, scored1)
    later = launch.slices_remote("x", "genret_reference", 1, window=True)
    assert later.name == f"genret-{key}-seed1-days{days}.json"
    assert fake.sent[-1][2:] == ("genret_reference", 1, beta, width) and len(fake.sent) == 2
    ranks1 = by_hand(kept1, width, beta)[0]
    assert parts(json.loads(later.read_text())["metrics"]) == parts(metrics(ranks1, seen, ks))

    # The beams are read part by part, in the order of the cases, and every case once.
    def backwards(fn, ds, cs, *_, **__):
        fn(cs.history[::-1].copy(), cs.hist_len[::-1].copy())

    def partly(fn, ds, cs, *_, **__):
        fn(cs.history[:2], cs.hist_len[:2])
        return {"ranks": np.ones(len(cs), dtype=np.int64)}

    assert not np.array_equal(valid.history, valid.history[::-1])
    for stand_in, why in ((backwards, "not scored in their order"), (partly, "decoded once")):
        with monkeypatch.context() as put:
            put.setattr(runs, "evaluate", stand_in)
            with pytest.raises(RuntimeError, match=why):
                runs.genret_slices(cfg, "genret_reference", 0, ck, "cpu")


def test_the_window_term_is_not_for_the_content_tower(cfg, tmp_path):
    from gvcr.m2 import runs

    with pytest.raises(ValueError, match="SASRec and the decoder"):
        runs.window_scores({**cfg, "popularity": {"days": 0}}, "content", 0, tmp_path, "cpu")


def test_a_content_towers_later_seed_is_sent_the_beta_its_seed_0_kept(cfg, tmp_path, monkeypatch):
    """8.11-e: one configuration's seeds share the β its seed 0 kept. It is read from seed 0's
    validation record where the runs are launched, and never typed."""
    from gvcr.config import _merge
    from gvcr.m2 import launch, runs

    section = dict(CONTENT, n_uniform=0, logq="none", prior_betas=[0, 0.5, 1], seeds=[0, 1])
    base = {**cfg, "popularity": {"days": 0}, "content": section}

    def load(config, smoke=False, overrides=None):
        return _merge(base, overrides or {})

    monkeypatch.setattr(launch, "load_config", load)
    ck = tmp_path / "data" / "checkpoints"  # where a smoke run keeps them
    # Before seed 0 has a record no other seed can be sent a beta: nothing is trained.
    with pytest.raises(FileNotFoundError, match="its run comes first"):
        launch.run_valid("x", "content", [{}], seeds=[0, 1], smoke=True)
    assert not ck.exists()
    (first,) = launch.run_valid("x", "content", [{}], seeds=[0], smoke=True)
    record = json.loads(first.read_text())
    kept = record["prior"]["best_beta"]
    assert record["prior"]["beta"] == kept == runs.seed0_prior_beta(base, "content")
    # Another beta is put in seed 0's record, to see that one sent and not seed 1's own best.
    other = next(b for b in (1.0, 0.5) if b != kept)
    record["prior"] |= {"best_beta": other, "beta": other}
    first.write_text(json.dumps(record))
    assert launch._with_seed0_prior(base, "content", 1, {"lr": 0.1}) == {
        "lr": 0.1, "prior_beta": other,
    }  # fmt: skip
    (second,) = launch.run_valid("x", "content", [{}], seeds=[1], smoke=True)
    follower = json.loads(second.read_text())
    assert follower["seed"] == 1 and follower["prior"]["beta"] == other
    assert follower["config_hash"] == record["config_hash"]  # no part of the model's name
    assert runs.reported_scoring(base, "content") == {"prior": {"days": 0, "beta": other}}
    analysed = json.loads(launch.slices_remote("x", "content", 1, smoke=True).read_text())
    assert analysed["prior"]["beta"] == other and analysed["metrics"] == follower["metrics"]
    # Seed 0 chooses for itself; a section that fixes its beta is run as it says; other rungs
    # and a tower without a prior are sent nothing.
    assert launch._with_seed0_prior(base, "content", 0, {}) == {}
    fixed = {**base, "content": {**section, "prior_beta": 0.5}}
    assert launch._with_seed0_prior(fixed, "content", 1, {}) == {}
    plain = {**base, "content": {k: v for k, v in section.items() if k != "prior_betas"}}
    assert launch._with_seed0_prior(plain, "content", 1, {}) == {}
    assert launch._with_seed0_prior({**base, "genret": GENRET}, "genret", 1, {}) == {}
    # A seed 0 that was reported at a beta it did not keep chose nothing to follow.
    record["prior"]["beta"] = kept
    first.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="another beta than the one it kept"):
        launch.run_valid("x", "content", [{}], seeds=[1], smoke=True)


def test_a_tower_trained_with_a_prior_is_not_tested_without_a_beta_its_seed_0_kept(
    cfg, tmp_path, monkeypatch
):
    from gvcr.m2 import runs
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    with_prior = {**every, "content": dict(every["content"], prior_betas=[0, 1])}
    with pytest.raises(ValueError, match="name the beta it is scored at"):  # the scoring itself
        runs.score_final_tests(with_prior, ["content"], {}, ck, "cpu", True)
    fake = _FakeModal(with_prior, ck, monkeypatch)
    launch = _home_launch(monkeypatch, with_prior)
    plan = runs.final_test_plan(with_prior)
    with pytest.raises(FileNotFoundError, match="its run comes first"):  # the launch, before a log
        launch.test_remote("x", plan, allow_heldout=True)
    assert read_log(with_prior) == [] and fake.spawned == []


def test_a_launched_run_records_the_code_digest_it_was_launched_with(cfg, tmp_path):
    out = train_content_valid(cfg, "content", 0, "cpu", tmp_path / "ck")
    launched = write_sasrec_valid({**cfg, "_code_digest": "launched"}, "content", 0, out)
    assert json.loads(launched.read_text())["code_digest"] == "launched"
    local = write_sasrec_valid(cfg, "content", 0, out)
    assert json.loads(local.read_text())["code_digest"] not in ("launched", None)


def test_the_decoder_test_step_needs_finished_runs_and_logs_both_roles(cfg, tmp_path):
    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import read_log
    from gvcr.m2.runs import run_genret_test

    cfg = {**cfg, "genret": {**GENRET, "weight_decay": 0.01}}  # the final is not the reference
    ck = tmp_path / "ck"
    keys = {"reference": checkpoint_name(cfg, "genret_reference", 0).split("-")[1],
            "final": checkpoint_name(cfg, "genret", 0).split("-")[1]}  # fmt: skip
    write_sasrec_valid(
        cfg, "genret_reference", 0, train_genret_valid(cfg, "genret_reference", 0, "cpu", ck)
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        run_genret_test(cfg, ck, allow_heldout=True, expect=keys)
    short = {**cfg, "genret": {**cfg["genret"], "max_steps": 4}}
    train_genret_valid(short, "genret", 0, "cpu", ck)
    final = ck / checkpoint_name(cfg, "genret", 0)
    (ck / checkpoint_name(short, "genret", 0)).rename(final)
    with pytest.raises(RuntimeError, match="did not finish"):
        run_genret_test(cfg, ck, allow_heldout=True, expect=keys)
    final.unlink()
    out = train_genret_valid(cfg, "genret", 0, "cpu", ck)
    with pytest.raises(FileNotFoundError, match="no validation record"):
        run_genret_test(cfg, ck, allow_heldout=True, expect=keys)
    record = write_sasrec_valid(cfg, "genret", 0, out)
    saved = record.read_text()
    record.write_text(saved.replace(out["checkpoint_sha256_16"], "0" * 16))
    with pytest.raises(RuntimeError, match="validation record describes"):
        run_genret_test(cfg, ck, allow_heldout=True, expect=keys)
    record.write_text(saved)
    # Every seed with a validation record is evaluated, or none (8.3-i).
    other_seed = record.with_name(record.name.replace("seed0", "seed1"))
    other_seed.write_text(saved)
    with pytest.raises(RuntimeError, match="validated but are not listed"):
        run_genret_test(cfg, ck, allow_heldout=True, expect=keys)
    other_seed.unlink()
    with pytest.raises(HeldoutAccessError):
        run_genret_test(cfg, ck, expect=keys)
    # The configurations to be evaluated must be named. Before the final configuration is
    # frozen, [genret] still holds the reference size: the expectation refuses it, as it
    # refuses a missing role.
    with pytest.raises(ValueError, match="name the configurations"):
        run_genret_test(cfg, ck, allow_heldout=True)
    unfrozen = {**cfg, "genret": cfg["genret_reference"]}
    with pytest.raises(ValueError, match="expected"):
        run_genret_test(unfrozen, ck, allow_heldout=True, expect=keys)
    with pytest.raises(ValueError, match="expected"):
        run_genret_test(cfg, ck, allow_heldout=True, expect={"final": keys["final"]})
    assert read_log(cfg) == []  # refused before any evaluation
    results = run_genret_test(cfg, ck, allow_heldout=True, expect=keys)
    assert [r["role"] for r in results] == ["reference", "final"]
    entries = read_log(cfg)
    assert [e["rung"] for e in entries] == ["generative", "generative"]
    assert entries[1]["valid_config_hash"] == checkpoint_name(cfg, "genret", 0).split("-")[1]
    assert all(e["checkpoints"]["0"]["sha256_16"] for e in entries)
    from gvcr.m2.genret_train import load_best, readable_codes

    model, codes = load_best(final, "cpu")
    beyond = readable_codes(codes, model.s.sizes)[1]
    assert entries[1]["checkpoints"]["0"]["items_beyond_the_model"] == int(beyond.sum())
    # Each configuration is evaluated once: a second run at the same commit skips both and logs
    # nothing; at another commit it is refused.
    assert run_genret_test(cfg, ck, allow_heldout=True, expect=keys) == []
    assert len(read_log(cfg)) == 2
    later = {**cfg, "_git": {"commit": "fed4321", "dirty": False}}
    with pytest.raises(HeldoutAccessError, match="was evaluated"):
        run_genret_test(later, ck, allow_heldout=True, expect=keys)


def test_the_content_test_step_logs_the_two_tower_rung(cfg, tmp_path):
    from gvcr.m2.heldout import read_log
    from gvcr.m2.runs import run_content_test

    ck = tmp_path / "ck"
    key = checkpoint_name(cfg, "content", 0).split("-")[1]
    with pytest.raises(FileNotFoundError, match="missing"):
        run_content_test(cfg, ck, allow_heldout=True, expect={"final": key})
    out = train_content_valid(cfg, "content", 0, "cpu", ck)
    with pytest.raises(FileNotFoundError, match="no validation record"):
        run_content_test(cfg, ck, allow_heldout=True, expect={"final": key})
    write_sasrec_valid(cfg, "content", 0, out)
    with pytest.raises(ValueError, match="name the configurations"):
        run_content_test(cfg, ck, allow_heldout=True)
    with pytest.raises(ValueError, match="expected"):
        run_content_test(cfg, ck, allow_heldout=True, expect={"final": "0" * len(key)})
    assert read_log(cfg) == []
    result = run_content_test(cfg, ck, allow_heldout=True, expect={"final": key})
    assert (result["rung"], result["role"]) == ("two_tower", "final")
    entry = read_log(cfg)[-1]
    assert entry["valid_config_hash"] == checkpoint_name(cfg, "content", 0).split("-")[1]


def test_an_item_beyond_the_decoder_is_read_as_reserved_and_never_listed(cfg, tmp_path):
    import torch

    from gvcr.m2.harness import catalogue
    from gvcr.m2.runs import genret_test_scorer

    ck = tmp_path / "ck"
    train_genret_valid(cfg, "genret_reference", 0, "cpu", ck)
    path = ck / checkpoint_name(cfg, "genret_reference", 0)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    ds = load_dataset(cfg)
    later = int(np.flatnonzero(~catalogue(ds, "valid"))[0])  # first seen in the test period
    saved["codes"][later, -1] = GENRET["collision_codes"] + 3  # numbered beyond the model
    torch.save(saved, path)
    score, beyond = genret_test_scorer(path, beams=ds.n_items, device="cpu")
    assert beyond == 1
    other = int(np.flatnonzero(catalogue(ds, "valid"))[0])
    history = np.array([[other, later, -1], [later, -1, -1]])  # it may appear in a history
    scores = score(history, np.array([2, 1]))  # runs: the history reads it as reserved
    assert torch.isinf(scores[:, later]).all()  # every path is listed, but never this item
    assert torch.isfinite(scores).sum(dim=1).min() > 0


def test_the_decoder_test_step_decodes_eval_chunk_cases_at_a_time(cfg, tmp_path, monkeypatch):
    from gvcr.m2 import runs

    small = {**GENRET, "eval_chunk": 2}  # fewer than [eval] case_chunk
    cfg = {**cfg, "genret_reference": small, "genret": {**small, "weight_decay": 0.01}}
    ck = tmp_path / "ck"
    for section in ("genret_reference", "genret"):
        write_sasrec_valid(cfg, section, 0, train_genret_valid(cfg, section, 0, "cpu", ck))
    sizes, make = [], runs.genret_test_scorer

    def spy(path, beams, device):
        score, beyond = make(path, beams, device)

        def counted(history, hist_len):
            sizes.append(len(history))
            return score(history, hist_len)

        return counted, beyond

    monkeypatch.setattr(runs, "genret_test_scorer", spy)
    runs.run_genret_test(cfg, ck, allow_heldout=True, expect=runs.genret_test_plan(cfg))
    assert max(sizes) == 2 < cfg["eval"]["case_chunk"]


def test_the_decoder_test_step_builds_every_model_and_reads_git_once_first(
    cfg, tmp_path, monkeypatch
):
    """A failure while building the final configuration's models leaves nothing logged, and
    both roles log the commit the step started at, so the two are never split (8.3-i)."""
    from gvcr import provenance
    from gvcr.m2 import runs
    from gvcr.m2.heldout import read_log

    cfg = {**cfg, "genret": {**GENRET, "weight_decay": 0.01}}
    ck = tmp_path / "ck"
    for section in ("genret_reference", "genret"):
        write_sasrec_valid(cfg, section, 0, train_genret_valid(cfg, section, 0, "cpu", ck))
    plan, make = runs.genret_test_plan(cfg), runs.genret_test_scorer
    final = checkpoint_name(cfg, "genret", 0)

    def failing(path, beams, device):
        if path.name == final:
            raise MemoryError("the final configuration's model does not fit")
        return make(path, beams, device)

    monkeypatch.setattr(runs, "genret_test_scorer", failing)
    with pytest.raises(MemoryError):
        runs.run_genret_test(cfg, ck, allow_heldout=True, expect=plan)
    assert read_log(cfg) == []
    monkeypatch.setattr(runs, "genret_test_scorer", make)
    commits = iter(["1111111", "2222222", "3333333", "4444444", "5555555", "6666666"])
    monkeypatch.setattr(provenance, "git_state", lambda: {"commit": next(commits), "dirty": False})
    unpinned = {k: v for k, v in cfg.items() if k != "_git"}
    runs.run_genret_test(unpinned, ck, allow_heldout=True, expect=plan)
    assert [e["commit"] for e in read_log(cfg)] == ["1111111", "1111111"]


def _text_vector(asin: str) -> np.ndarray:
    seed = int(hashlib.sha256(asin.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).standard_normal(6)


def _trained_world(root, later: str) -> dict:
    """Both rungs trained on the synthetic split, with the item first seen in the test period
    (N_TEST) as given: "present", "absent", or "changed" (it takes a training item's text, so
    that it shares that item's prefix)."""
    sequences = synthetic_sequences()
    if later == "absent":
        sequences = {u: [r for r in rows if r[0] != "N_TEST"] for u, rows in sequences.items()}
    write_split_files(root / "data", official_lines(sequences))
    cfg = m2_config(root / "data", root / "results", cap=3)
    convert(cfg)
    paths = M2Paths.from_config(cfg)
    asins = pl.read_parquet(paths.items).sort("item")["parent_asin"].to_list()
    vectors = np.stack([_text_vector(a) for a in asins])
    if later == "changed":
        vectors[asins.index("N_TEST")] = _text_vector("I000")
    np.save(embeddings_path(paths), vectors.astype(np.float32))
    cfg = {**cfg, "genret_reference": {**GENRET, "weight_decay": 0.01, "max_steps": 16},
           "content": {**CONTENT, "max_epochs": 3}}  # fmt: skip
    g = train_genret_valid(cfg, "genret_reference", 0, "cpu", root / "ck")
    c = train_content_valid(cfg, "content", 0, "cpu", root / "ck")
    gs = torch.load(root / "ck" / g["checkpoint"], weights_only=False)
    cs = torch.load(root / "ck" / c["checkpoint"], weights_only=False)
    valid = np.flatnonzero(catalogue(load_dataset(cfg), "valid"))
    return {"g": g, "c": c, "gs": gs, "cs": cs,
            "codes": {asins[i]: tuple(gs["codes"][i]) for i in valid}}  # fmt: skip


def test_neither_model_depends_on_an_item_first_seen_in_the_test_period(tmp_path):
    """8.3-d end to end: the decoder's shape, its weights, its validation catalogue's codes, and
    both rungs' weights, curves and validation metrics are the same whether the later item is
    there, is not, or has another text."""
    base = _trained_world(tmp_path / "present", "present")
    for later in ("absent", "changed"):
        w = _trained_world(tmp_path / later, later)
        assert w["gs"]["shape"] == base["gs"]["shape"] and w["codes"] == base["codes"]
        for rung in ("gs", "cs"):
            for name, tensor in base[rung]["state"]["best_state"].items():
                assert torch.equal(tensor, w[rung]["state"]["best_state"][name]), (later, name)
        for rung in ("g", "c"):
            assert w[rung]["metrics"] == base[rung]["metrics"], (later, rung)
            assert w[rung]["curve"] == base[rung]["curve"], (later, rung)


@pytest.mark.parametrize("family", ["genret", "content"])
def test_a_run_selecting_on_the_tenth_reports_all_validation_cases(
    cfg, tmp_path, monkeypatch, family
):
    from gvcr.m2 import runs
    from gvcr.m2.harness import Cases, cases

    def half(cs, *_):  # the fixture has too few users for a tenth: every other user
        keep = cs.user % 2 == 0
        return Cases(cs.period, cs.row[keep], cs.user[keep], cs.ts[keep], cs.target[keep],
                     cs.history[keep], cs.hist_len[keep], cs.full_len[keep])  # fmt: skip

    monkeypatch.setattr(runs, "development_tenth", half)
    on_tenth = {**cfg, "eval": {**cfg["eval"], "select_on_tenth": True}}
    train = {"genret": train_genret_valid, "content": train_content_valid}[family]
    section = {"genret": "genret_reference", "content": "content"}[family]
    out = train(on_tenth, section, 0, "cpu", tmp_path / "ck")
    valid = cases(load_dataset(cfg), "valid", 3)
    assert out["metrics"]["all"]["cases"] == len(valid)
    assert out["selection"]["cases"] == len(half(valid)) < len(valid)
    assert out["selection"]["metrics"]["all"]["cases"] == len(half(valid))
    # without the setting, a run selects and reports on all cases, as before
    plain = train(cfg, section, 0, "cpu", tmp_path / "plain")
    assert "selection" not in plain and plain["metrics"]["all"]["cases"] == len(valid)
    if family == "content":  # with a prior, both of its lists are scored on all cases too
        section = dict(CONTENT, n_uniform=0, logq="none", prior_betas=[0, 1])
        both = {**on_tenth, "popularity": {"days": 0}, "content": section}
        out = train_content_valid(both, "content", 0, "cpu", tmp_path / "prior")
        alone = out["content_alone"]
        assert out["metrics"]["all"]["cases"] == alone["metrics"]["all"]["cases"] == len(valid)
        for part in (out, alone):
            assert part["selection"]["metrics"]["all"]["cases"] == len(half(valid))
        kept = out["prior"]["by_beta"]  # what the run selected on stays next to it
        assert out["selection"]["metrics"] == kept[f"{out['prior']['beta']:g}"]["metrics"]
        assert alone["selection"]["metrics"] == kept["0"]["metrics"]


SASREC = {"hidden": 8, "inner": 16, "layers": 2, "heads": 2, "dropout_hidden": 0.3, "dropout_attn": 0.3,
          "layer_norm_eps": 1e-12, "init_std": 0.02, "lr": 0.01, "weight_decay": 0.0,
          "batch_size": 8, "max_epochs": 2, "patience": 5, "seeds": [0]}  # fmt: skip


def _every_rung(cfg, ck):
    """The fixture's configuration with all five rungs, the three trained ones trained and their
    validation records written."""
    from gvcr.m2.runs import train_sasrec_valid

    covisit = {"window": 2, "distance_decay": 1.0, "recency_decay": 0.5, "top_k": 5}
    cfg = {**cfg, "popularity": {"days": 0}, "covisit": covisit, "sasrec": SASREC,
           "genret": GENRET}  # fmt: skip
    for section, train in (("sasrec", train_sasrec_valid), ("content", train_content_valid),
                           ("genret", train_genret_valid)):  # fmt: skip
        write_sasrec_valid(cfg, section, 0, train(cfg, section, 0, "cpu", ck))
    return cfg


class _FakeModal:
    """The Modal side of the final test step, run here on the CPU. `test_scores.spawn` starts a
    call that scores and keeps its scores for `kept_scores`, unless `fail` (an exception of the
    scoring); `client_error`, if set, is what the caller's wait raises although the call went on;
    `running`: the call has not ended; the error a poll of it is answered with."""

    def __init__(self, every, ck, monkeypatch, fail=None, client_error=None, running=None):
        import contextlib

        import modal

        from gvcr.m2 import modal_app, runs

        self.spawned, self.kept, self.calls = [], {}, {}
        fake = self

        class Call:
            def __init__(self, args):
                self.args, self.object_id = args, f"fc-{len(fake.spawned)}"
                self.waited = False

            def _run(self):
                if fail is not None:
                    raise fail
                _, overrides, plan, digests, launch_id, scoring = self.args
                if launch_id not in fake.kept:
                    out = runs.score_launched_tests(every, plan, digests, scoring, ck, "cpu")
                    fake.kept[launch_id] = {"launch_id": launch_id, "plan": plan,
                                            "scoring": scoring or {},
                                            "git": overrides["_git"], **out}  # fmt: skip
                return fake.kept[launch_id]

            def get(self, timeout=None):
                if running:
                    # A wait without a bound never ends by itself: its caller is stopped. A poll
                    # without a wait is answered with `running`, the error for "no output yet".
                    raise KeyboardInterrupt if timeout is None else running()
                if client_error is not None and not self.waited:
                    self.waited = True
                    self._run()  # the call goes on and keeps its scores
                    raise client_error
                return self._run()

        class Scores:
            def spawn(self, *args):
                fake.spawned.append(args)
                call = Call(args)
                fake.calls[call.object_id] = call
                return call

        class Kept:
            def remote(self, launch_id):
                return fake.kept.get(launch_id)

        class App:
            def run(self, **_):
                return contextlib.nullcontext()

        monkeypatch.setattr(modal_app, "test_scores", Scores())
        monkeypatch.setattr(modal_app, "kept_scores", Kept())
        monkeypatch.setattr(modal_app, "app", App())
        monkeypatch.setattr(modal.FunctionCall, "from_id", lambda call_id: fake.calls[call_id])


def _home_launch(monkeypatch, every):
    from gvcr.m2 import launch

    monkeypatch.setattr(launch, "load_config", lambda config, **_: every)
    monkeypatch.setattr(launch, "clean_state", lambda: {"commit": "abc1234", "dirty": False})
    return launch


def _results(cfg):
    from pathlib import Path

    return Path(cfg["paths"]["results_dir"])


def _with_terms(cfg, ck, monkeypatch, smoke=False):
    """The fixture's five rungs as Home_and_Kitchen's final step meets them (8.3-i, 8.11-e,
    8.11-j, 8.11-d), two seeds of each trained rung: a content tower trained with a prior, a
    SASRec and a decoder whose seed 0 chose a weight of the window's term, the decoder also a
    wider beam; and a category whose final step makes the extra reads (with `smoke`: a smoke
    run, which makes them anywhere). What seed 0 chose is put in its records: a SASRec weight
    of 0.25; a decoder of 9 beams at a weight of 2; a content β of 2, whose kept pass is
    neither the pass kept on content alone nor that of the β each run would have kept by
    itself. Each trained rung also trains with a matrix-product precision of its own. Nothing
    of it is typed into the configuration, which is returned."""
    from gvcr.m2 import baselines, heldout, runs

    monkeypatch.setattr(baselines, "MS_PER_DAY", 1)  # the fixture's times are small integers
    if not smoke:
        monkeypatch.setattr(heldout, "EXTRA_READS", {cfg["data"]["category"]})
    covisit = {"window": 2, "distance_decay": 1.0, "recency_decay": 0.5, "top_k": 5}
    content_section = dict(CONTENT, n_uniform=0, logq="none", max_epochs=10, patience=19,
                           prior_betas=[0, 0.5, 2, 8], seeds=[0, 1])  # fmt: skip
    cfg = {
        **cfg,
        "smoke": smoke,
        "eval": {**cfg["eval"], "ks": [1, 3], "select": "ndcg@3"},
        "popularity": {"days": 300},
        "covisit": covisit,
        "sasrec": {**SASREC, "max_epochs": 6, "patience": 9, "seeds": [0, 1],
                   "matmul_precision": "high"},
        "content": content_section,
        "genret": dict(GENRET, beams=3, seeds=[0, 1], matmul_precision="medium"),
    }  # fmt: skip
    for section, train in (("sasrec", runs.train_sasrec_valid), ("genret", train_genret_valid)):
        for seed in (0, 1):
            write_sasrec_valid(cfg, section, seed, train(cfg, section, seed, "cpu", ck))
    # The content tower: seed 0's record says it kept a beta of 2, and seed 1 reports at it.
    first = write_sasrec_valid(cfg, "content", 0, train_content_valid(cfg, "content", 0, "cpu", ck))
    kept = json.loads(first.read_text())
    kept["prior"] |= {"best_beta": 2.0, "beta": 2.0}
    first.write_text(json.dumps(kept))
    assert runs.seed0_prior_beta(cfg, "content") == 2.0
    follower = {**cfg, "content": {**content_section, "prior_beta": 2.0}}
    write_sasrec_valid(
        follower, "content", 1, train_content_valid(follower, "content", 1, "cpu", ck)
    )
    for seed in (0, 1):  # the pass at 2 is no other pass that a wrong reading could take
        path = ck / checkpoint_name(cfg, "content", seed)
        state = torch.load(path, weights_only=False)["state"]
        passes = {k: e["best_epoch"] for k, e in state["by_beta"].items()}
        own = passes[f"{float(state['best_beta']):g}"]
        assert passes["2"] != passes["0"] and passes["2"] != own, passes
    # SASRec: seed 0's record says it chose a weight of 0.25; seed 1 is scored at it.
    first = runs.write_window_scores(cfg, runs.window_scores(cfg, "sasrec", 0, ck, "cpu"))
    chose = json.loads(first.read_text())
    first.write_text(json.dumps({**chose, "window": {**chose["window"], "beta": 0.25}}))
    runs.write_window_scores(cfg, runs.window_scores(cfg, "sasrec", 1, ck, "cpu", beta=0.25))
    # The decoder: 9 beams and a weight of 2, and seed 1 follows.
    with monkeypatch.context() as put:
        put.setattr(runs, "best_width", lambda *_: 9)
        put.setattr(runs, "best_beta", lambda *_: 2.0)
        runs.write_window_scores(
            cfg, runs.window_scores(cfg, "genret", 0, ck, "cpu", beam_widths=[3, 5, 9])
        )
    runs.write_window_scores(
        cfg, runs.window_scores(cfg, "genret", 1, ck, "cpu", beta=2.0, beams=9)
    )
    return cfg


SCORING = {
    "sasrec": {"window": {"days": 300, "beta": 0.25}},
    "content": {"prior": {"days": 300, "beta": 2.0}},
    "genret": {"window": {"days": 300, "beta": 2.0, "beams": 9}},
}
NINE = [
    ("popularity", "final"), ("covisit", "final"),
    ("sasrec", "final"), ("sasrec", "without_term"),
    ("two_tower", "final"), ("two_tower", "without_term"),
    ("generative", "final"), ("generative", "without_term"),
    ("text_neighbours", "reference_line"),
]  # fmt: skip


def test_the_final_step_scores_each_reported_list_and_the_same_models_without_its_term(
    cfg, tmp_path, monkeypatch
):
    """8.3-i with 8.11-e, 8.11-j and 8.11-d. Each trained rung is evaluated as the list it
    reports, whose logged configuration names what the list adds, and again without it; the
    untrained list is read as a reference line. What a list adds is read from seed 0's
    validation records. Every list is set against a scoring of the test cases written here,
    from training rows alone."""
    from gvcr.m2 import content, genret_train, runs, sasrec
    from gvcr.m2.baselines import text_neighbours_scorer
    from gvcr.m2.beam import Trie, beam_search
    from gvcr.m2.harness import MISS, HeldoutAccessError, cases, evaluate, metrics, training
    from gvcr.m2.heldout import read_log
    from gvcr.m2.report import test_ladder

    ck = tmp_path / "ck"
    every = _with_terms(cfg, ck, monkeypatch)
    days, ks = 300, [1, 3]
    plan = runs.final_test_plan(every)
    assert list(plan) == ["popularity", "covisit", "sasrec", "content", "genret", "text_neighbours"]
    assert runs.planned_scoring(every, plan) == SCORING
    assert runs.reported_scoring(every, "covisit") == {}

    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)
    with pytest.raises(ValueError, match="name what each list adds"):  # named by the caller
        launch.test_remote("x", plan, allow_heldout=True)
    other = {**SCORING, "sasrec": {"window": {"days": days, "beta": 0.5}}}
    with pytest.raises(ValueError, match="name what each list adds"):
        launch.test_remote("x", plan, allow_heldout=True, expect_scoring=other)
    assert read_log(every) == [] and fake.spawned == []

    events, precisions = [], []
    load, build, both, one = (runs.load_dataset, runs.genret_test_scorer, runs.evaluate_offsets,
                              runs.evaluate)  # fmt: skip
    widths, chunks = [], []

    def loading(*a, **k):
        events.append("test period" if k.get("allow_heldout") else "training period")
        return load(*a, **k)

    def building(what, real):
        def built(*a, **k):
            events.append(what)
            return real(*a, **k)

        return built

    def decoder(path, width, device):
        events.append("decoder")
        widths.append(width)
        return build(path, width, device)

    def scoring_twice(*a, **k):
        precisions.append(torch.get_float32_matmul_precision())
        chunks.append(a[4])
        return both(*a, **k)

    def scoring_once(*a, **k):
        precisions.append(torch.get_float32_matmul_precision())
        return one(*a, **k)

    before = torch.get_float32_matmul_precision()
    with monkeypatch.context() as watch:
        watch.setattr(runs, "load_dataset", loading)
        watch.setattr(runs, "genret_test_scorer", decoder)
        watch.setattr(runs, "_sasrec_term_scorer", building("sasrec", runs._sasrec_term_scorer))
        watch.setattr(runs, "_content_prior_scorer", building("tower", runs._content_prior_scorer))
        watch.setattr(runs, "_scorer", building("untrained", runs._scorer))
        watch.setattr(runs, "evaluate_offsets", scoring_twice)
        watch.setattr(runs, "evaluate", scoring_once)
        try:
            results = launch.test_remote("x", plan, allow_heldout=True, expect_scoring=SCORING)
        finally:
            torch.set_float32_matmul_precision(before)
    # The test period is read once, after everything that is fitted or counted was built.
    assert events.count("test period") == 1 and events[-1] == "test period"
    assert events[0] == "training period" and events.count("training period") == 1
    assert sorted(set(events[1:-1])) == ["decoder", "sasrec", "tower", "untrained"]
    assert (events.count("sasrec"), events.count("tower"), events.count("decoder")) == (2, 4, 2)
    # The decoder is decoded once a seed, with seed 0's width, fewer cases at once than with
    # its own; and each section is scored with the matrix-product precision it trained with.
    own = every["genret"]["beams"]
    assert widths == [9, 9] and chunks == [every["genret"]["eval_chunk"] * own // 9] * 2 == [1, 1]
    assert precisions == (
        ["highest"] * 2 + ["high"] * 4 + ["highest"] * 4 + ["medium"] * 2 + ["highest"]
    )
    got = {(r["rung"], r["role"]): r for r in results}
    assert list(got) == NINE

    # Every list again, from the rows of the training period.
    ds = load(every, allow_heldout=True)
    test, tr = cases(ds, "test", 3), training(load(every), 3)
    in_training = ds.period == 0
    in_window = in_training & (ds.ts >= every["split"]["valid_start_ms"] - days)
    c_all = np.bincount(ds.item[in_training], minlength=ds.n_items)
    c_window = np.bincount(ds.item[in_window], minlength=ds.n_items)
    assert 0 < in_window.sum() < in_training.sum()
    term = np.log((c_window + 1) / (c_all + 1))
    prior = np.log((c_window + 1) / (c_window[c_window > 0] + 1).sum())
    pop, vocab = runs._popularity(every, tr), sasrec.Vocab.from_training(tr)
    vectors = np.load(embeddings_path(M2Paths.from_config(every)))
    seen = ds.item_seen[test.target]

    def sasrec_by_hand(seed, beta):
        section = every["sasrec"]
        path = ck / checkpoint_name(every, "sasrec", seed)
        model = sasrec.SASRec(len(vocab), 3, section)
        model.load_state_dict(sasrec.load_checkpoint(path)["state"]["best_state"])
        model.eval()

        def fn(history, hist_len):
            seq, lengths = sasrec.encode(history, hist_len, vocab)
            with torch.no_grad():
                h = model(torch.from_numpy(seq), torch.from_numpy(lengths))
                logits = h @ model.item.weight[1:].T
            scores = torch.full((len(seq), ds.n_items), -np.inf)
            shift = torch.from_numpy((beta * term[vocab.item_of]).astype(np.float32))
            scores[:, vocab.item_of] = logits + shift
            for i in np.flatnonzero((seq == 0).all(1)):  # nothing to read: the popularity list
                scores[i] = torch.from_numpy(pop.astype(np.float32))
            return scores

        return evaluate(fn, ds, test, ks, 4)

    def content_by_hand(seed, beta):
        section = every["content"]
        path = ck / checkpoint_name(every, "content", seed)
        kept = torch.load(path, weights_only=False)["state"]["by_beta"]
        model = content.ContentTwoTower(6, section)
        model.load_state_dict(kept[content.beta_key(beta)]["best_state"])  # the pass kept at β
        model.eval()

        def fn(history, hist_len):
            with torch.no_grad():
                items = model.item_vectors(torch.from_numpy(vectors))
                h = torch.from_numpy(np.where(history >= 0, history, 0))
                q = model.queries(items[h], torch.from_numpy(hist_len.astype(np.int64)))
                return q @ items.T + np.float32(beta * 0.05) * torch.from_numpy(prior).float()

        return evaluate(fn, ds, test, ks, 4)

    def decoder_by_hand(seed, width, beta):
        model, codes = genret_train.load_best(ck / checkpoint_name(every, "genret", seed), "cpu")
        readable, beyond = genret_train.readable_codes(codes, model.s.sizes)
        trie = Trie.build(readable, np.flatnonzero(~beyond), model.s.sizes)
        h = genret_train.history_codes(torch.from_numpy(readable), test.history)
        n = torch.from_numpy(test.hist_len.astype(np.int64))
        items, scores = (x.numpy() for x in beam_search(model, h, n, trie, width))
        ranks = np.full(len(test), MISS, dtype=np.int64)
        for i, target in enumerate(test.target):
            listed = items[i] >= 0
            shifted = (
                scores[i]
                + np.float32(beta) * term.astype(np.float32)[np.where(listed, items[i], 0)]
            )
            at = np.flatnonzero(listed & (items[i] == target))
            if len(at):
                mine = shifted[at[0]]
                tied_before = listed & (shifted == mine) & (items[i] < target)
                ranks[i] = 1 + (listed & (shifted > mine)).sum() + tied_before.sum()
        m = metrics(ranks, seen, ks)
        return {k: m[k] for k in ("all", "seen", "unseen")}

    def parts(per_seed):
        return {s: {k: m[k] for k in ("all", "seen", "unseen")} for s, m in per_seed.items()}

    def per_seed(rung, role):
        return got[(rung, role)]["metrics_per_seed"]

    both_seeds = ("0", "1")
    assert per_seed("sasrec", "final") == {s: sasrec_by_hand(int(s), 0.25) for s in both_seeds}
    assert per_seed("sasrec", "without_term") == {
        s: sasrec_by_hand(int(s), 0.0) for s in both_seeds
    }
    assert per_seed("two_tower", "final") == {s: content_by_hand(int(s), 2.0) for s in both_seeds}
    assert per_seed("two_tower", "without_term") == {
        s: content_by_hand(int(s), 0.0) for s in both_seeds
    }
    assert parts(per_seed("generative", "final")) == {
        s: decoder_by_hand(int(s), 9, 2.0) for s in both_seeds
    }
    assert parts(per_seed("generative", "without_term")) == {
        s: decoder_by_hand(int(s), 9, 0.0) for s in both_seeds
    }
    for rung in ("sasrec", "two_tower", "generative"):  # the term does give another list
        assert per_seed(rung, "final") != per_seed(rung, "without_term")
    # A weight the list does not have, and for the tower a pass it did not keep at its β, would
    # be another list: the fixture tells them apart.
    assert sasrec_by_hand(0, 1.0) != sasrec_by_hand(0, 0.25)
    reference = evaluate(text_neighbours_scorer(vectors), ds, test, ks, 4)
    assert per_seed("text_neighbours", "reference_line") == {"-": reference}
    for rung in ("popularity", "covisit"):
        by_hand = evaluate(runs._scorer(every, rung, tr), ds, test, ks, 4)
        assert per_seed(rung, "final") == {"-": by_hand}

    # What the log holds: the launch with what each list adds, then one entry a list, each with
    # the configuration that names it.
    entries = read_log(every)
    assert [e["kind"] for e in entries] == (
        ["test_launch", "test_call"] + ["test_evaluation"] * 9 + ["test_outcome"]
    )
    assert entries[0]["plan"] == plan and entries[0]["scoring"] == SCORING
    assert fake.spawned[0][5] == SCORING
    by_section = {"sasrec": "sasrec", "content": "two_tower", "genret": "generative"}
    for section, rung in by_section.items():
        final, plain = got[(rung, "final")], got[(rung, "without_term")]
        valid_config = runs.rung_config(every, section)[1]
        ((kind, added),) = SCORING[section].items()
        assert final["config"] == {**valid_config, "scoring": SCORING[section]}
        assert plain["config"] == {**valid_config, "scoring": {kind: {**added, "beta": 0.0}}}
        assert final["config_hash"] != plain["config_hash"]
        assert final["valid_config_hash"] == plain["valid_config_hash"] == plan[section]
        assert final["checkpoints"] == plain["checkpoints"] and final["seeds"] == plain["seeds"]
    assert got[("popularity", "final")]["config"] == runs.rung_config(every, "popularity")[1]
    line = got[("text_neighbours", "reference_line")]
    assert line["config"] == runs.rung_config(every, "text_neighbours")[1]
    assert line["valid_config_hash"] == plan["text_neighbours"] and line["seeds"] == ["-"]
    # Each list once: a second launch is refused before anything is logged or sent.
    with pytest.raises(HeldoutAccessError, match="was evaluated on the test period"):
        launch.test_remote("x", plan, allow_heldout=True, expect_scoring=SCORING)
    assert len(read_log(every)) == 12 and len(fake.spawned) == 1
    # The table: a rung's list as reported, then the same without its term; the line last.
    table = test_ladder(every)
    assert list(zip(table["rung"], table["configuration"], strict=True)) == [
        ("popularity", "final"), ("covisit", "final"),
        ("sasrec", "final"), ("sasrec", "final, without its term"),
        ("two_tower", "final"), ("two_tower", "final, without its term"),
        ("generative", "final"), ("generative", "final, without its term"),
        ("text_neighbours", "reference line"),
        ("random unseen items", "expected value"),
    ]  # fmt: skip
    assert table["seeds"].to_list() == [1, 1, 2, 2, 2, 2, 2, 2, 1, 0]
    assert table["config"].to_list()[:9] == [plan[s] for s in (
        "popularity", "covisit", "sasrec", "sasrec", "content", "content", "genret", "genret",
        "text_neighbours",
    )]  # fmt: skip


def test_the_validation_table_shows_each_reported_list_and_the_same_without_its_term(
    cfg, tmp_path, monkeypatch
):
    """The validation table's rows are those of the test table: a trained rung's list as it is
    reported, from what its seed 0 chose, and the same models without what is added; then the
    untrained list as a reference line. Each row is set against the records it is read from."""
    from gvcr.m2 import runs
    from gvcr.m2.report import _fmt, valid_ladder

    ck = tmp_path / "ck"
    every = _with_terms(cfg, ck, monkeypatch)
    # The reference sizes are other configurations, with no run here: they get no row.
    every = {**every, "sasrec_reference": {**every["sasrec"], "hidden": 16},
             "genret_reference": {**every["genret"], "width": 8}}  # fmt: skip
    for rung in ("popularity", "covisit", "text_neighbours"):
        runs.run_baseline_valid(every, rung)
    results = _results(every)
    # On the fixture's validation cases some of a record's lists score alike: each block of a
    # record with the term is marked, so that the table shows which one it read.
    for path in (results / "window").glob("*-days300.json"):
        record = json.loads(path.read_text())
        for mark, block in enumerate((record, record["own"], record.get("without_term")), 1):
            if block is not None:
                block["metrics"]["all"]["ndcg@3"] += mark / 1000
        path.write_text(json.dumps(record))

    def records(folder, section, suffix=""):
        key, name = runs.rung_config(every, section)[0], runs.family(section)
        return [json.loads((results / folder / f"{name}-{key}-seed{s}{suffix}.json").read_text())
                for s in (0, 1)]  # fmt: skip

    table = valid_ladder(every)
    rows = list(zip(table["rung"], table["configuration"], strict=True))
    assert rows == [
        ("popularity", "frozen"), ("covisit", "frozen"),
        ("sasrec", "tuned"), ("sasrec", "tuned, without its term"),
        ("two_tower", "tuned"), ("two_tower", "tuned, without its term"),
        ("generative", "tuned"), ("generative", "tuned, without its term"),
        ("text_neighbours", "reference line"),
        ("random unseen items", "expected value"),
    ]  # fmt: skip
    assert table["seeds"].to_list() == [1, 1, 2, 2, 2, 2, 2, 2, 1, 0]
    shown = dict(zip(rows, table["ndcg@3"].to_list(), strict=True))

    def over_seeds(blocks):
        return _fmt([m["all"]["ndcg@3"] for m in blocks])

    sasrec_w, genret_w = (
        records("window", "sasrec", "-days300"),
        records("window", "genret", "-days300"),
    )
    towers = records("valid", "content")
    assert shown[("sasrec", "tuned")] == over_seeds([w["metrics"] for w in sasrec_w])
    assert shown[("sasrec", "tuned, without its term")] == over_seeds(
        [w["own"]["metrics"] for w in sasrec_w]  # the run's own list, as its record with the
    )  # term holds it
    assert shown[("generative", "tuned")] == over_seeds([w["metrics"] for w in genret_w])
    assert all(w["window"]["beams"] == 9 and "without_term" in w for w in genret_w)
    assert shown[("generative", "tuned, without its term")] == over_seeds(
        [w["without_term"]["metrics"] for w in genret_w]  # the chosen width, not the run's own
    )
    assert shown[("two_tower", "tuned")] == over_seeds([r["metrics"] for r in towers])
    assert shown[("two_tower", "tuned, without its term")] == over_seeds(
        [r["content_alone"]["metrics"] for r in towers]
    )
    # The lists do differ in the fixture, or the rows could be taken for one another.
    whole = {(r["rung"], r["configuration"]): r for r in table.to_dicts()}
    for rung in ("sasrec", "two_tower", "generative"):
        final, plain = whole[(rung, "tuned")], whole[(rung, "tuned, without its term")]
        differ = [k for k in final if k != "configuration" and final[k] != plain[k]]
        assert differ, rung
    assert valid_ladder(every, digits=6)["ndcg@3"][0].split(".")[1].__len__() == 6

    # A rung whose seeds were not all validated with what seed 0 chose gets no row, and a table
    # that must be whole says why.
    key = runs.rung_config(every, "genret")[0]
    follower = results / "window" / f"genret-{key}-seed1-days300.json"
    saved = follower.read_text()
    record = json.loads(saved)
    follower.write_text(json.dumps({**record, "window": {**record["window"], "beams": 5}}))
    fewer = valid_ladder(every)
    assert "generative" not in fewer["rung"].to_list() and len(fewer) == len(table) - 2
    with pytest.raises(ValueError, match="scored at another window, weight or beam width"):
        valid_ladder(every, strict=True)
    follower.write_text(saved)
    assert valid_ladder(every, strict=True).equals(table)
    # At a weight of 0 the reported list is the list without a term: one row.
    for path in (results / "window").glob("sasrec-*-days300.json"):
        record = json.loads(path.read_text())
        path.write_text(json.dumps({**record, "window": {**record["window"], "beta": 0.0}}))
    one = valid_ladder(every)
    assert [c for r, c in zip(one["rung"], one["configuration"], strict=True) if r == "sasrec"] == [
        "tuned"
    ]


def test_what_a_list_adds_is_what_seed_0_chose_and_every_seed_was_validated_with(
    cfg, tmp_path, monkeypatch
):
    """What a reported list adds is read from seed 0's validation records and never typed.
    Every listed seed must have a record validated with it, and the caller must name it, before
    the launch is logged or a container starts."""
    from gvcr.m2 import heldout, runs
    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "ck"
    every = _with_terms(cfg, ck, monkeypatch)
    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)
    plan = runs.final_test_plan(every)
    results = _results(every)

    def refused(error, why, scoring=SCORING):
        with pytest.raises(error, match=why):
            launch.test_remote("x", plan, allow_heldout=True, expect_scoring=scoring)
        assert read_log(every) == [] and fake.spawned == []

    def with_record(path, change, error, why):
        saved = path.read_text()
        if change is None:
            path.unlink()
        else:
            record = json.loads(saved)
            change(record)
            path.write_text(json.dumps(record))
        refused(error, why)
        path.write_text(saved)

    def window(section, seed):
        key = runs.rung_config(every, section)[0]
        return results / "window" / f"{runs.family(section)}-{key}-seed{seed}-days300.json"

    def valid(section, seed):
        key = runs.rung_config(every, section)[0]
        return results / "valid" / f"{runs.family(section)}-{key}-seed{seed}.json"

    # Seed 0's choice is the source: without its record there is nothing to follow.
    for section in ("sasrec", "genret"):
        with_record(window(section, 0), None, FileNotFoundError, "score seed 0 with the term first")
    with_record(valid("content", 0), None, FileNotFoundError, "no validation record")
    with_record(valid("content", 0), lambda r: r.pop("prior"), ValueError, "holds no prior")
    with_record(valid("content", 0), lambda r: r["prior"].update(beta=0.5), ValueError,
                "another beta than the one it kept")  # fmt: skip
    # Every listed seed was validated with it, and from the checkpoint its run recorded.
    for section in ("sasrec", "genret"):
        with_record(window(section, 1), None, FileNotFoundError,
                    "no record of seed 1's list with the term")  # fmt: skip
        with_record(window(section, 1), lambda r: r["window"].update(beta=0.5), ValueError,
                    "scored at another window, weight or beam width")  # fmt: skip
        for seed in (0, 1):
            with_record(window(section, seed), lambda r: r.update(checkpoint_sha256_16="0" * 16),
                        RuntimeError, "not of the checkpoint its run recorded")  # fmt: skip
    with_record(window("genret", 1), lambda r: r["window"].update(beams=5), ValueError,
                "scored at another window, weight or beam width")  # fmt: skip
    with_record(valid("content", 1), lambda r: r["prior"].update(beta=0.5), ValueError,
                "reports at another beta or window than seed 0's")  # fmt: skip
    with_record(valid("content", 1), lambda r: r["prior"].update(days=30), ValueError,
                "reports at another beta or window than seed 0's")  # fmt: skip
    with_record(valid("content", 1), lambda r: r.pop("prior"), ValueError, "holds no prior")
    # A change in seed 0's record is a change in what the lists add: the caller named another.
    with_record(window("sasrec", 0), lambda r: r["window"].update(beta=0.5), ValueError,
                "scored at another window|name what each list adds")  # fmt: skip
    with_record(window("genret", 0), lambda r: r["window"].update(beams=5), ValueError,
                "scored at another window|name what each list adds")  # fmt: skip
    refused(ValueError, "name what each list adds", None)
    refused(ValueError, "name what each list adds", {k: SCORING[k] for k in ("sasrec", "genret")})

    # Where 8.3-i allows no extra read: without a record of seed 0 a list is the model's own,
    # and a list that adds something is refused its second read before the launch is logged.
    with monkeypatch.context() as closed:
        closed.setattr(heldout, "EXTRA_READS", set())
        fewer = runs.final_test_plan(every)
        assert list(fewer) == list(plan)[:-1]  # and no reference line is planned
        with pytest.raises(HeldoutAccessError, match="no without_term evaluation"):
            launch.test_remote("x", fewer, allow_heldout=True, expect_scoring=SCORING)
        assert read_log(every) == [] and fake.spawned == []
        saved = window("sasrec", 0).read_text()
        window("sasrec", 0).unlink()
        assert runs.reported_scoring(every, "sasrec") == {}
        window("sasrec", 0).write_text(saved)

    # The scoring is told what the lists add, and refuses what cannot be meant, before it reads.
    digests = {}
    for section in ("sasrec", "content", "genret"):
        digests |= runs.validated_digests(every, section)
    reads, load = [], runs.load_dataset
    monkeypatch.setattr(runs, "load_dataset", lambda *a, **k: reads.append(k) or load(*a, **k))

    def told(section, **term):
        ((kind, added),) = SCORING[section].items()
        changed = {k: v for k, v in {**added, **term}.items() if v is not None}
        return {**SCORING, section: {kind: changed}}

    for scoring, why in (
        ({**SCORING, "popularity": {"window": {"days": 300, "beta": 1.0}}}, "nothing is added"),
        ({**SCORING, "retriever": {"window": {"days": 300, "beta": 1.0}}}, "nothing is added"),
        ({k: v for k, v in SCORING.items() if k != "content"}, "trained with a prior"),
        ({**SCORING, "content": {"window": {"days": 300, "beta": 2.0}}}, "takes a prior"),
        ({**SCORING, "sasrec": {"prior": {"days": 300, "beta": 0.25}}}, "takes a window"),
        (told("content", beta=1.0), "kept no pass at beta"),
        (told("content", days=30), "is not a prior of 300 days"),
        (told("sasrec", days=30), "is not a window of 300 days"),
        (told("sasrec", beams=9), "is not a window of 300 days"),
        (told("sasrec", beta=-1.0), "is not a window of 300 days"),
        (told("genret", beams=None), "is not a window of 300 days"),
        (told("genret", beams=0), "at least one item"),
    ):
        with pytest.raises(ValueError, match=why):
            runs.score_launched_tests(every, plan, digests, scoring, ck, "cpu")
    other = {**every, "covisit": {**every["covisit"], "top_k": 7}}
    with pytest.raises(RuntimeError, match="is not the plan"):
        runs.score_launched_tests(other, plan, digests, SCORING, ck, "cpu")
    assert reads == []
    out = runs.score_launched_tests(every, plan, digests, SCORING, ck, "cpu")
    assert reads == [{}, {"allow_heldout": True}]
    assert set(out["sections"]["sasrec"]) == {"per_seed", "checkpoints", "without_term"}
    assert set(out["sections"]["popularity"]) == {"per_seed", "checkpoints"}


def test_a_weight_of_zero_is_one_list_and_a_stopped_launch_is_resumed_list_by_list(
    cfg, tmp_path, monkeypatch
):
    from gvcr.m2 import heldout, runs
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "ck"
    every = _with_terms(cfg, ck, monkeypatch)
    # SASRec's and the decoder's seed 0 are recorded as having chosen a weight of 0, and the
    # content tower's as having kept a beta of 0: each reported list is then the list without a
    # term, the decoder's at the width its seed 0 chose, and there is no second list to read.
    for section in ("sasrec", "genret"):
        key = runs.rung_config(every, section)[0]
        for seed in (0, 1):
            name = f"{runs.family(section)}-{key}-seed{seed}-days300.json"
            path = _results(every) / "window" / name
            record = json.loads(path.read_text())
            path.write_text(json.dumps({**record, "window": {**record["window"], "beta": 0.0}}))
    key = runs.rung_config(every, "content")[0]
    for seed in (0, 1):
        path = _results(every) / "valid" / f"content-{key}-seed{seed}.json"
        record = json.loads(path.read_text())
        record["prior"] |= {"beta": 0.0} | ({"best_beta": 0.0} if seed == 0 else {})
        path.write_text(json.dumps(record))
    zeros = {
        "sasrec": {"window": {"days": 300, "beta": 0.0}},
        "content": {"prior": {"days": 300, "beta": 0.0}},
        "genret": {"window": {"days": 300, "beta": 0.0, "beams": 9}},
    }
    plan = runs.final_test_plan(every)
    assert runs.planned_scoring(every, plan) == zeros
    six = [pair for pair in NINE if pair[1] != "without_term"]
    evaluations = runs.final_evaluations(every, plan, zeros)
    assert [(rung, role) for _, rung, role, _ in evaluations] == six
    assert [e[3].get("scoring") for e in evaluations] == [
        None, None, zeros["sasrec"], zeros["content"], zeros["genret"], None,
    ]  # fmt: skip
    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)
    real, writes = heldout.record_test, []
    scored, once, twice, widths = [], runs.evaluate, runs.evaluate_offsets, []
    build = runs.genret_test_scorer

    def stops_after_three(*args, **kwargs):  # the caller stops while it records
        if len(writes) == 3:
            raise KeyboardInterrupt
        writes.append((args[1], args[2]))
        return real(*args, **kwargs)

    monkeypatch.setattr(heldout, "record_test", stops_after_three)
    with monkeypatch.context() as watch:
        watch.setattr(runs, "evaluate", lambda *a, **k: scored.append(1) or once(*a, **k))
        watch.setattr(runs, "evaluate_offsets", lambda *a, **k: scored.append(2) or twice(*a, **k))
        watch.setattr(
            runs, "genret_test_scorer", lambda p, w, d: widths.append(w) or build(p, w, d)
        )
        with pytest.raises(KeyboardInterrupt):
            launch.test_remote("x", plan, allow_heldout=True, expect_scoring=zeros)
    # One scoring a list and a seed, and none for a list that is not logged.
    assert scored == [1] * (2 + 2 + 2 + 2 + 1) and widths == [9, 9]
    assert writes == six[:3]
    monkeypatch.setattr(heldout, "record_test", real)
    launch_id = read_log(every)[0]["launch_id"]
    kept = fake.kept[launch_id]
    assert all("without_term" not in s for s in kept["sections"].values())
    # The kept scores are recorded as the launch logged them: scores that add something else,
    # or that are not of the configured seeds, are refused.
    saved = json.loads(json.dumps(kept))
    kept["scoring"] = {**zeros, "genret": {"window": {"days": 300, "beta": 1.0, "beams": 9}}}
    with pytest.raises(RuntimeError, match="where launch .* logged"):
        launch.test_remote_resume("x", launch_id)
    fake.kept[launch_id] = json.loads(json.dumps(saved))
    fake.kept[launch_id]["sections"]["genret"]["per_seed"].pop("1")
    with pytest.raises(RuntimeError, match="genret: the kept final scores are not of the"):
        launch.test_remote_resume("x", launch_id)
    fake.kept[launch_id] = saved  # as the volume gives them back: through JSON
    rest = launch.test_remote_resume("x", launch_id)
    assert [(r["rung"], r["role"]) for r in rest] == six[3:]
    entries = read_log(every)
    logged = [(e["rung"], e["role"]) for e in entries if e["kind"] == "test_evaluation"]
    assert logged == six and entries[-1]["outcome"] == "done" and len(fake.spawned) == 1
    for section, rung in (("sasrec", "sasrec"), ("content", "two_tower"), ("genret", "generative")):
        entry = next(e for e in entries if e.get("rung") == rung)
        assert entry["config"]["scoring"] == zeros[section]


def test_a_launch_stopped_between_a_rungs_two_lists_records_the_second_on_resume(
    cfg, tmp_path, monkeypatch
):
    from gvcr.m2 import heldout, runs
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "ck"
    every = _with_terms(cfg, ck, monkeypatch)
    plan = runs.final_test_plan(every)
    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)
    real, writes = heldout.record_test, []

    def stops_after_five(*args, **kwargs):
        if len(writes) == 5:
            raise KeyboardInterrupt
        writes.append((args[1], args[2]))
        return real(*args, **kwargs)

    monkeypatch.setattr(heldout, "record_test", stops_after_five)
    with pytest.raises(KeyboardInterrupt):
        launch.test_remote("x", plan, allow_heldout=True, expect_scoring=SCORING)
    assert writes == NINE[:5] and NINE[4:6] == [
        ("two_tower", "final"),
        ("two_tower", "without_term"),
    ]
    monkeypatch.setattr(heldout, "record_test", real)
    launch_id = read_log(every)[0]["launch_id"]
    kept = fake.kept[launch_id]
    saved = json.loads(json.dumps(kept))
    kept["sections"]["sasrec"]["without_term"].pop("1")  # a second list of other seeds
    with pytest.raises(RuntimeError, match="sasrec: the kept without_term scores are not of the"):
        launch.test_remote_resume("x", launch_id)
    fake.kept[launch_id] = saved
    # The validation records may change after a launch: it is recorded as it was logged.
    key = runs.rung_config(every, "sasrec")[0]
    for seed in (0, 1):
        (_results(every) / "window" / f"sasrec-{key}-seed{seed}-days300.json").unlink()
    rest = launch.test_remote_resume("x", launch_id)
    assert [(r["rung"], r["role"]) for r in rest] == NINE[5:]
    logged = [(e["rung"], e["role"]) for e in read_log(every) if e["kind"] == "test_evaluation"]
    assert logged == NINE and len(fake.spawned) == 1


def test_a_smoke_run_makes_the_whole_final_step_on_its_stand_in(cfg, tmp_path, monkeypatch):
    """The stand-in of a smoke run has no test period of its own and its numbers are never
    reported: its final step makes every read of the real one, on any category, with what its
    own seed 0 chose, which the caller need not name."""
    from gvcr.m2 import heldout, launch, runs
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "data" / "checkpoints"  # where a smoke run keeps them
    every = _with_terms(cfg, ck, monkeypatch, smoke=True)
    assert every["data"]["category"] not in heldout.EXTRA_READS
    assert heldout.extra_reads_allowed(every) and not heldout.extra_reads_allowed(cfg)
    plan = runs.final_test_plan(every)
    assert list(plan)[-1] == "text_neighbours"
    monkeypatch.setattr(launch, "load_config", lambda config, **_: every)
    monkeypatch.setattr(launch, "git_state", lambda: {"commit": "abc1234", "dirty": True})
    other = {**SCORING, "sasrec": {"window": {"days": 300, "beta": 0.5}}}
    with pytest.raises(ValueError, match="name what each list adds"):  # a wrong name still counts
        launch.test_remote("x", plan, allow_heldout=True, smoke=True, expect_scoring=other)
    assert read_log(every) == []
    results = launch.test_remote("x", plan, allow_heldout=True, smoke=True)
    assert [(r["rung"], r["role"]) for r in results] == NINE
    entries = read_log(every)
    assert entries[0]["scoring"] == SCORING and entries[-1]["outcome"] == "done"
    final = next(r for r in results if (r["rung"], r["role"]) == ("generative", "final"))
    assert final["config"]["scoring"] == SCORING["genret"] and final["smoke"] is True


def test_the_final_test_step_checks_here_scores_there_and_logs_each_rung(
    cfg, tmp_path, monkeypatch
):
    import shutil

    from gvcr.m2 import runs
    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    plan = runs.final_test_plan(every)
    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)
    with pytest.raises(ValueError, match="name the configurations"):
        launch.test_remote("x", None, allow_heldout=True)
    with pytest.raises(ValueError, match="expected"):
        launch.test_remote("x", {**plan, "genret": "0" * 10}, allow_heldout=True)
    assert read_log(every) == [] and fake.spawned == []  # refused before any launch
    results = launch.test_remote("x", plan, allow_heldout=True)
    kinds = [e["kind"] for e in read_log(every)]
    assert kinds == ["test_launch", "test_call"] + ["test_evaluation"] * 5 + ["test_outcome"]
    rungs = ["popularity", "covisit", "sasrec", "two_tower", "generative"]
    assert [r["rung"] for r in results] == rungs
    assert all(r["valid_config_hash"] == plan[s] for r, s in zip(results, plan, strict=True))
    with pytest.raises(HeldoutAccessError):  # each configuration once: refused before a launch
        launch.test_remote("x", plan, allow_heldout=True)
    assert len(fake.spawned) == 1 and len(read_log(every)) == 8
    # the scores are those of the local test step on the same checkpoint
    other = {**every, "paths": {**every["paths"], "results_dir": str(tmp_path / "other")}}
    shutil.copytree(tmp_path / "results" / "valid", tmp_path / "other" / "valid")
    key = runs.rung_config(other, "content")[0]
    local = runs.run_content_test(other, ck, allow_heldout=True, expect={"final": key})
    assert local["metrics_per_seed"] == results[3]["metrics_per_seed"]


def test_a_stopped_launch_is_resumed_from_its_kept_scores_and_never_read_again(
    cfg, tmp_path, monkeypatch
):
    from gvcr.m2 import heldout, runs
    from gvcr.m2.harness import HeldoutAccessError
    from gvcr.m2.heldout import read_log

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    plan = runs.final_test_plan(every)
    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)
    real = heldout.record_test
    writes = []

    def stops_after_two(*args, **kwargs):  # the caller stops while it records
        if len(writes) == 2:
            raise KeyboardInterrupt
        writes.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(heldout, "record_test", stops_after_two)
    with pytest.raises(KeyboardInterrupt):
        launch.test_remote("x", plan, allow_heldout=True)
    launch_id = read_log(every)[0]["launch_id"]
    assert [e["kind"] for e in read_log(every)][-1] == "test_evaluation"  # two recorded, no outcome
    with pytest.raises(HeldoutAccessError, match="no outcome"):  # no second read
        launch.test_remote("x", plan, allow_heldout=True)
    assert len(fake.spawned) == 1
    monkeypatch.setattr(heldout, "record_test", real)
    rest = launch.test_remote_resume("x", launch_id)
    assert [r["rung"] for r in rest] == ["sasrec", "two_tower", "generative"]  # the other three
    entries = read_log(every)
    assert [e["kind"] for e in entries].count("test_evaluation") == 5
    assert entries[-1] == {**entries[-1], "kind": "test_outcome", "outcome": "done"}
    assert {e["commit"] for e in entries if e["kind"] == "test_evaluation"} == {"abc1234"}
    with pytest.raises(HeldoutAccessError):
        launch.test_remote_resume("x", launch_id)  # already done


def test_a_client_error_leaves_the_launch_to_resume_not_failed(cfg, tmp_path, monkeypatch):
    import modal

    from gvcr.m2 import runs
    from gvcr.m2.heldout import pending_launches, read_log

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    plan = runs.final_test_plan(every)
    _FakeModal(every, ck, monkeypatch, client_error=modal.exception.ServiceError("unavailable"))
    launch = _home_launch(monkeypatch, every)
    with pytest.raises(modal.exception.ServiceError):
        launch.test_remote("x", plan, allow_heldout=True)
    assert "test_outcome" not in [e["kind"] for e in read_log(every)]  # not "failed"
    (pending,) = pending_launches(every)
    assert len(launch.test_remote_resume("x", pending["launch_id"])) == 5  # from the kept scores
    assert read_log(every)[-1]["outcome"] == "done"


def test_a_failed_scoring_is_closed_by_resume_and_frees_the_next_launch(cfg, tmp_path, monkeypatch):
    from gvcr.m2 import runs
    from gvcr.m2.heldout import pending_launches, read_log

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    plan = runs.final_test_plan(every)
    _FakeModal(every, ck, monkeypatch, fail=RuntimeError("a checkpoint was refused"))
    launch = _home_launch(monkeypatch, every)
    with pytest.raises(RuntimeError, match="refused"):
        launch.test_remote("x", plan, allow_heldout=True)
    (pending,) = pending_launches(every)  # the caller never logs "failed" itself
    with pytest.raises(RuntimeError, match="refused"):
        launch.test_remote_resume("x", pending["launch_id"])
    outcome = read_log(every)[-1]
    assert (outcome["kind"], outcome["outcome"]) == ("test_outcome", "failed")
    assert "refused" in outcome["detail"] and pending_launches(every) == []
    _FakeModal(every, ck, monkeypatch)
    assert len(launch.test_remote("x", plan, allow_heldout=True)) == 5


@pytest.mark.parametrize("builtin", [True, False], ids=["the built-in error", "Modal's error"])
def test_resume_waits_for_a_running_call_and_refuses_another_configuration(
    cfg, tmp_path, monkeypatch, builtin
):
    import modal

    from gvcr.m2 import runs
    from gvcr.m2.heldout import pending_launches, read_log

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    plan = runs.final_test_plan(every)
    # Modal 1.6 answers a poll of an unfinished call with the built-in TimeoutError, which its
    # own class of that name does not derive from; either is "still runs", never "failed".
    assert not issubclass(TimeoutError, modal.exception.TimeoutError)
    assert not issubclass(modal.exception.TimeoutError, TimeoutError)
    error = TimeoutError if builtin else modal.exception.TimeoutError
    fake = _FakeModal(every, ck, monkeypatch, running=error)
    launch = _home_launch(monkeypatch, every)
    with pytest.raises(KeyboardInterrupt):
        launch.test_remote("x", plan, allow_heldout=True)  # the caller is stopped while it waits
    (pending,) = pending_launches(every)
    before = read_log(every)
    for _ in range(2):  # asked too early, and again: nothing is logged
        with pytest.raises(RuntimeError, match="still runs"):
            launch.test_remote_resume("x", pending["launch_id"])
    assert read_log(every) == before and pending_launches(every) == [pending]
    changed = {**every, "covisit": {**every["covisit"], "top_k": 7}}
    monkeypatch.setattr(launch, "load_config", lambda config, **_: changed)
    with pytest.raises(RuntimeError, match="not the one launch"):
        launch.test_remote_resume("x", pending["launch_id"])
    assert "test_evaluation" not in [e["kind"] for e in read_log(every)] and fake.kept == {}


def test_a_launch_with_no_call_is_closed_by_hand_only(cfg, tmp_path, monkeypatch):
    from gvcr.m2 import heldout, runs
    from gvcr.m2.heldout import pending_launches

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    plan = runs.final_test_plan(every)
    fake = _FakeModal(every, ck, monkeypatch)
    launch = _home_launch(monkeypatch, every)

    def stopped(*_):  # stopped after the launch was logged, before the call was
        raise KeyboardInterrupt

    monkeypatch.setattr(heldout, "log_test_call", stopped)
    with pytest.raises(KeyboardInterrupt):
        launch.test_remote("x", plan, allow_heldout=True)
    (pending,) = pending_launches(every)
    fake.kept.clear()  # in this case the call never ran
    with pytest.raises(RuntimeError, match="logged no call"):
        launch.test_remote_resume("x", pending["launch_id"])
    with pytest.raises(ValueError, match="reason"):
        launch.test_remote_close("x", pending["launch_id"], "")
    launch.test_remote_close("x", pending["launch_id"], "spawn stopped; no app running")
    assert pending_launches(every) == []


def test_the_final_scoring_refuses_another_checkpoint_before_reading_the_test_period(
    cfg, tmp_path, monkeypatch
):
    from gvcr.m2 import runs

    ck = tmp_path / "ck"
    every = _every_rung(cfg, ck)
    digests = {
        **runs.validated_digests(every, "content"),
        **runs.validated_digests(every, "genret"),
    }
    reads = []
    real = runs.load_dataset
    monkeypatch.setattr(runs, "load_dataset", lambda c, **kw: reads.append(kw) or real(c, **kw))
    wrong = {k: "0" * 16 for k in digests}
    with pytest.raises(RuntimeError, match="not the checkpoint"):
        runs.score_final_tests(every, ["content", "genret"], wrong, ck, "cpu", True)
    assert not any(kw.get("allow_heldout") for kw in reads)
    from gvcr.m2.harness import HeldoutAccessError

    with pytest.raises(HeldoutAccessError):  # the flag, for any other caller
        runs.score_final_tests(every, ["content"], digests, ck, "cpu")
