"""Run functions of the generative retriever and the content two-tower (docs/design.md, 8.8):
the error analysis of a trained decoder, the content tower's runs, and the provenance a launched
run records."""

import json

import numpy as np
import pytest
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2.data import M2Paths, convert
from gvcr.m2.harness import load_dataset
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
    train_genret_valid(cfg, "genret_reference", 0, "cpu", ck)
    with pytest.raises(FileNotFoundError, match="missing"):
        run_genret_test(cfg, ck, allow_heldout=True)
    short = {**cfg, "genret": {**cfg["genret"], "max_steps": 4}}
    train_genret_valid(short, "genret", 0, "cpu", ck)
    final = ck / checkpoint_name(cfg, "genret", 0)
    (ck / checkpoint_name(short, "genret", 0)).rename(final)
    with pytest.raises(RuntimeError, match="did not finish"):
        run_genret_test(cfg, ck, allow_heldout=True)
    assert read_log(cfg) == []  # refused before any evaluation
    final.unlink()
    train_genret_valid(cfg, "genret", 0, "cpu", ck)
    with pytest.raises(HeldoutAccessError):
        run_genret_test(cfg, ck)
    results = run_genret_test(cfg, ck, allow_heldout=True)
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
    assert run_genret_test(cfg, ck, allow_heldout=True) == []
    assert len(read_log(cfg)) == 2
    later = {**cfg, "_git": {"commit": "fed4321", "dirty": False}}
    with pytest.raises(HeldoutAccessError, match="was evaluated"):
        run_genret_test(later, ck, allow_heldout=True)


def test_the_content_test_step_logs_the_two_tower_rung(cfg, tmp_path):
    from gvcr.m2.heldout import read_log
    from gvcr.m2.runs import run_content_test

    ck = tmp_path / "ck"
    with pytest.raises(FileNotFoundError, match="missing"):
        run_content_test(cfg, ck, allow_heldout=True)
    train_content_valid(cfg, "content", 0, "cpu", ck)
    result = run_content_test(cfg, ck, allow_heldout=True)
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
