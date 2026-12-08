"""Training of the semantic-ID decoder (docs/design.md, 8.8-d): it runs, selects on validation,
and resumes exactly."""

import numpy as np
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2.data import convert
from gvcr.m2.genret import SemanticDecoder
from gvcr.m2.genret_train import load_best, readable_codes, shape, train
from gvcr.m2.harness import cases, catalogue, load_dataset, training
from gvcr.m2.tokenizer import semantic_ids

C = {"collision_codes": 16, "levels": 2, "codebook": 3, "width": 16, "layers": 1, "heads": 2, "head_dim": 8, "ff": 32,
     "dropout": 0.1, "lr": 0.01, "warmup": 2, "weight_decay": 0.0, "batch_size": 8,
     "max_steps": 12, "eval_every": 4, "patience": 5, "beams": 5, "eval_chunk": 4}  # fmt: skip


@pytest.fixture
def setup(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=3)
    convert(cfg)
    ds = load_dataset(cfg)
    vectors = np.random.default_rng(0).standard_normal((ds.n_items, 4))
    codes, _ = semantic_ids(vectors, ds.item_seen, catalogue(ds, "valid"), 2, 3, seed=0)
    args = (C, cfg["eval"], codes, training(ds, 3).examples, ds, cases(ds, "valid", 3),
            np.flatnonzero(catalogue(ds, "valid")), 0, "cpu")  # fmt: skip
    return args, tmp_path


class Preempted(Exception):
    pass


def test_training_selects_on_validation_and_resumes_exactly(setup):
    args, tmp = setup
    quiet = {"log": lambda _: None}
    straight = train(*args, tmp / "a.pt", **quiet)
    assert straight["steps"] == 12 and len(straight["curve"]) == 3
    best = max(straight["curve"], key=lambda e: e["ndcg@1"])
    assert straight["best_step"] == best["step"]

    def stop_after_first(saved=[]):  # noqa: B006 (counts the checkpoints written)
        saved.append(1)
        if len(saved) == 1:
            raise Preempted

    with pytest.raises(Preempted):
        train(*args, tmp / "b.pt", after_checkpoint=stop_after_first, **quiet)
    resumed = train(*args, tmp / "b.pt", **quiet)
    assert resumed["resumed_after_step"] == 4
    a = torch.load(tmp / "a.pt", weights_only=False)["model"]
    b = torch.load(tmp / "b.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    _, codes = load_best(tmp / "a.pt", "cpu")
    assert np.array_equal(codes, args[2])


def test_a_checkpoint_with_other_semantic_ids_is_refused(setup):
    args, tmp = setup
    train(*args, tmp / "c.pt", log=lambda _: None)
    other = args[2].copy()
    other[0, -1] = other[:, -1].max() + 1  # a new collision code: still unique, but different
    with pytest.raises(RuntimeError, match="other semantic IDs"):
        train(args[0], args[1], other, *args[3:], tmp / "c.pt", log=lambda _: None)


def test_the_model_does_not_depend_on_items_first_seen_later(setup):
    """8.8-i: items numbered late, whatever their codes, change neither the model's shape nor
    its initial weights; one beyond the collision codes reads as the reserved code."""
    args, _ = setup
    codes, first_pass = args[2], args[6]
    later = codes[:3].copy()
    later[:, -1] = codes[:, -1].max() + 40  # beyond every collision code the first pass needs
    more = np.concatenate([codes, later])
    a, b = shape(C, codes, 3, first_pass), shape(C, more, 3, first_pass)
    assert a == b and a.sizes[-1] == C["collision_codes"] + 1  # + the reserved code
    torch.manual_seed(0)
    wa = SemanticDecoder(a).state_dict()
    torch.manual_seed(0)
    wb = SemanticDecoder(b).state_dict()
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    readable, beyond = readable_codes(more, b.sizes)
    assert beyond[-3:].all() and (readable[-3:, -1] == b.sizes[-1] - 1).all()
    assert not beyond[first_pass].any() and np.array_equal(readable[first_pass], codes[first_pass])
    with pytest.raises(ValueError, match="collision_codes must be set"):
        shape({k: v for k, v in C.items() if k != "collision_codes"}, codes, 3, first_pass)
    too_few = int(codes[first_pass, -1].max())  # one fewer than the catalogue needs
    with pytest.raises(ValueError, match="needs"):
        shape(dict(C, collision_codes=too_few), codes, 3, first_pass)


def test_the_decoders_depth_is_read_from_the_configuration(setup):
    args, tmp = setup
    codes, first_pass = args[2], args[6]
    assert shape(C, codes, 3, first_pass).dec_layers is None  # left out: the encoder's
    deep = shape(dict(C, dec_layers=3), codes, 3, first_pass)
    assert deep.layers == 1 and deep.decoder_layers == 3
    for wrong in (0, 1):  # at least one layer; the encoder's own number has one spelling
        with pytest.raises(ValueError, match="dec_layers"):
            shape(dict(C, dec_layers=wrong), codes, 3, first_pass)
    out = train(dict(C, dec_layers=3), *args[1:], tmp / "deep.pt", log=lambda _: None)
    model, _ = load_best(tmp / "deep.pt", "cpu")
    assert len(model.encoder) == 1 and len(model.decoder) == 3
    assert out["parameters"] > train(*args, tmp / "flat.pt", log=lambda _: None)["parameters"]


def test_a_shape_saved_before_the_decoders_depth_existed_still_loads():
    """A checkpoint holds its Shape; one written before the field existed has no value for it."""
    import pickle

    from gvcr.m2.genret import Shape

    old = Shape((3, 3, 17), 16, 1, 2, 8, 32, 0.1, 3)
    state = dict(old.__dict__)
    del state["dec_layers"]
    restored = pickle.loads(pickle.dumps(old))
    object.__setattr__(restored, "__dict__", state)  # as unpickled from an older file
    assert restored.decoder_layers == 1 and restored == old


def test_semantic_ids_are_kept_and_read_back(tmp_path, monkeypatch):
    from gvcr.m2 import runs
    from gvcr.m2.data import M2Paths
    from gvcr.m2.text import embeddings_path

    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=3)
    convert(cfg)
    n_items = load_dataset(cfg).n_items
    vectors = np.random.default_rng(0).standard_normal((n_items, 4)).astype(np.float32)
    np.save(embeddings_path(M2Paths.from_config(cfg)), vectors)
    cfg = {**cfg, "genret_reference": {"levels": 2, "codebook": 3, "kmeans_iter": 20}}
    calls = []
    real = runs.semantic_ids
    monkeypatch.setattr(runs, "semantic_ids", lambda *a: calls.append(a) or real(*a))
    first, stats = runs.genret_codes(cfg, "genret_reference", 0)
    again, stats_again = runs.genret_codes(cfg, "genret_reference", 0)
    assert len(calls) == 1 and np.array_equal(first, again) and stats == stats_again
    runs.genret_codes(cfg, "genret_reference", 1)  # another seed: fitted again
    other = {**cfg, "genret_reference": {**cfg["genret_reference"], "codebook": 2}}
    runs.genret_codes(other, "genret_reference", 0)  # another codebook: fitted again
    np.save(embeddings_path(M2Paths.from_config(cfg)), vectors + 1)
    runs.genret_codes(cfg, "genret_reference", 0)  # other vectors: fitted again
    assert len(calls) == 4


def test_collision_groups_share_items_by_the_size_of_their_group():
    from gvcr.m2.runs import collision_groups

    # prefixes: (0,0) x3, (0,1) x1, (1,1) x2; the last item is outside the mask
    codes = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 2]])
    mask = np.array([True, True, True, True, True, True, False])
    out = collision_groups(codes, mask)
    assert out == {"1": 1 / 6, "2-4": 5 / 6, "5-19": 0.0, "20-99": 0.0, "100+": 0.0}
