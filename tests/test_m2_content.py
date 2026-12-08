"""The content two-tower (docs/design.md, 8.8-f)."""

import math

import numpy as np
import pytest
import torch
from m2_fixtures import m2_config, official_lines, synthetic_sequences, write_split_files

from gvcr.m2 import content
from gvcr.m2.data import convert
from gvcr.m2.harness import cases, load_dataset, training
from gvcr.two_tower import own_session_only

C = {"logq_items": "trained", "dim": 8, "hidden": 16, "item_hidden": 16, "temperature": 0.05, "n_uniform": 1000,
     "lr": 0.01, "batch_size": 8, "max_epochs": 2, "patience": 5}  # fmt: skip


def test_own_user_rule_is_m1s_rule():
    users = torch.tensor([7, 7, 3, 3, 9])
    target = torch.tensor([0, 1, 1, 2, 3])  # candidate index of each example's target
    ours = content.own_user_only(users, target, 4)
    m1 = own_session_only(torch.tensor([0, 0, 1, 1, 2]), target, 4)
    assert torch.equal(ours, m1)


@pytest.fixture
def setup(tmp_path):
    write_split_files(tmp_path / "data", official_lines(synthetic_sequences()))
    cfg = m2_config(tmp_path / "data", tmp_path / "results", cap=3)
    convert(cfg)
    ds = load_dataset(cfg)
    text = np.random.default_rng(0).standard_normal((ds.n_items, 6)).astype(np.float32)
    return cfg, ds, text, tmp_path


def test_items_without_a_training_row_get_finite_scores(setup):
    _cfg, ds, text, _ = setup
    torch.manual_seed(0)
    model = content.ContentTwoTower(6, C)
    cs = cases(ds, "valid", 3)
    s = content.scorer(model, torch.from_numpy(text), "cpu")(cs.history, cs.hist_len)
    assert torch.isfinite(s).all()  # the text reaches every item, new or not


def test_the_full_softmax_branch_takes_every_trained_item_once(setup):
    _cfg, ds, text, _ = setup
    tr = training(ds, 3)
    torch.manual_seed(0)
    model = content.ContentTwoTower(6, C)
    ex = tr.examples
    trained = torch.from_numpy(np.flatnonzero(np.bincount(tr.item, minlength=tr.n_items) > 0))
    args = (model, torch.from_numpy(text), torch.from_numpy(np.where(ex.history >= 0, ex.history, 0)),
            torch.from_numpy(ex.hist_len.astype(np.int64)), torch.from_numpy(ex.target.astype(np.int64)),
            torch.from_numpy(ex.user.astype(np.int64)), trained, torch.zeros(tr.n_items))  # fmt: skip
    full = content.loss(*args, C)
    sampled = content.loss(*args, dict(C, n_uniform=3), torch.Generator().manual_seed(0))
    assert torch.isfinite(full) and torch.isfinite(sampled) and full != sampled


def test_without_in_batch_candidates_the_loss_is_cross_entropy_over_trained_items(setup):
    _cfg, ds, text, _ = setup
    tr = training(ds, 3)
    torch.manual_seed(0)
    model = content.ContentTwoTower(6, C)
    ex = tr.examples
    trained = torch.from_numpy(np.flatnonzero(np.bincount(tr.item, minlength=tr.n_items) > 0))
    t = torch.from_numpy(text)
    hist = torch.from_numpy(np.where(ex.history >= 0, ex.history, 0))
    n = torch.from_numpy(ex.hist_len.astype(np.int64))
    pos = torch.from_numpy(ex.target.astype(np.int64))
    users = torch.from_numpy(ex.user.astype(np.int64))
    got = content.loss(model, t, hist, n, pos, users, trained, torch.zeros(tr.n_items),
                       dict(C, in_batch=False))  # fmt: skip
    # By hand: each example's softmax over every trained item, its own target among them.
    scores = model.queries(model.item_vectors(t[hist]), n) @ model.item_vectors(t[trained]).T
    scores = scores / C["temperature"]
    picked = torch.stack([scores[i, int((trained == pos[i]).nonzero())] for i in range(len(pos))])
    assert torch.allclose(got, (torch.logsumexp(scores, 1) - picked).mean())
    with pytest.raises(ValueError, match="full softmax"):  # a sampled softmax has no such variant
        content.loss(model, t, hist, n, pos, users, trained, torch.zeros(tr.n_items),
                     dict(C, in_batch=False, n_uniform=3))  # fmt: skip


@pytest.fixture
def batch():
    """A random batch on a tiny model in double precision: 12 examples of 6 users over 40 items, 5
    of them without a training row, two examples with the same target."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_items, n_examples, cap = 40, 12, 3
    model = content.ContentTwoTower(6, dict(C, temperature=0.5)).double()
    text = torch.from_numpy(rng.standard_normal((n_items, 6)))
    counts = rng.integers(1, 30, n_items).astype(np.float64)
    counts[:5] = 0
    trained = torch.from_numpy(np.flatnonzero(counts > 0))
    positives = trained[torch.from_numpy(rng.integers(0, len(trained), n_examples))]
    positives[1] = positives[0]
    users = torch.from_numpy(rng.integers(0, 6, n_examples))
    history = torch.from_numpy(rng.integers(0, n_items, (n_examples, cap)))
    lengths = torch.from_numpy(rng.integers(1, cap + 1, n_examples))
    log_p = torch.from_numpy(content.log_shares(counts))
    return model, text, history, lengths, positives, users, trained, log_p


def by_hand(args, temperature, mode, n_uniform, seed):
    """The sampled softmax one candidate at a time: each example's own target, the batch's other
    distinct targets unless they came from the example's own user alone, and the uniform draws
    other than the target, each with the correction of `mode` (None: per sampler)."""
    model, text, history, lengths, positives, users, trained, log_p = args
    with torch.no_grad():
        queries = model.queries(model.item_vectors(text[history]), lengths)
        items = model.item_vectors(text)
    share, n_examples, n_trained = log_p.exp(), len(positives), len(trained)
    if n_uniform >= n_trained:
        draws, u_count = trained.tolist(), 1.0
    elif n_uniform > 0:
        pick = torch.randint(n_trained, (n_uniform,), generator=torch.Generator().manual_seed(seed))
        draws, u_count = trained[pick].tolist(), n_uniform / n_trained
    else:
        draws, u_count = [], 0.0

    def expected_count(j):  # in the whole candidate list
        return 1 - (1 - float(share[j])) ** n_examples + u_count

    total = 0.0
    for i in range(n_examples):
        t = int(positives[i])

        def score(j, i=i):
            return float(queries[i] @ items[j]) / temperature

        own = score(t)
        if mode is None:
            own -= math.log(n_examples * float(share[t]))
        terms = [own]
        for j in sorted(set(positives.tolist()) - {t}):
            owners = {int(users[k]) for k in range(n_examples) if int(positives[k]) == j}
            if owners == {int(users[i])}:
                continue
            correction = {None: math.log(n_examples * float(share[j])),
                          "mixture": math.log(expected_count(j)), "none": 0.0}[mode]  # fmt: skip
            terms.append(score(j) - correction)
        for j in draws:
            if j == t:
                continue
            correction = {None: math.log(u_count) if u_count else 0.0,
                          "mixture": math.log(expected_count(j)), "none": 0.0}[mode]  # fmt: skip
            terms.append(score(j) - correction)
        total += math.log(sum(math.exp(v) for v in terms)) - own
    return total / n_examples


MODES = [None, *content.LOGQ_MODES]


def objective(mode, n_uniform):
    return dict(C, temperature=0.5, n_uniform=n_uniform) | ({"logq": mode} if mode else {})


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n_uniform", [0, 9, 1000])
def test_each_correction_matches_a_candidate_by_candidate_computation(batch, mode, n_uniform):
    got = content.loss(*batch, objective(mode, n_uniform), torch.Generator().manual_seed(5))
    assert got.item() == pytest.approx(by_hand(batch, 0.5, mode, n_uniform, 5), abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_each_corrections_gradient_matches_finite_differences(batch, mode):
    c, params = objective(mode, 9), list(batch[0].parameters())

    def value():
        return content.loss(*batch, c, torch.Generator().manual_seed(5))

    grads = torch.autograd.grad(value(), params)
    torch.manual_seed(1)
    directions = [torch.randn_like(p) for p in params]
    slope = sum((g * d).sum() for g, d in zip(grads, directions, strict=True))
    step = 1e-6
    with torch.no_grad():
        for p, d in zip(params, directions, strict=True):
            p += step * d
        up = value()
        for p, d in zip(params, directions, strict=True):
            p -= 2 * step * d
        down = value()
    assert slope.item() == pytest.approx(((up - down) / (2 * step)).item(), rel=1e-6)


def test_the_corrections_differ_and_a_wrong_setting_is_refused(batch):
    losses = [content.loss(*batch, objective(mode, 9), torch.Generator().manual_seed(5)).item()
              for mode in MODES]  # fmt: skip
    assert len(set(losses)) == len(MODES)
    c = objective(None, 9)
    for wrong in ("unigram", "per_sampler", False):  # the default has one spelling: left out
        with pytest.raises(ValueError, match="logq must be one of"):
            content.loss(*batch, dict(c, logq=wrong))
    with pytest.raises(ValueError, match="takes no logq"):  # the full softmax alone has none
        content.loss(*batch, dict(c, logq="mixture", in_batch=False, n_uniform=1000))
    with pytest.raises(ValueError, match="must not be negative"):
        content.loss(*batch, dict(c, n_uniform=-1))


@pytest.mark.parametrize("mode", MODES)
def test_without_uniform_candidates_no_draw_is_made(batch, mode):
    generator = torch.Generator().manual_seed(5)
    before = generator.get_state()
    content.loss(*batch, objective(mode, 0), generator)
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize("mode", MODES)
def test_single_precision_holds_for_very_rare_items(mode):
    """Shares near 1e-7, where 1 - p is not representable in single precision."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_items, n_examples, cap = 40, 12, 3
    counts = np.ones(n_items)
    counts[0] = 2e7
    log_p = torch.from_numpy(content.log_shares(counts))
    assert 5e-8 < log_p[1].exp() < 2e-7
    single = content.ContentTwoTower(6, dict(C, temperature=0.5))
    double = content.ContentTwoTower(6, dict(C, temperature=0.5)).double()
    double.load_state_dict(single.state_dict())
    text = torch.from_numpy(rng.standard_normal((n_items, 6)))
    trained = torch.arange(n_items)
    args = (torch.from_numpy(rng.integers(0, n_items, (n_examples, cap))),
            torch.from_numpy(rng.integers(1, cap + 1, n_examples)),
            torch.from_numpy(rng.integers(1, n_items, n_examples)),
            torch.arange(n_examples), trained)  # fmt: skip
    c = objective(mode, 0)
    got = content.loss(single, text.float(), *args, log_p.float(), c)
    want = content.loss(double, text, *args, log_p, c)
    assert got.dtype == torch.float32
    assert got.item() == pytest.approx(want.item(), abs=1e-4)


def test_training_refuses_a_wrong_correction_before_its_first_pass(setup):
    cfg, ds, text, tmp = setup
    with pytest.raises(ValueError, match="logq must be one of"):
        content.train(dict(C, logq="unigram"), cfg["eval"], text, training(ds, 3), ds,
                      cases(ds, "valid", 3), 0, "cpu", tmp / "x.pt", log=lambda _: None)  # fmt: skip
    assert not (tmp / "x.pt").exists()


def test_the_querys_skip_starts_from_the_last_history_item(batch):
    _, text, history, lengths, *_ = batch
    torch.manual_seed(0)
    plain = content.ContentTwoTower(6, C).double()
    torch.manual_seed(0)
    skip = content.ContentTwoTower(6, dict(C, query_skip=True)).double()
    assert plain.state_dict().keys() == skip.state_dict().keys()
    same = {
        k for k in plain.state_dict() if torch.equal(plain.state_dict()[k], skip.state_dict()[k])
    }
    assert set(plain.state_dict()) - same == {"out.weight", "out.bias"}  # only these start at 0
    vectors = skip.item_vectors(text[history])
    last = vectors[torch.arange(len(lengths)), lengths - 1]
    assert torch.allclose(skip.queries(vectors, lengths), last)  # the untrained query
    assert not torch.allclose(plain.queries(vectors, lengths), last)
    value = content.loss(skip, *batch[1:], objective(None, 9), torch.Generator().manual_seed(5))
    value.backward()
    assert skip.out.weight.grad.abs().sum() > 0  # the GRU's part still learns


def test_a_prior_is_scored_at_every_beta_and_each_keeps_its_best_pass(setup):
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    quiet = {"log": lambda _: None}
    counts = np.bincount(tr.item, minlength=tr.n_items).astype(np.float64)
    prior = content.log_prior(counts)
    assert np.isclose(np.exp(prior)[counts > 0].sum(), 1.0) and prior.argmin() == counts.argmin()
    more = np.concatenate([counts, np.zeros(3)])  # items the later periods add change no value
    assert np.array_equal(content.log_prior(more)[: len(counts)], prior)
    assert np.allclose(np.exp(content.log_prior(np.array([0.0, 1.0, 3.0]))), [1 / 6, 2 / 6, 4 / 6])
    c = dict(C, max_epochs=4, patience=9)
    with_prior = dict(c, prior_betas=[0, 1, 1e6])
    plain = content.train(c, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "p.pt", **quiet)
    out = content.train(with_prior, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "q.pt",
                        prior=prior, **quiet)  # fmt: skip
    kept = out["prior"]["by_beta"]
    assert set(kept) == {"0", "1", "1e+06"} and out["prior"]["betas"] == [0.0, 1.0, 1e6]
    # Scoring does not touch the training: at beta 0 the run is the run without a prior.
    assert kept["0"]["best_epoch"] == plain["best_epoch"]
    assert kept["0"]["metrics"] == plain["metrics"]
    a = content.load_best(c, tmp / "p.pt", "cpu").state_dict()
    b = content.load_best(with_prior, tmp / "q.pt", "cpu", beta=0.0).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    # The run's own result is its best beta's, the smaller one on a tie.
    select, ks = cfg["eval"]["select"], [int(k) for k in cfg["eval"]["ks"]]
    best = max(kept, key=lambda k: (kept[k]["metrics"]["all"][select], -float(k)))
    assert content.beta_key(out["prior"]["best_beta"]) == best
    assert out["metrics"] == kept[best]["metrics"] and out["best_epoch"] == kept[best]["best_epoch"]
    assert content.kept_beta(tmp / "q.pt") == out["prior"]["best_beta"]
    assert content.kept_beta(tmp / "p.pt") is None
    assert [set(p["by_beta"]) for p in out["curve"]] == [set(kept)] * 4
    # A huge beta ranks by the prior alone.
    from gvcr.m2.harness import evaluate

    by_prior = evaluate(lambda h, n: np.tile(prior, (len(h), 1)), ds, valid, ks, 4)
    assert kept["1e+06"]["metrics"]["all"] == by_prior["all"]
    with pytest.raises(KeyError, match="kept no pass at beta"):
        content.load_best(with_prior, tmp / "q.pt", "cpu", beta=0.5)


def test_a_prior_needs_its_betas_and_a_run_resumes_exactly_with_one(setup):
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    quiet = {"log": lambda _: None}
    prior = content.log_prior(np.bincount(tr.item, minlength=tr.n_items).astype(np.float64))
    args = (cfg["eval"], text, tr, ds, valid, 0, "cpu")
    for wrong in ([1, 2], [0, 0], [0, 2, 1], [-1, 0], []):  # from 0 upwards, one spelling
        with pytest.raises(ValueError, match="prior_betas must start at 0 and rise"):
            content.train(dict(C, prior_betas=wrong), *args, tmp / "x.pt", prior=prior, **quiet)
    with pytest.raises(ValueError, match="prior_beta must be one of"):
        content.prior_betas(dict(C, prior_betas=[0, 1], prior_beta=0.5))
    with pytest.raises(ValueError, match="prior_beta needs prior_betas"):
        content.prior_betas(dict(C, prior_beta=0.5))
    c = dict(C, max_epochs=3, patience=9, prior_betas=[0, 0.5])
    for missing in ({"prior": None}, {}):  # the betas without the prior
        with pytest.raises(ValueError, match="go together"):
            content.train(c, *args, tmp / "x.pt", **missing, **quiet)
    with pytest.raises(ValueError, match="go together"):  # the prior without the betas
        content.train(C, *args, tmp / "x.pt", prior=prior, **quiet)
    assert not (tmp / "x.pt").exists()
    straight = content.train(c, *args, tmp / "a.pt", prior=prior, **quiet)
    content.train(dict(c, max_epochs=1), *args, tmp / "b.pt", prior=prior, **quiet)
    resumed = content.train(c, *args, tmp / "b.pt", prior=prior, **quiet)
    assert resumed["resumed_after_epoch"] == 1 and resumed["prior"] == straight["prior"]
    for beta in (0.0, 0.5):
        a = content.load_best(c, tmp / "a.pt", "cpu", beta=beta).state_dict()
        b = content.load_best(c, tmp / "b.pt", "cpu", beta=beta).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a)
    content.train(dict(c, max_epochs=1), *args, tmp / "d.pt", prior=prior, **quiet)
    with pytest.raises(RuntimeError, match="another prior"):  # nor resume with another prior
        content.train(c, *args, tmp / "d.pt", prior=prior + 1.0, **quiet)
    with pytest.raises(RuntimeError, match="another prior"):  # nor without one
        content.train(
            {k: v for k, v in c.items() if k != "prior_betas"}, *args, tmp / "d.pt", **quiet
        )
    # A finished run selects nothing more: it is read again whatever the prior's constant.
    again = content.train(c, *args, tmp / "a.pt", prior=prior + 1.0, **quiet)
    assert again["prior"] == straight["prior"] and again["resumed_after_epoch"] == 3


@pytest.mark.parametrize("with_prior", [True, False])
def test_a_run_stops_when_no_pass_improved_for_its_patience(setup, monkeypatch, with_prior):
    """Scripted selection values for each pass (and beta): what counts as an improvement, when
    the run stops, which pass each beta keeps with which weights, and the smaller beta on a tie."""
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    select = cfg["eval"]["select"]
    script = [  # one row a pass; one value for each of the betas 0, 1 and 2
        [0.1, 0.2, 0.2],  # all improve; 1 and 2 tie: the run's beta is 1
        [0.1, 0.2, 0.3],  # beta 2 improves: the run's beta is 2
        [0.3, 0.1, 0.1],  # beta 0 improves and ties with beta 2: the run's beta is 0
        [0.2, 0.2, 0.2],  # none improves
        [0.3, 0.2, 0.3],  # none: an equal value is no improvement
        [0.3, 0.25, 0.3],  # beta 1 improves, so the count starts again
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],  # the third pass in a row without an improvement: the run stops
        [0.9, 0.9, 0.9],  # never reached
    ]
    weights = {}  # the model after each pass, read from its checkpoint

    def metrics(value, tag):
        return {"all": {select: value}, "tag": tag}

    def many(*args, **kwargs):
        p = len(weights)
        return [metrics(v, [p + 1, b]) for b, v in zip((0, 1, 2), script[p], strict=True)]

    monkeypatch.setattr(content, "evaluate_offsets", many)
    monkeypatch.setattr(content, "evaluate", lambda *a, **k: metrics(script[len(weights)][0], None))
    c = dict(C, max_epochs=10, patience=3)
    prior = None
    if with_prior:
        c["prior_betas"] = [0, 1, 2]
        prior = content.log_prior(np.bincount(tr.item, minlength=tr.n_items).astype(np.float64))
    path = tmp / "s.pt"

    def after():
        saved = torch.load(path, weights_only=False)
        weights[saved["state"]["epoch"]] = saved["model"]

    out = content.train(c, cfg["eval"], text, tr, ds, valid, 0, "cpu", path, after_checkpoint=after,
                        log=lambda _: None, prior=prior)  # fmt: skip
    state = torch.load(path, weights_only=False)["state"]

    def same(a, b):
        return all(torch.equal(a[k], b[k]) for k in a)

    if not with_prior:  # one series, beta 0's: best at pass 3, then three passes without a better
        assert (out["epochs"], out["stopped"], out["best_epoch"]) == (6, "patience", 3)
        assert state["bad"] == 3 and same(state["best_state"], weights[3])
        return
    assert (out["epochs"], out["stopped"], state["bad"]) == (9, "patience", 3)
    for key, (value, epoch) in {"0": (0.3, 3), "1": (0.25, 6), "2": (0.3, 2)}.items():
        entry = state["by_beta"][key]
        assert (entry["best"], entry["best_epoch"]) == (value, epoch)
        assert entry["best_metrics"]["tag"] == [epoch, int(key)]
        assert same(entry["best_state"], weights[epoch])  # that pass's weights, not a later one's
    assert (state["best_beta"], state["best_epoch"], state["best"]) == (0.0, 3, 0.3)
    assert same(state["best_state"], weights[3]) and out["prior"]["best_beta"] == 0.0
    assert [(p["epoch"], p["beta"]) for p in out["curve"][:3]] == [(1, 1.0), (2, 2.0), (3, 0.0)]


def test_the_scorers_offset_is_the_prior_at_a_beta(batch):
    model, text, history, lengths, *_ = batch
    prior = torch.log(
        torch.rand(len(text), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    )
    offsets = content.prior_offsets({"temperature": 0.5}, prior, [0.0, 2.0])
    assert torch.equal(offsets[0], torch.zeros_like(prior))
    assert torch.allclose(offsets[1], 2.0 * 0.5 * prior)
    h, n = history.numpy(), lengths.numpy()
    plain = content.scorer(model, text, "cpu")(h, n)
    shifted = content.scorer(model, text, "cpu", offsets[1])(h, n)
    assert torch.allclose(shifted, plain + offsets[1][None, :])
    # cosine over temperature plus beta times the prior gives the same order
    by_definition = plain / 0.5 + 2.0 * prior[None, :]
    assert torch.equal(shifted.argsort(dim=1), by_definition.argsort(dim=1))


def test_training_resumes_exactly(setup):
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    quiet = {"log": lambda _: None}
    content.train(C, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "a.pt", **quiet)
    content.train(dict(C, max_epochs=1), cfg["eval"], text, tr, ds, valid, 0, "cpu",
                  tmp / "b.pt", **quiet)  # fmt: skip
    out = content.train(C, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "b.pt", **quiet)
    assert out["resumed_after_epoch"] == 1 and out["epochs"] == 2
    a = torch.load(tmp / "a.pt", weights_only=False)["model"]
    b = torch.load(tmp / "b.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_logq_shares_ignore_items_without_a_training_row():
    counts = np.array([3, 0, 1, 5])
    more = np.concatenate([counts, np.zeros(4, dtype=counts.dtype)])  # items seen only later
    assert np.allclose(content.log_shares(more)[:4], content.log_shares(counts))
    assert np.isclose(np.exp(content.log_shares(counts))[counts > 0].sum(), 1.0)


def test_a_checkpoint_refuses_other_text_vectors(setup):
    cfg, ds, text, tmp = setup
    tr, valid = training(ds, 3), cases(ds, "valid", 3)
    quiet = {"log": lambda _: None}
    content.train(C, cfg["eval"], text, tr, ds, valid, 0, "cpu", tmp / "a.pt", **quiet)
    content.load_best(C, tmp / "a.pt", "cpu", text)  # the vectors it was trained on load
    with pytest.raises(RuntimeError, match="other text vectors"):
        content.load_best(C, tmp / "a.pt", "cpu", text + 1)
    content.train(dict(C, max_epochs=1), cfg["eval"], text, tr, ds, valid, 0, "cpu",
                  tmp / "b.pt", **quiet)  # fmt: skip
    with pytest.raises(RuntimeError, match="other text vectors"):  # nor resume on them
        content.train(C, cfg["eval"], text + 1, tr, ds, valid, 0, "cpu", tmp / "b.pt", **quiet)


def test_training_uses_the_shares_over_trained_items(setup, monkeypatch):
    cfg, ds, text, tmp = setup
    calls = []
    real = content.log_shares
    monkeypatch.setattr(
        content, "log_shares", lambda counts: calls.append(len(counts)) or real(counts)
    )
    content.train(dict(C, max_epochs=1), cfg["eval"], text, training(ds, 3), ds,
                  cases(ds, "valid", 3), 0, "cpu", tmp / "c.pt", log=lambda _: None)  # fmt: skip
    assert calls == [ds.n_items]
