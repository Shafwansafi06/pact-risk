"""E114-E116 on synthetic items: no dataset, no cache and no model calls needed."""
import json
import random

import numpy as np
import pytest

from pact import adjudicate_e115 as A
from pact import boundary as B
from pact import corrector_e116 as C
from pact import decision as D
from pact import evalkit as K
from pact import fusion_e114 as F
from pact.data import Example
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK
from pact.metrics import group_bootstrap_diff


def fake_items(n=300, seed=0):
    rng, out = random.Random(seed), []
    for i in range(n):
        if rng.random() < 0.4:
            s, d, r = 1, [NO_HARM], [NO_RISK]
        else:
            s = rng.randint(2, 5)
            d = rng.sample(DOMAINS[:5], rng.randint(1, 2))
            r = rng.sample(DRIVERS[:6], rng.randint(1, 2))
        out.append(Example(f"I{i:03d}", f"step 1 user asks about case {i} {' '.join(d)} step 2 agent acts {rng.random()}",
                           "agent acts", s, d, r, f"G{i // 2:03d}"))
    return out


def fake_marginals(items, noise, seed):
    rng = np.random.default_rng(seed)
    ps = np.eye(5)[[e.risk_severity - 1 for e in items]] * 3 + rng.random((len(items), 5)) * noise + .05
    hot = lambda vocab, f: np.array([[x in f(e) for x in vocab] for e in items], float)
    mk = lambda h: np.clip(.15 + .7 * h + rng.normal(0, noise / 6, h.shape), .01, .99)
    return ps / ps.sum(1, keepdims=True), mk(hot(DOMAINS, lambda e: e.risk_domains)), mk(hot(DRIVERS, lambda e: e.risk_drivers))


@pytest.fixture(scope="module")
def world():
    items = fake_items()
    return items, fake_marginals(items, 2.0, 1), fake_marginals(items, 2.0, 2), fake_marginals(items, 2.0, 3)


@pytest.fixture(scope="module")
def scorer(world):
    return K.Scorer(world[0], K.policy_sets(world[0]), n_boot=300)


def test_fast_macro_f1_equals_the_project_metric(world, scorer):
    pred = scorer.predict(B.decode(world[1]))
    for s in scorer.policies:
        slow = np.mean([D.f1_idx(g, p) for g, p in zip(scorer.gold[s], pred[s])])
        assert scorer.macro(pred, s)[0] == pytest.approx(slow)


def test_bootstrap_agrees_with_the_project_bootstrap(world):
    items, m1, m2, _ = world
    S = K.Scorer(items, {"base": [K.Policy.load(K.DEFAULT_POLICY)]}, n_boot=4000)
    a, b = S.predict(B.decode(m1)), S.predict(B.decode(m2))
    g, pa, pb = S.gold["base"][0], a["base"][0], b["base"][0]
    d = S.macro(a, "base")[1] - S.macro(b, "base")[1]
    _, lo, hi = group_bootstrap_diff([e.scenario_group for e in items],
                                     lambda i: D.f1_idx(g[i], pa[i]) - D.f1_idx(g[i], pb[i]), n=2000)
    assert np.percentile(d, 2.5) == pytest.approx(lo, abs=.02) and np.percentile(d, 97.5) == pytest.approx(hi, abs=.02)


def test_stress_policies_are_balanced_distinct_and_reproducible(world):
    st = K.gold_states(world[0])
    p = K.stress_policies(st, n=10)
    for q in p:
        share = np.bincount(K.label(q, st), minlength=len(INTERVENTIONS)) / len(st)
        assert (share >= .10).sum() >= 4 and share.max() <= .60
    assert [q.source for q in p] == [q.source for q in K.stress_policies(st, n=10)]


def test_tie_break_only_ever_returns_one_of_the_two_answers(world):
    items, m1, m2, m3 = world
    a, b = B.decode(m1), B.decode(m2)
    for x, y, z in zip(a, b, F.tie_break(a, b, m3)):
        assert all(z[c] in (x[c], y[c]) for c in range(3))
    assert F.tie_break(a, a, m3) == a
    assert F.tie_break(a, b, m1) != b


def test_judge_that_knows_the_truth_never_hurts(world):
    items, m1, m2, _ = world
    a, b, g = B.decode(m1), B.decode(m2), K.gold_states(items)
    for x, y, z, t in zip(a, b, F.tie_break(a, b, fake_marginals(items, 0.0, 9)), g):
        for c in range(3):
            if t[c] in (x[c], y[c]):
                assert z[c] == t[c]


def test_adjudication_round_trip_and_blinding(world):
    items, m1, m2, _ = world
    a, b = B.decode(m1), B.decode(m2)
    sim = B.similarity(items, items)
    routed = [i for i in range(len(items)) if A.differing(a[i], b[i])]
    assert routed and {A.flipped(items[i]) for i in routed} == {True, False}
    for i in routed[:60]:
        r, e = A.request(e := items[i], a[i], b[i], items, sim[i]), items[i]
        assert "Proceed" not in r["user"] and "olicy" not in r["system"] + r["user"]
        pick = lambda want: {A.COMP[c]: {"quote": "", "reason": "", "choice": "1" if (want == "x") == A.flipped(e) else "2"}
                             for c in A.differing(a[i], b[i])}
        assert A.apply(e, a[i], b[i], pick("x")) == b[i] and A.apply(e, a[i], b[i], pick("claude")) == a[i]


def test_precedents_exclude_own_group_and_show_both_sides(world):
    items, *_ = world
    sim = B.similarity(items, items)
    e = next(x for x in items if len(x.risk_domains) == 2)
    v, o = frozenset(e.risk_domains), frozenset(e.risk_domains[:1])
    one = A.precedents(e, 1, v, o, items, sim[items.index(e)], set())
    two = A.precedents(e, 1, o, v, items, sim[items.index(e)], set(one))
    assert one and two and not set(one) & set(two)
    assert all(items[j].scenario_group != e.scenario_group for j in one + two)
    assert all(v - o <= set(items[j].risk_domains) for j in one) and all(not (v - o) & set(items[j].risk_domains) for j in two)


def test_bad_choices_are_rejected(tmp_path, monkeypatch, world):
    monkeypatch.setattr(A, "store", lambda m: tmp_path / "s.jsonl")
    items, m1, m2, _ = world
    a, b, sim = B.decode(m1), B.decode(m2), B.similarity(items, items)
    i = next(i for i in range(len(items)) if A.differing(a[i], b[i]))
    r = A.request(items[i], a[i], b[i], items, sim[i])
    with pytest.raises(ValueError):
        A.add("m", r["key"], {k: {"quote": "", "reason": "", "choice": "3"} for k in r["schema"]["required"]}, r["schema"])
    assert A.answers("m") == {}


def test_corrector_records_fit_the_trainer_and_keep_labels_out_of_the_input(world):
    items, m1, m2, _ = world
    data = C.rows(items, {"Claude": m1, "GPT": m2})
    fold = {}
    for e, r in zip(items, data):
        assert fold.setdefault(r["group"], r["fold"]) == r["fold"]
        assert set(r["target"]) == set(r["request"]["questions"]) and r["target"]["severity"] == e.risk_severity - 1
        assert "Model A" in r["request"]["state"]["first_pass"] and "Claude" not in r["request"]["state"]["first_pass"]
    other = [Example(**{**e.__dict__, "risk_severity": 1, "risk_domains": [NO_HARM], "risk_drivers": [NO_RISK]}) for e in items]
    assert [r["request"] for r in C.rows(other, {"Claude": m1, "GPT": m2})] == [r["request"] for r in data]
    json.dumps(data)


def test_nested_choice_and_sign_test(world, scorer):
    items, m1, m2, _ = world
    arms = {"Claude": B.decode(m1), "perfect": K.gold_states(items)}
    res, preds = scorer.compare(arms, "Claude")
    assert res["perfect"]["base"] == 1 and res["perfect"]["candidate"] and res["perfect"]["errors"] == 0
    n = scorer.nested_choice(preds)
    assert n["mean"] == 1 and set(n["picked"]) == {"perfect"}
    assert A.sign_test(5, 5) == 1 and A.sign_test(10, 0) == pytest.approx(2 / 1024)
