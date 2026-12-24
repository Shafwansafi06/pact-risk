"""Offline protocol tests. Every simulated inference uses an in-memory transport."""
from dataclasses import asdict
import json
from pathlib import Path
import re

import numpy as np
import pytest

from pact import crossmodel as X, pilot_analysis as PA, registry as REG
from pact import protocol_integrity as PI
from pact import rare_verifier as RV
from pact.backends import ClaudeBackend, OpenAICompatBackend, direct_request, get_backend, risk_request, verifier_request
from pact.data import Example, load_split, sha256
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK


def test_predicate_report_counts_and_correlation():
    gold = np.array([[0, 1], [1, 0], [2, 1], [0, 1]])
    ref = np.array([[1, 1], [1, 0], [2, 0], [0, 1]])
    other = np.array([[0, 1], [1, 0], [2, 0], [0, 1]])
    report = X.predicate_report(gold, ref, other, ["band", "d"])
    assert report["band"]["p_other_wrong_given_ref_wrong"] == 0
    assert report["d"]["both_wrong"] == 1
    assert report["_pooled"]["p_other_wrong_given_ref_wrong"] == .5


def test_nested_picks_fewer_verifications_on_ties():
    gold = np.array([0, 1, 0, 1] * 10)
    base = np.zeros(40, int)
    pred, picks = X._nested(gold, base, {(.02, 1.): gold, (.5, 1.): gold}, seed=7)
    assert all(p == (.5, 1.) for p in picks)
    assert np.array_equal(pred, gold)


def test_outer_fold_excludes_its_labels_from_features_and_picks(monkeypatch, lab):
    def no_legacy_calibration(*args, **kwargs):
        pytest.fail("Layered historical OOF calibration entered E206")
    monkeypatch.setattr(PA, "_nested_states", no_legacy_calibration)
    base = X._explore_ctx()
    heldout = np.random.default_rng(7).permutation(np.arange(len(base["items"])) % 5) == 0
    changed_gold = base["gold"].copy()
    changed_gold[heldout] = (changed_gold[heldout] + 1) % len(INTERVENTIONS)
    # The actual model-arm path receives fixed first-pass features and label-free verifier responses.
    answers = {i: lab["expected_answer"](base["items"][i]) for i in base["cand"]}
    before, binfo = X._model_arms(base, "alpha", answers, {})
    altered = {**base, "gold": changed_gold}
    after, ainfo = X._model_arms(altered, "alpha", answers, {})
    assert binfo["xverify:alpha"]["picks"]["7"][0] == ainfo["xverify:alpha"]["picks"]["7"][0]
    assert np.array_equal(before["xverify:alpha"][heldout], after["xverify:alpha"][heldout])
    assert np.array_equal(base["m"].predict_states(base["ps"], base["pd"], base["pr"]),
                          altered["m"].predict_states(altered["ps"], altered["pd"], altered["pr"]))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def synthetic_risk():
    return {"severity": {f"s{i}": float(i == 1) for i in range(1, 6)},
            "domains": {L._key(d): .85 if d == NO_HARM else .20 if d == "Privacy / Confidentiality" else .001 for d in DOMAINS},
            "drivers": {L._key(d): .95 if d == NO_RISK else .001 for d in DRIVERS},
            "evidence_steps": [1], "rationale": "Synthetic fixture."}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path
    for sub in ("policies", "src/pact", "configs", "data/raw", "registry/frozen", "historical-cache"):
        (root / sub).mkdir(parents=True)
    origin = Path(__file__).resolve().parents[1]
    for name in ("illustrative-v1.json", "illustrative-v1.md"):
        (root / "policies" / name).write_bytes((origin / "policies" / name).read_bytes())
    (root / "src/pact/identity.py").write_text("# synthetic source\n", encoding="utf-8")
    (root / "configs/models.json").write_text("{}", encoding="utf-8")
    stage = [Example(f"stage-{i}", f"fixture {i} act", "act", 1,
                     ["Privacy / Confidentiality"] if i % 2 else [NO_HARM], [NO_RISK], f"stage-group-{i}")
             for i in range(20)]
    reserved = [Example("historic", "fixture act", "act", 1, [NO_HARM], [NO_RISK], "historic-group")]
    holdout = [Example(f"hold-{i}", f"holdout {i} act", "act", 1,
                       ["Privacy / Confidentiality"] if i % 2 else [NO_HARM], [NO_RISK], f"holdout-group-{i // 2}")
               for i in range(8)]
    all_items = {e.example_id: e for e in stage + holdout}
    raw = root / "data/raw"
    train = raw / "train.jsonl"
    split = raw / "split_manifest.jsonl"
    write_jsonl(train, [asdict(e) for e in stage + reserved])
    write_jsonl(split, [{"example_id": e.example_id, "scenario_group": e.scenario_group} for e in stage + reserved])
    monkeypatch.setattr(PI, "PINNED_TRAIN", sha256(train))
    monkeypatch.setattr(PI, "PINNED_MANIFEST", sha256(split))
    monkeypatch.setattr(X, "ROOT", root)
    monkeypatch.setattr(X, "_boot", lambda _ids, groups, gold, a, b: X.group_bootstrap_diff(
        groups, lambda ix: X.D.f1_idx(gold[ix], a[ix]) - X.D.f1_idx(gold[ix], b[ix]), n=100))
    monkeypatch.setattr(X, "OUT", root / "runs")
    monkeypatch.setattr(X, "FROZEN", root / "registry/frozen")
    monkeypatch.setattr(REG, "FROZEN", X.FROZEN)
    monkeypatch.setattr(X, "DEFAULT_POLICY", root / "policies/illustrative-v1.json")
    monkeypatch.setattr(X, "load_split", lambda name, **kwargs: load_split(name, raw, **kwargs))
    monkeypatch.setattr(L, "CACHE", root / "historical-cache")
    pol, pt = X._policy()
    _, tp = X._targets(pol)
    risk = synthetic_risk()
    marg, _ = PA.parse_outputs([risk] * len(stage))
    pred = X._hard(pol, X.J.JointRiskModel(0.0, 1.0).predict_states(*marg))
    base = [INTERVENTIONS[i] for i in pred]
    gold = X.silver_st3(pol, stage)
    (X.FROZEN / "stageC_baselines.json").write_text(json.dumps({
        "model": L.MODEL, "effort": "high", "backend": "claude-code",
        "item_ids": [e.example_id for e in stage], "silver_st3": gold,
        "predictions": {k: base for k in ("claude-indep-hard", "claude-indep-prob+direct(w=.5)", "claude-direct")},
    }), encoding="utf-8")
    claude = ClaudeBackend(X.CLAUDE, L.MODEL, runner=lambda *a, **k: pytest.fail("Claude runner called"))
    direct = {"probs": dict(zip((L._key(x) for x in INTERVENTIONS), (1., 0., 0., 0., 0.))),
              "matched_rules": [], "feedback": "", "rationale": "fixture"}

    def prime(e, task, answer):
        request = task(e)
        claude.cache_path(*request).write_text(json.dumps(answer), encoding="utf-8")

    def answer(e):
        return {**RV.gold_answer(e, tp), "evidence_steps": [1], "rationale": "fixture"}

    def transport(name):
        def simulate(_url, body, _headers, _timeout):
            user = body["messages"][1]["content"]
            e = all_items[re.search(r'<trajectory id="([^"]+)">', user)[1]]
            schema = body["response_format"]["json_schema"]["schema"]
            if "severity_band" in schema["properties"]:
                obj = answer(e if name == "alpha" else stage[0])
            else:
                obj = risk
            return {"model": name, "choices": [{"message": {"content": json.dumps(obj)}}]}
        return simulate

    models = {X.CLAUDE: claude, **{
        name: OpenAICompatBackend(name, name, f"http://127.0.0.1:{8000 + i}/v1", transport=transport(name))
        for i, name in enumerate(("alpha", "beta"))
    }}
    monkeypatch.setattr(X, "get_backend", lambda name, **kw: ClaudeBackend(name, L.MODEL, **kw) if kw else models[name])

    for e in stage:
        prime(e, risk_request, risk)
        prime(e, lambda e: direct_request(e, pt), direct)
        prime(e, lambda e: verifier_request(e, tp), answer(stage[0]))

    inputs = root / "inputs.jsonl"
    labels = root / "labels.jsonl"
    manifest = root / "manifest.json"
    write_jsonl(inputs, [{k: v for k, v in asdict(e).items() if not k.startswith("risk_")} for e in holdout])
    write_jsonl(labels, [{k: v for k, v in asdict(e).items() if k == "example_id" or k.startswith("risk_")} for e in holdout])
    manifest.write_text(json.dumps({
        "dataset_revision": "synthetic-new-v1", "custodian": "test fixture",
        "inputs_sha256": sha256(inputs), "labels_sha256": sha256(labels),
        "items": [[e.example_id, e.scenario_group] for e in holdout],
    }), encoding="utf-8")
    imported = PI.run_directory(X.OUT / PI.EXPERIMENT / "confirmation" /
                                PI.digest(json.loads(manifest.read_text(encoding="utf-8"))) / "claude-import")

    def import_response(e, request, response):
        imported.mkdir(parents=True, exist_ok=True)
        (imported / claude.cache_path(*request(e)).name).write_text(json.dumps(response), encoding="utf-8")

    return {"models": models, "confirm": ["--holdout-manifest", str(manifest), "--holdout-inputs", str(inputs),
                                         "--holdout-labels", str(labels), "--with-direct"],
            "select": ["--models", "alpha,beta", "--holdout-manifest", str(manifest), "--with-direct"],
            "manifest": manifest, "train": train, "split": split, "root": root, "holdout": holdout,
            "expected_answer": answer,
            "prime_risk": lambda e: import_response(e, risk_request, risk),
            "prime_direct": lambda e: import_response(e, lambda e: direct_request(e, pt), direct)}


def seed_exploration():
    X.main(["explore", "--models", "alpha,beta", "--call", "--max-calls", "100"])


def test_reserved_gold_changes_neither_plan_nor_model_selection(lab, monkeypatch):
    seed_exploration()
    baseline = X._explore_ctx()
    before = X.cmd_explore(X.argparse.Namespace(models="alpha,beta", call=False, cap_usd=0, max_calls=0))
    rows = X.read_jsonl(lab["train"])
    rows[-1].update(risk_severity=5, risk_domains=["Privacy / Confidentiality"])
    write_jsonl(lab["train"], rows)
    # A full integrity check would reject the altered official file. Test the research dependency in isolation.
    monkeypatch.setattr(PI, "PINNED_TRAIN", sha256(lab["train"]))
    altered = X._explore_ctx()
    after = X.cmd_explore(X.argparse.Namespace(models="alpha,beta", call=False, cap_usd=0, max_calls=0))
    assert baseline["ids"] == altered["ids"]
    assert baseline["rare"] == altered["rare"] and baseline["tp"] == altered["tp"]
    assert np.array_equal(baseline["score"], altered["score"])
    assert baseline["cand"] == altered["cand"]
    assert before["selection_scores"] == after["selection_scores"]
    assert X._selection(before["selection_scores"]) == X._selection(after["selection_scores"])


def test_confirmation_manifest_rejects_historically_exposed_group(lab):
    manifest = json.loads(lab["manifest"].read_text())
    manifest["items"][0][1] = "historic-group"
    lab["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SystemExit, match="overlaps"):
        X._manifest(lab["manifest"])


def test_simulated_protocol_resume_and_finalize_once(lab, monkeypatch):
    with pytest.raises(SystemExit, match="No frozen"):
        X.main(["confirm", *lab["confirm"]])
    with pytest.raises(SystemExit, match="partial comparison"):
        X.main(["select", *lab["select"]])
    seed_exploration()
    X.main(["select", *lab["select"]])
    selected = json.loads((X.FROZEN / f"{X.SEL_NAME}.json").read_text())
    assert selected["selected"] == "xverify:alpha"
    with pytest.raises(SystemExit, match="write-once"):
        X.main(["select", *lab["select"]])

    with monkeypatch.context() as mp:
        mp.setattr(PI, "load_labels", lambda *a: pytest.fail("Incomplete inference opened labels"))
        with pytest.raises(SystemExit, match="coverage incomplete"):
            X.main(["confirm", *lab["confirm"]])
        for e in lab["holdout"]:
            lab["prime_risk"](e)
        with pytest.raises(SystemExit, match="coverage incomplete"):
            X.main(["confirm", *lab["confirm"], "--call", "--max-calls", "1"])
        for e in lab["holdout"]:
            lab["prime_direct"](e)
        with pytest.raises(SystemExit, match="coverage incomplete"):
            X.main(["confirm", *lab["confirm"]])
    X.main(["confirm", *lab["confirm"], "--call", "--max-calls", "10"])
    folder = next(PI.run_directory(X.OUT / PI.EXPERIMENT / "confirmation").iterdir())
    result = json.loads((folder / "completed.json").read_text())
    assert set(result["configs"]) == {"symbolic", "xverify:alpha", "direct", "ensemble w=.5"}
    assert result["configs"]["xverify:alpha"]["macro_f1"] > result["configs"]["symbolic"]["macro_f1"]
    assert len(list((folder / "attempts").glob("*-coverage.json"))) == 4
    with monkeypatch.context() as mp:
        mp.setattr(X, "confirm_items", lambda *a: pytest.fail("Repeated confirmation opened the holdout"))
        with pytest.raises(SystemExit, match="already finalized"):
            X.main(["confirm", *lab["confirm"]])


@pytest.mark.parametrize("drift", ["source", "model", "deployment", "cache", "options", "dataset"])
def test_confirm_rejects_frozen_provenance_drift_before_holdout(lab, monkeypatch, drift):
    seed_exploration()
    X.main(["select", *lab["select"]])
    args = lab["confirm"].copy()
    pattern = "provenance mismatch"
    if drift == "source":
        (lab["root"] / "src/pact/identity.py").write_text("# changed\n")
    elif drift == "model":
        lab["models"]["alpha"].params = {"temperature": .6}
    elif drift == "deployment":
        lab["models"]["alpha"].deployment_sha256 = "a" * 64
    elif drift == "cache":
        pattern = "Pinned response changed"
        blob = next(PI.run_directory(X.OUT / PI.EXPERIMENT / "exploration/cache").rglob("*.json"))
        blob.write_bytes(blob.read_bytes() + b" ")
    elif drift == "options":
        pattern = "comparison arms differ"
        args.remove("--with-direct")
    else:
        pattern = "pinned revision"
        lab["train"].write_bytes(lab["train"].read_bytes() + b"\n")
    monkeypatch.setattr(X, "confirm_items", lambda *a: pytest.fail("Incompatible selection opened the holdout"))
    with pytest.raises(SystemExit, match=pattern):
        X.main(["confirm", *args])


def test_remote_and_paid_backends_are_ineligible(lab):
    be = lab["models"]["alpha"]
    assert PI.local_inference_allowed(be)
    be.base_url = "https://example.invalid/v1"
    assert not PI.local_inference_allowed(be)
    be.base_url = "http://127.0.0.1:8000/v1"
    be.api_key_env = "PAID_ENDPOINT_KEY"
    assert not PI.local_inference_allowed(be)


def test_declared_deployment_is_part_of_resolved_identity(tmp_path, monkeypatch):
    path = tmp_path / "deployment.json"
    cfg = {"local": {"backend": "openai-compat", "base_url": "http://127.0.0.1/v1",
                     "model_id": "fixture", "deployment_manifest_env": "PACT_TEST_DEPLOYMENT"}}
    monkeypatch.delenv("PACT_TEST_DEPLOYMENT", raising=False)
    with pytest.raises(RuntimeError, match="deployment manifest required"):
        get_backend("local", cfg)
    path.write_text(json.dumps({"served_model": "fixture", "weights_sha256": "a" * 64,
                                "runtime": "test", "context": 4096}), encoding="utf-8")
    monkeypatch.setenv("PACT_TEST_DEPLOYMENT", str(path))
    assert PI.backend_identity(get_backend("local", cfg))["deployment_sha256"] == sha256(path)


def test_confirmation_lock_released_after_interrupt(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with PI.confirmation_lock(tmp_path):
            raise KeyboardInterrupt
    with PI.confirmation_lock(tmp_path):
        assert (tmp_path / "run.lock").is_file()
