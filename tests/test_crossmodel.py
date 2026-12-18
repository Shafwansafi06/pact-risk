"""E007 cross-model harness: predicate statistics, selection freeze and protocol guards (no network)."""
import json
import re

import numpy as np
import pytest

from pact import crossmodel as X
from pact import rare_verifier as RV
from pact.backends import OpenAICompatBackend
from pact.data import load_split
from pact.pilot import STAGES, sample_items


def test_predicate_report_counts_and_correlation():
    gold = np.array([[0, 1], [1, 0], [2, 1], [0, 0]])
    ref = np.array([[0, 1], [0, 0], [1, 1], [0, 1]])     # wrong on rows 1,2 (col0) and row 3 (col1)
    oth = np.array([[0, 1], [1, 0], [1, 1], [0, 1]])     # fixes row 1, shares rows 2 and 3
    r = X.predicate_report(gold, ref, oth, ["band", "d"])
    assert r["band"]["disagree"] == 1 and r["band"]["other_right_when_disagree"] == 1
    assert r["band"]["p_other_wrong_given_ref_wrong"] == 0.5 and r["band"]["both_wrong"] == 1
    assert r["d"]["both_wrong"] == 1 and r["d"]["disagree"] == 0
    assert np.isclose(r["_pooled"]["acc_ref"], 5 / 8) and np.isclose(r["_pooled"]["acc_other"], 6 / 8)


def test_confirmation_items_never_share_groups_with_exploration():
    expl = {e.scenario_group for e in sample_items(STAGES["C"])}
    conf = X.confirm_items()
    assert conf and not ({e.scenario_group for e in conf} & expl)
    assert len({e.scenario_group for e in conf}) == 152 and len(conf) == 370
    assert all(e.split == "train" for e in conf) if hasattr(conf[0], "split") else True


def test_confirm_refuses_without_frozen_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "FROZEN", tmp_path)
    with pytest.raises(SystemExit, match="no frozen E007 selection"):
        X.main(["confirm"])


def test_nested_picks_fewer_verifications_on_ties():
    gold = np.array([0, 1, 0, 1] * 10)
    base = np.zeros(40, int)
    perfect = gold.copy()
    out, picks = X._nested(gold, base, {(0.02, 1.0): perfect, (0.5, 1.0): perfect}, seed=7)
    assert all(p == (0.5, 1.0) for p in picks) and (out == gold).all()


def _have_stage_c_cache():
    try:
        X._explore_ctx()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _have_stage_c_cache(), reason="needs the local Stage C Claude cache")
def test_oracle_verifier_model_is_selected_and_frozen(tmp_path, monkeypatch):
    """A fake model that answers predicate questions perfectly must win the preregistered selection."""
    gold = {e.example_id: e for e in load_split("train")}

    def transport(url, body, headers, timeout):
        user = body["messages"][1]["content"]
        e = gold[re.search(r'<trajectory id="([^"]+)"', user).group(1)]
        sch = body["response_format"]["json_schema"]["schema"]
        if "severity_band" in sch["properties"]:
            tp = X._explore_ctx()["tp"]
            ans = {**RV.gold_answer(e, tp), "evidence_steps": [1], "rationale": "r"}
        else:
            raise AssertionError("risk task not expected in this test")
        return {"choices": [{"message": {"content": json.dumps(ans)}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    fake = OpenAICompatBackend("oracle-model", "oracle-1", "http://fake/v1", None, transport=transport, cache_dir=tmp_path)
    real_get = X.get_backend
    monkeypatch.setattr(X, "get_backend", lambda n: fake if n == "oracle-model" else real_get(n))
    monkeypatch.setattr(X, "FROZEN", tmp_path / "frozen")
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "task_risk", lambda b, e: (_ for _ in ()).throw(RuntimeError("skip")))
    args = type("A", (), {"models": "oracle-model", "call": True, "max_calls": 500, "cap_usd": 1.0})()
    X.cmd_explore(args, select=True)
    sel = json.loads((tmp_path / "frozen" / "E007_selection.json").read_text())
    assert sel["selected"] == "xverify:oracle-model" and sel["theta_alpha"]
    assert sel["selection_scores"]["xverify:oracle-model"]["score"] > sel["selection_scores"]["symbolic"]["score"] + 0.05
    with pytest.raises(SystemExit, match="write-once"):
        X.cmd_explore(type("A", (), {"models": "oracle-model", "call": False, "max_calls": 0, "cap_usd": 0})(), select=True)
