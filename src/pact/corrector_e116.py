"""E116: fine-tune Nemotron Decision to CORRECT the first-pass estimates instead of starting from nothing.

E113 trains on the trajectory alone. Here the same model, trainer, folds and hyperparameters are used, and the only
change is that the input also contains the probabilities Claude (and GPT, if given) already assigned. The model can
then learn this benchmark's labelling habits, such as when annotators add a second domain, as corrections to a
strong starting point. The logistic calibrators saw those probabilities but not the text; E113 sees the text but not
the probabilities.

Only zero-shot estimates go in. X is left out on purpose: its prompts contain labelled training items, so it would
carry held-out labels into training. Targets are risk labels only: no policy, no intervention.

  python -m pact.corrector_e116 export --gpt GPT_568.json --out e116_data.jsonl
  python -m pact.corrector_e116 freeze --gpt GPT_568.json
  # GPU machine, unchanged E113 trainer:
  #   for k in 0 1 2 3 4; do python -u e113_train.py MODEL REVISION e116_data.jsonl e116_out --fold $k; done
  python -m pact.corrector_e116 analyse e116_out --gpt GPT_568.json [--ft e113_out]
"""
from __future__ import annotations

import argparse
import json

from . import boundary as B
from . import evalkit as K
from . import nemotron_e112 as N
from .data import ROOT, load_split
from .labels import DOMAINS, DRIVERS
from .policy_compiler import sha
from .thresholds_e111 import folds

NAME = "E116-corrector"
NOTE = ("First-pass estimates from other models follow. They are often right but have systematic errors, such as a "
        "missing second harm domain or a severity one level off. Correct them using the trajectory.")


def pct(p):
    return f"{100 * float(p):.0f}%"


def assessment(marg, i):
    ps, pd, pr = (m[i] for m in marg)
    return ("severity: " + ", ".join(f"{lv} {pct(p)}" for lv, p in zip(N.LEVELS, ps))
            + "\nharm domains: " + ", ".join(f"{d} {pct(p)}" for d, p in zip(DOMAINS, pd))
            + "\nrisk drivers: " + ", ".join(f"{r} {pct(p)}" for r, p in zip(DRIVERS, pr)))


def target(e):
    return ({"severity": e.risk_severity - 1} | {f"dom{j}": int(d in e.risk_domains) for j, d in enumerate(DOMAINS)}
            | {f"drv{j}": int(r in e.risk_drivers) for j, r in enumerate(DRIVERS)})


def rows(train, sources):
    """One record per item, in the format scripts/e113_train.py reads. `sources`: {name: marginals}."""
    out = []
    for i, (e, k) in enumerate(zip(train, folds([e.scenario_group for e in train], 0).tolist())):
        req = N.request(e)
        state = {**req["state"], "first_pass": NOTE + "".join(f"\n\nModel {chr(65 + n)}\n{assessment(m, i)}"
                                                              for n, m in enumerate(sources.values()))}
        out.append({"key": e.example_id, "fold": int(k), "group": e.scenario_group,
                    "request": {"state": state, "questions": req["questions"]}, "target": target(e)})
    return out


def sources(train, gpt):
    return {"Claude": K.claude(train)} | ({"GPT": K.gpt(gpt, train)} if gpt else {})


def record(data):
    return {"code": K.code_sha("evalkit", "corrector_e116"), "model": N.MODEL, "revision": N.REVISION,
            "trainer_sha256": sha((ROOT / "scripts/e113_train.py").read_text(encoding="utf-8")),
            "data_sha256": sha(json.dumps(data, sort_keys=True, ensure_ascii=False))}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.corrector_e116")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("export", "freeze", "analyse"):
        s = sub.add_parser(n)
        s.add_argument("--gpt")
        if n == "export":
            s.add_argument("--out", required=True)
        if n == "analyse":
            s.add_argument("preds")
            s.add_argument("--ft")
    a = ap.parse_args(argv)
    train = load_split("train")
    src = sources(train, a.gpt)
    data = rows(train, src)
    if a.cmd == "export":
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        return print(f"wrote {len(data)} records to {a.out} (contains gold labels: do not commit)")
    if a.cmd == "freeze":
        return K.freeze(NAME, record(data), __doc__)
    K.check_freeze(NAME, record(data))
    cr = K.finetuned(a.preds, train)
    marg = {"Claude": src["Claude"], "corrector": cr, "avg:Claude+corrector": K.average(src["Claude"], cr)}
    if a.ft:  # control: is seeing the first pass better than averaging with a model that did not see it?
        ft = K.finetuned(a.ft, train)
        marg |= {"FT (E113)": ft, "avg:Claude+FT": K.average(src["Claude"], ft)}
    pols = K.policy_sets(train)
    arms = {k: B.decode(m) for k, m in marg.items()}
    K.check_saved(train, K.label(pols["base"][0], arms["Claude"]))
    S = K.Scorer(train, pols)
    res, _ = S.compare(arms, "Claude")
    K.show(res, "Claude")
    for k, r in res.items():
        print(f"{k:24s} severity acc {r['severity_acc']:.3f}  domain J {r['domain_jaccard']:.3f}  driver J {r['driver_jaccard']:.3f}  "
              + "  ".join(f"{c.split()[0]} {v:.2f}" for c, v in r["per_class_f1"].items()))
    K.save("corrector_e116", {"experiment": NAME, "n": len(train), "scores": res})


if __name__ == "__main__":
    main()
