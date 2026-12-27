"""E118 selection on synthetic states."""
import numpy as np

from pact import components_e118 as C


def test_crossfit_takes_each_component_from_its_best_source_and_ignores_held_out_labels():
    n = 60
    gold = [(i % 5 + 1, frozenset({"a" if i % 2 else "b"}), frozenset({"r"})) for i in range(n)]
    bad = lambda s: (s[0] % 5 + 1, frozenset({"z"}), frozenset({"z"}))
    src = {"sev": [(g[0], *bad(g)[1:]) for g in gold], "sets": [(bad(g)[0], *g[1:]) for g in gold]}
    groups = np.array([f"g{i // 3}" for i in range(n)])
    out, picks = C.crossfit(src, gold, groups, 0)
    assert out == gold and picks[0] == {"sev": 5} and picks[1] == picks[2] == {"sets": 5}
    # changing one group's labels cannot change that group's own source choice
    g2 = [bad(g) if groups[i] == "g0" else g for i, g in enumerate(gold)]
    assert C.crossfit(src, g2, groups, 0)[0][:3] == out[:3]
