"""E120 combination rule: no dataset, no cache, no model calls."""
from pact.newexamples_e120 import judge_plus


def test_judge_decides_only_where_the_two_prompts_differ():
    d, r = frozenset({"d"}), frozenset({"r"})
    c, x = [(1, d, r)], [(2, d, r)]
    all4, judged = [(3, frozenset({"new"}), r)], [(2, d, r)]
    assert judge_plus(all4, c, x, judged) == [(2, frozenset({"new"}), r)]
    assert judge_plus(all4, c, c, c) == all4
