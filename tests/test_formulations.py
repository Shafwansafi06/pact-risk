from pact.compiler_eval import testset as build_testset
from pact.formulations import formulations


def test_formulations_and_compiler_testset_build():
    f = formulations()  # asserts F4 is equivalent to the base policy
    assert len(set(f.values())) == 5
    items = build_testset()
    assert len(items) == 25 and sum(r["reference"] is None for r in items) == 5
