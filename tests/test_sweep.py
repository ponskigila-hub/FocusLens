from focuslens.sweep import PLAN
from focuslens.train import EXPERIMENTS


def test_plan_covers_three_seeds_without_repeating_finished_runs():
    assert len(PLAN) == len(set(PLAN)) == 20
    assert all(e in EXPERIMENTS for e, _ in PLAN)
    assert not {("B0", 42), ("E1", 42), ("E2", 42), ("E3", 42)} & set(PLAN)


def test_ablations_change_one_thing_from_e2():
    for e in ("E3a", "E3b"):
        assert sum(EXPERIMENTS[e][k] != v for k, v in EXPERIMENTS["E2"].items()) == 1
