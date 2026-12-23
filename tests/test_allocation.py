import pytest

from allocation import allocate, expected_overlap, modulate_pacing, overflow_keep


def test_overflow_keep_drops_lowest_weight_until_floor_fits():
    keep = overflow_keep([1.0, 0.1, 0.9, 0.2], desired_total=3.0, floor=1.5)
    assert keep == [0, 2]


def test_allocate_lands_exactly_on_target_with_hard_cuts():
    alloc, ceilings, overlap = allocate([1, 1, 2], [10, 10, 10], 12.0, [0.0, 0.0], 2.0)
    assert overlap == 0.0
    assert sum(alloc) == pytest.approx(12.0, abs=0.01)
    assert alloc[2] > alloc[0]


def test_transitions_add_overlap_to_the_budget_but_cuts_do_not():
    allocs = [4.0, 4.0, 4.0]
    assert expected_overlap(allocs, [0.0, 0.0]) == 0.0
    assert expected_overlap(allocs, [0.5, 0.0]) == pytest.approx(0.5)


def test_footage_limited_allocation_never_exceeds_source():
    alloc, _, _ = allocate([1, 1], [2.0, 2.0], 30.0, [0.0], 1.0)
    assert all(a <= 2.0 + 1e-6 for a in alloc)


def test_modulate_pacing_preserves_total():
    alloc = [3.0, 3.0, 3.0, 3.0]
    out = modulate_pacing(alloc, [6.0] * 4, [0.8, 1.2, 0.8, 1.2])
    assert sum(out) == pytest.approx(12.0, abs=0.02)
    assert out[1] > out[0]
