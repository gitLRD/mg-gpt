import pytest

from evals.seed_spread import classify


@pytest.mark.parametrize("x,lower_better,want", [
    (3.71, True, "inside"),    # between the reference runs
    (3.70, True, "inside"),    # on the edge counts as inside
    (3.60, True, "better"),    # lower than every reference, lower is better
    (3.90, True, "worse"),
    (3.20, False, "worse"),    # judge score: lower is worse
    (3.90, False, "better"),
])
def test_classify(x, lower_better, want):
    refs = [3.70, 3.713, 3.734] if lower_better else [3.0, 3.4, 3.5]
    if not lower_better and want == "worse":
        refs = [3.5, 3.6, 3.7]
    if not lower_better and want == "better":
        refs = [3.0, 3.4, 3.5]
    assert classify(x, refs, lower_better) == want


def test_tolerance_widens_inside():
    assert classify(3.72, [3.70, 3.71], True) == "worse"
    assert classify(3.72, [3.70, 3.71], True, tol=0.02) == "inside"
