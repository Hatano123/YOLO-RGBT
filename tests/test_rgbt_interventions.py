from experiments.eval_rgbt_interventions import ThermalInterventionValidator, derangement


def test_derangement_is_reproducible_and_has_no_fixed_points():
    first = derangement(20, 42)
    assert first == derangement(20, 42)
    assert sorted(first) == list(range(20))
    assert all(i != value for i, value in enumerate(first))


def test_derangement_handles_small_datasets():
    assert derangement(0, 1) == []
    assert derangement(1, 1) == [0]


def test_period_prefers_night_token():
    classify = ThermalInterventionValidator._period
    assert classify("/dataset/day/images/1.jpg", ("day",), ("night",)) == "day"
    assert classify("/dataset/night/images/1.jpg", ("day",), ("night",)) == "night"
    assert classify("/dataset/images/1.jpg", ("day",), ("night",)) == "unknown"
