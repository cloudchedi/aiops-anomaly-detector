import pytest
from app.forecaster import hours_to_threshold
def test_stable_series_has_no_saturation():
    assert hours_to_threshold([50.0] * 30)["hours_to_threshold"] is None
def test_growing_series_predicts_time():
    result = hours_to_threshold([50 + 0.1 * i for i in range(60)], step_minutes=1)
    assert result["slope_per_hour"] == pytest.approx(6.0, rel=1e-3)
    assert result["hours_to_threshold"] == pytest.approx(5.68, abs=0.05)
def test_already_saturated_returns_zero():
    assert hours_to_threshold([95 + 0.1 * i for i in range(20)])["hours_to_threshold"] == 0.0
def test_too_few_points_raises():
    with pytest.raises(ValueError):
        hours_to_threshold([1, 2, 3])

