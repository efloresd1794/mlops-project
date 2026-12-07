from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from aircraft_pm.models.evaluate import regression_metrics


def test_median_dummy_predicts_training_median() -> None:
    y = np.array([1.0, 2.0, 100.0])
    model = DummyRegressor(strategy="median").fit(np.zeros((3, 1)), y)
    assert model.predict(np.zeros((3, 1))).tolist() == [2.0, 2.0, 2.0]


def test_metrics_match_hand_calculation() -> None:
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])
    m = regression_metrics(y, p)
    assert m["mae_cycles"] == pytest.approx((2 + 2 + 3) / 3)
    assert m["rmse_cycles"] == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert m["r2"] == pytest.approx(1 - 17 / 200)


def test_metrics_reject_non_finite() -> None:
    with pytest.raises(ValueError):
        regression_metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_nasa_score_penalises_late_predictions_more_than_early() -> None:
    from aircraft_pm.models.evaluate import nasa_score_mean

    truth = np.array([100.0, 100.0])
    early = nasa_score_mean(truth, truth - 10.0)  # under-predicted by 10
    late = nasa_score_mean(truth, truth + 10.0)  # over-predicted by 10
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late == pytest.approx(np.exp(10 / 10) - 1)
    assert late > early
    assert nasa_score_mean(truth, truth) == pytest.approx(0.0)
