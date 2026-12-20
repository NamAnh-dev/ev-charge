import numpy as np
import pandas as pd
import pytest

from src.backtest import monthly_folds, run_fold, split_fold
from src.conformal import ConformalCalibrator, conformal_margin, conformity_scores
from src.features import build_features, feature_columns
from src.metrics import coverage, mae, mean_width, pinball_loss, rmse, wape

FAST_PARAMS = {"n_estimators": 40, "num_leaves": 15, "min_child_samples": 20}


def test_point_metrics_on_small_example():
    actual, predicted = [10, 20, 30], [12, 18, 30]
    assert mae(actual, predicted) == pytest.approx(4 / 3)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(8 / 3))
    assert wape(actual, predicted) == pytest.approx(4 / 60)


def test_interval_metrics_on_small_example():
    actual = [1, 5, 10, 3]
    assert coverage(actual, [0, 0, 0, 4], [2, 6, 8, 9]) == pytest.approx(0.5)
    assert mean_width([0, 0], [2, 4]) == pytest.approx(3)


def test_pinball_loss_punishes_under_prediction_more_for_high_quantile():
    actual = [10]
    under, over = pinball_loss(actual, [8], 0.9), pinball_loss(actual, [12], 0.9)
    assert under == pytest.approx(1.8) and over == pytest.approx(0.2)


def test_conformity_scores_negative_inside_positive_outside():
    scores = conformity_scores([5, 12, 0], lower=[2, 2, 2], upper=[10, 10, 10])
    assert scores.tolist() == [-3, 2, 2]


def test_conformal_margin_reaches_target_coverage_on_calibration_data():
    rng = np.random.default_rng(0)
    actual = rng.normal(0, 1, 2000)
    lower, upper = np.full(2000, -0.5), np.full(2000, 0.5)          # khoảng quá hẹp, chỉ phủ ~38%
    margin = conformal_margin(conformity_scores(actual, lower, upper), 0.8)
    assert margin > 0
    assert coverage(actual, lower - margin, upper + margin) >= 0.8


def test_conformal_margin_shrinks_interval_that_is_too_wide():
    actual = np.linspace(-1, 1, 1000)
    margin = conformal_margin(conformity_scores(actual, np.full(1000, -5.0), np.full(1000, 5.0)), 0.8)
    assert margin < 0


def test_calibrator_learns_one_margin_per_group_and_clips_to_valid_rates():
    actual = np.array([0.5, 0.5, 0.9, 0.9])
    lower, upper = np.array([0.4, 0.4, 0.4, 0.4]), np.array([0.6, 0.6, 0.6, 0.6])
    calibrator = ConformalCalibrator(0.8).fit(actual, lower, upper, groups=[0, 0, 1, 1])
    assert calibrator.margins[0] < calibrator.margins[1]
    new_lower, new_upper = calibrator.adjust([0.0], [0.95], groups=[1])
    assert new_lower[0] == 0 and new_upper[0] == 1


def test_monthly_folds_cover_last_months_without_overlap():
    times = pd.date_range("2022-09-01", "2023-02-28 23:00", freq="h")
    folds = monthly_folds(times, n_test_months=3, calibration_days=14)
    assert [fold.name for fold in folds] == ["2022-12", "2023-01", "2023-02"]
    assert folds[0].calibration_start == pd.Timestamp("2022-11-17")
    assert folds[-1].test_end == pd.Timestamp("2023-03-01")


def test_split_fold_keeps_time_order(fake_data):
    table = build_features(fake_data, horizon=24)
    fold = monthly_folds(table["time"], n_test_months=1)[0]
    train, calibration, test = split_fold(table, fold)
    assert train["time"].max() < calibration["time"].min()
    assert calibration["time"].max() < test["time"].min()
    assert len(train) + len(calibration) + len(test) <= len(table)


@pytest.fixture(scope="module")
def fold_result(fake_data):
    table = build_features(fake_data, horizon=24)
    fold = monthly_folds(table["time"], n_test_months=1)[0]
    result, models = run_fold(table, fold, 24, feature_columns(24), params=FAST_PARAMS)
    return result, models


def test_run_fold_returns_ordered_quantiles_within_bounds(fold_result):
    result, _ = fold_result
    assert (result["q10"] <= result["q50"]).all() and (result["q50"] <= result["q90"]).all()
    for column in ["q10", "q50", "q90", "q10_cqr", "q90_cqr", "q10_cqr_hour", "q90_cqr_hour"]:
        assert result[column].between(0, 1).all()


def test_model_beats_baseline_on_synthetic_data(fold_result):
    """Dữ liệu giả có quy luật rõ, model phải thắng cách "cùng giờ tuần trước"."""
    result, _ = fold_result
    model_error = mae(result["rate"], result["q50"])
    baseline_error = mae(result["rate"], result["Cùng giờ tuần trước"])
    assert model_error < baseline_error


def test_conformal_interval_coverage_is_close_to_target(fold_result):
    result, _ = fold_result
    covered = coverage(result["rate"], result["q10_cqr"], result["q90_cqr"])
    assert 0.7 <= covered <= 0.9
