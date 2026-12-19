import numpy as np
import pandas as pd
import pytest

from src.alerts import alert_metrics, compare_alert_rules
from src.foundation import context_windows, rolling_forecast
from src.placement import (
    allocate_greedy,
    allocate_proportional,
    compare_plans,
    tight_hours_curve,
    total_tight_hours,
)

# ---------- cảnh báo ----------


def test_alert_metrics_counts_hits():
    is_tight = [True, True, False, False]
    alerted = [True, False, True, False]
    result = alert_metrics(is_tight, alerted, n_days=2)
    assert result["Precision"] == pytest.approx(0.5)
    assert result["Recall"] == pytest.approx(0.5)
    assert result["Cảnh báo / ngày"] == pytest.approx(1.0)


def test_compare_alert_rules_ignores_stuck_hours():
    times = pd.to_datetime(["2023-01-01 08:00", "2023-01-01 09:00", "2023-01-02 08:00"])
    predictions = pd.DataFrame({
        "time": times,
        "rate": [0.95, 1.0, 0.2],
        "stuck": [False, True, False],
        "Giữ nguyên lúc dự báo": [0.95, 1.0, 0.95],
        "Cùng giờ tuần trước": [0.1, 1.0, 0.1],
        "q50": [0.92, 1.0, 0.3],
        "q90": [0.97, 1.0, 0.5],
        "q90_cqr_hour": [0.97, 1.0, 0.5],
    })
    table = compare_alert_rules(predictions)
    # giờ "stuck" bị bỏ: còn 1 giờ căng thật, model P50 báo đúng 1/1
    assert table.loc["Model: P50 >= 90%", "Recall"] == 1.0
    assert table.loc["Model: P50 >= 90%", "Precision"] == 1.0
    assert table.loc["Lúc ra dự báo đang căng", "Precision"] == 0.5


# ---------- đặt trụ ----------


def test_tight_hours_curve_decreases_when_adding_piles():
    busy = np.array([10, 9, 8, 5, np.nan])                 # sức chứa 10 -> căng khi >= 9
    curve = tight_hours_curve(busy, capacity=10, max_extra=3)
    assert curve.tolist() == [2, 1, 0, 0]                  # +1 trụ: ngưỡng 9,9; +2 trụ: ngưỡng 10,8


def test_allocate_greedy_prefers_zone_with_more_tight_hours():
    busy = pd.DataFrame({"a": [10] * 5 + [2] * 5, "b": [10] + [2] * 9, "c": [1] * 10}, dtype=float)
    capacity = pd.Series({"a": 10, "b": 10, "c": 10})
    extra = allocate_greedy(busy, capacity, n_new=2)
    assert extra["a"] >= 1 and extra["c"] == 0
    assert extra.sum() == 2


def test_allocate_greedy_stops_when_nothing_is_tight():
    busy = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 1.0]})
    extra = allocate_greedy(busy, pd.Series({"a": 10, "b": 10}), n_new=5)
    assert extra.sum() == 0


def test_allocate_proportional_uses_all_piles():
    extra = allocate_proportional(pd.Series({"a": 10, "b": 30, "c": 60}), n_new=7)
    assert extra.sum() == 7
    assert extra["c"] >= extra["b"] >= extra["a"]


def test_total_tight_hours_ignores_missing_hours():
    busy = pd.DataFrame({"a": [10.0, np.nan, 10.0]})
    assert total_tight_hours(busy, pd.Series({"a": 10}), pd.Series({"a": 0})) == 2
    assert total_tight_hours(busy, pd.Series({"a": 10}), pd.Series({"a": 5})) == 0


def test_compare_plans_cleaning_avoids_wasting_piles_on_broken_zone():
    """Khu 'hong' đầy giả (trạm hỏng); khu 'dong' đông thật. Lọc trạm hỏng phải đặt trụ đúng chỗ."""
    hours = 48
    capacity = pd.Series({"hong": 10, "dong": 10})
    history = pd.DataFrame({"hong": [10.0] * hours, "dong": [10.0, 4.0] * (hours // 2)})
    stuck = pd.DataFrame({"hong": [True] * hours, "dong": [False] * hours})
    table, plans = compare_plans(history, stuck, history, stuck, capacity, n_new=2)
    assert plans["Theo lịch sử 4 tuần (chưa lọc trạm hỏng)"]["hong"] == 2
    assert plans["Theo lịch sử 4 tuần (đã lọc trạm hỏng)"]["dong"] == 2
    cleaned = table.loc["Theo lịch sử 4 tuần (đã lọc trạm hỏng)", "Giảm được"]
    naive = table.loc["Theo lịch sử 4 tuần (chưa lọc trạm hỏng)", "Giảm được"]
    assert cleaned == 1.0 and naive == 0.0


# ---------- model nền tảng (dùng model giả, không cần cài Chronos) ----------


def last_value_predictor(contexts: np.ndarray, prediction_length: int) -> np.ndarray:
    """Model giả: dự báo mọi bước bằng giá trị cuối cùng, P10/P50/P90 = cuối -0,1 / cuối / cuối +0,1."""
    last = contexts[:, 0, -1]
    steps = np.repeat(last[:, None], prediction_length, axis=1)
    return np.stack([steps - 0.1, steps, steps + 0.1], axis=2)


def test_context_windows_end_at_origin():
    times = pd.date_range("2023-01-01", periods=10, freq="h")
    rate = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) + 100}, index=times)
    windows = context_windows(rate, times[[5]], context_hours=3)
    assert windows.shape == (2, 1, 3)
    assert windows[0, 0].tolist() == [3, 4, 5] and windows[1, 0].tolist() == [103, 104, 105]


def test_context_windows_rejects_too_little_history():
    times = pd.date_range("2023-01-01", periods=10, freq="h")
    rate = pd.DataFrame({"a": np.arange(10.0)}, index=times)
    with pytest.raises(ValueError):
        context_windows(rate, times[[1]], context_hours=5)


def test_rolling_forecast_uses_only_history_up_to_origin():
    times = pd.date_range("2023-01-01", periods=24 * 10, freq="h")
    values = (np.arange(len(times)) % 24) / 24                    # tỉ lệ đổi theo giờ trong ngày
    rate = pd.DataFrame({"a": values, "b": values[::-1]}, index=times)
    start, end = times[24 * 8], times[24 * 9]
    forecast = rolling_forecast(last_value_predictor, rate, start, end, horizons=(1, 24), context_hours=48)

    assert set(forecast["horizon"]) == {1, 24}
    assert len(forecast) == 2 * 24 * 2                            # 2 horizon x 24 giờ x 2 khu
    row = forecast[(forecast["horizon"] == 24) & (forecast["zone"] == "a")].iloc[5]
    origin = row["time"] - pd.Timedelta(hours=24)
    assert row["q50"] == pytest.approx(rate.loc[origin, "a"])     # giá trị cuối cùng lúc ra dự báo
    assert (forecast["q10"] >= 0).all() and (forecast["q90"] <= 1).all()
