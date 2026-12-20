import numpy as np
import pandas as pd
import pytest

from src.alerts import (
    DAILY_FEATURES,
    alert_scores,
    compare_alerts,
    daily_table,
    top_k_metrics,
    train_alert_model,
)
from src.foundation import context_windows, rolling_forecast
from src.placement import (
    allocate_greedy,
    allocate_proportional,
    compare_plans,
    tight_hours_curve,
    total_tight_hours,
)
from src.quality import stuck_full_mask

# ---------- cảnh báo ----------


def make_scored():
    """2 ngày x 3 khu, tính tay được: mỗi ngày cảnh báo 1 khu có điểm cao nhất."""
    return pd.DataFrame({
        "day": pd.to_datetime(["2023-01-01"] * 3 + ["2023-01-02"] * 3),
        "zone": ["a", "b", "c"] * 2,
        "is_tight": [1, 0, 1, 0, 0, 1],
        "Model phân loại theo ngày": [0.9, 0.5, 0.1, 0.8, 0.2, 0.7],
        "Hôm qua: tỉ lệ bận cao nhất": [0.1, 0.9, 0.2, 0.3, 0.2, 0.95],
    })


def test_top_k_metrics_on_hand_computed_example():
    scored = make_scored()
    model = top_k_metrics(scored, "Model phân loại theo ngày", k=1)        # chọn a (đúng), a (sai)
    assert model["Precision"] == pytest.approx(0.5)
    assert model["Recall"] == pytest.approx(1 / 3)
    simple = top_k_metrics(scored, "Hôm qua: tỉ lệ bận cao nhất", k=1)     # chọn b (sai), c (đúng)
    assert simple["Precision"] == pytest.approx(0.5)


def test_compare_alerts_has_one_row_per_available_score():
    table = compare_alerts(make_scored(), k_values=(1, 2))
    assert list(table.index) == ["Hôm qua: tỉ lệ bận cao nhất", "Model phân loại theo ngày"]
    assert table.loc["Model phân loại theo ngày", "Recall (k=2)"] == pytest.approx(2 / 3)


def test_daily_table_does_not_use_today_or_the_future(fake_data):
    """Đổi dữ liệu từ ngày D trở đi: đặc trưng của ngày D không được đổi."""
    stuck = stuck_full_mask(fake_data.busy, fake_data.capacity)
    table = daily_table(fake_data, stuck)
    day = table["day"].iloc[len(table) // 2]

    changed = copy_data(fake_data)
    changed.busy.loc[changed.busy.index >= day] = 0
    after = daily_table(changed, stuck_full_mask(changed.busy, changed.capacity))

    columns = [c for c in DAILY_FEATURES if c not in ("day_of_week", "is_holiday")]
    before_rows = table[table["day"] == day][columns].reset_index(drop=True)
    after_rows = after[after["day"] == day][columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_rows, after_rows)


def test_alert_model_scores_every_test_day(fake_data):
    stuck = stuck_full_mask(fake_data.busy, fake_data.capacity)
    table = daily_table(fake_data, stuck)
    assert table["is_tight"].sum() > 0                    # dữ liệu giả có khu hay đầy
    scored = alert_scores(table, ["2022-12"])
    assert scored["day"].dt.strftime("%Y-%m").eq("2022-12").all()
    assert scored["Model phân loại theo ngày"].between(0, 1).all()


def test_alert_model_rejects_single_class():
    table = pd.DataFrame({name: [0.0, 1.0] for name in DAILY_FEATURES})
    table["is_tight"], table["stuck_today"] = [0, 0], [False, False]
    with pytest.raises(ValueError, match="một loại"):
        train_alert_model(table)


def copy_data(data):
    from src.data import UrbanEV

    return UrbanEV(busy=data.busy.copy(), e_price=data.e_price.copy(), s_price=data.s_price.copy(),
                   capacity=data.capacity.copy(), adjacency=data.adjacency.copy())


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
    cleaned = table.loc["Theo lịch sử 4 tuần (đã lọc trạm hỏng)"]
    naive = table.loc["Theo lịch sử 4 tuần (chưa lọc trạm hỏng)"]
    assert cleaned["Giảm được (lạc quan)"] == 1.0 and naive["Giảm được (lạc quan)"] == 0.0
    assert cleaned["Trụ đặt đúng chỗ"] == 1.0 and naive["Trụ đặt đúng chỗ"] == 0.0
    assert naive["Trụ vào khu nghi hỏng"] == 2 and cleaned["Trụ vào khu nghi hỏng"] == 0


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
