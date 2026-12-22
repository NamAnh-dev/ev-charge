"""Test cho src/alerts_all_days.py."""

import pandas as pd

from src.alerts_all_days import full_for_any_reason


def test_full_for_any_reason_marks_only_days_reaching_the_threshold():
    hours = pd.date_range("2023-01-01", periods=48, freq="h", name="time")
    busy = pd.DataFrame({"a": [0] * 47 + [9], "b": [10] * 24 + [0] * 24}, index=hours)
    table = full_for_any_reason(busy, pd.Series({"a": 10, "b": 10})).set_index(["zone", "day"])["full_any"]
    day1, day2 = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02")
    assert table["a", day1] == 0 and table["a", day2] == 1     # đạt đúng 90% ở giờ cuối ngày 2
    assert table["b", day1] == 1 and table["b", day2] == 0     # đầy cả ngày 1 (nghi hỏng) vẫn được tính
