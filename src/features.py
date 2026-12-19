"""Tạo đặc trưng cho bài toán: dự báo tỉ lệ trụ bận của mỗi khu, trước `horizon` giờ.

Ví dụ horizon = 24: lúc 8 giờ sáng hôm nay, dự báo cho 8 giờ sáng mai.
Quy tắc vàng chống rò rỉ dữ liệu (leakage): đặc trưng cho giờ t chỉ được dùng dữ liệu
đến giờ t - horizon (thời điểm ra dự báo). Mọi phép `shift` dưới đây đều >= horizon.
Test `test_features_do_not_use_the_future` kiểm tra đúng điều này.

Cách làm: tính trên bảng RỘNG (giờ x khu), vì `shift(k)` trên bảng rộng cho ngay giá trị
k giờ trước của mọi khu cùng lúc; xong mới duỗi ra bảng dài để train một model chung.
"""

import math

import numpy as np
import pandas as pd

from src.data import UrbanEV, melt_wide, to_long

# Ngày lễ ở Trung Quốc trong giai đoạn dữ liệu (biết trước được, nên dùng làm đặc trưng không bị rò rỉ)
HOLIDAYS = pd.to_datetime([
    "2022-09-10", "2022-09-11", "2022-09-12",                       # Trung thu
    *pd.date_range("2022-10-01", "2022-10-07").strftime("%Y-%m-%d"),  # Quốc khánh
    "2022-12-31", "2023-01-01", "2023-01-02",                       # Tết dương lịch
    *pd.date_range("2023-01-21", "2023-01-27").strftime("%Y-%m-%d"),  # Tết Nguyên đán
])

CALENDAR_FEATURES = ["hour", "day_of_week", "is_weekend", "is_holiday"]


def lag_hours(horizon: int) -> list[int]:
    """Các độ trễ dùng làm đặc trưng: giá trị lúc ra dự báo, cùng giờ hôm qua, hôm kia, tuần trước."""
    candidates = {horizon, 24, 48, 168}
    return sorted(lag for lag in candidates if lag >= horizon)


def price_lag(horizon: int) -> int:
    """Giá cùng giờ của ngày gần nhất đã biết lúc ra dự báo (bội số của 24, không nhỏ hơn horizon)."""
    return 24 * math.ceil(horizon / 24)


def feature_columns(horizon: int) -> list[str]:
    lags = [f"rate_lag_{lag}h" for lag in lag_hours(horizon)]
    return lags + [
        "rate_mean_last_24h",
        "rate_same_hour_mean_7d",
        "neighbor_rate_now",
        "city_rate_now",
        "e_price_last_day",
        "s_price_last_day",
        "capacity",
    ] + CALENDAR_FEATURES


def neighbor_mean(rate: pd.DataFrame, adjacency: pd.DataFrame) -> pd.DataFrame:
    """Tỉ lệ bận trung bình của các khu sát bên (khu không có hàng xóm -> NaN).

    Nhân ma trận: mỗi khu cộng tỉ lệ của các khu kề, rồi chia cho số khu kề.
    """
    weights = adjacency.loc[rate.columns, rate.columns].to_numpy(dtype=float)
    n_neighbors = weights.sum(axis=1)
    totals = rate.to_numpy() @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(n_neighbors > 0, totals / n_neighbors, np.nan)
    return pd.DataFrame(means, index=rate.index, columns=rate.columns)


def wide_features(data: UrbanEV, horizon: int) -> dict[str, pd.DataFrame]:
    """Các đặc trưng thay đổi theo giờ và theo khu, ở dạng bảng rộng."""
    rate = data.busy / data.capacity
    features = {}

    for lag in lag_hours(horizon):
        features[f"rate_lag_{lag}h"] = rate.shift(lag)

    features["rate_mean_last_24h"] = rate.shift(horizon).rolling(24).mean()

    # Trung bình cùng giờ của 7 ngày gần nhất đã biết (bỏ những ngày chưa biết lúc ra dự báo)
    days = [k for k in range(1, 8) if 24 * k >= horizon]
    features["rate_same_hour_mean_7d"] = sum(rate.shift(24 * k) for k in days) / len(days)

    features["neighbor_rate_now"] = neighbor_mean(rate, data.adjacency).shift(horizon)

    city = rate.mean(axis=1).shift(horizon)
    features["city_rate_now"] = pd.DataFrame({zone: city for zone in rate.columns})

    lag = price_lag(horizon)
    features["e_price_last_day"] = data.e_price.shift(lag)
    features["s_price_last_day"] = data.s_price.shift(lag)
    return features


def add_calendar_features(table: pd.DataFrame) -> pd.DataFrame:
    """Giờ, thứ, cuối tuần, ngày lễ của giờ CẦN DỰ BÁO (đều biết trước, không rò rỉ)."""
    time = pd.to_datetime(table["time"])
    table["hour"] = time.dt.hour
    table["day_of_week"] = time.dt.dayofweek
    table["is_weekend"] = (time.dt.dayofweek >= 5).astype(int)
    table["is_holiday"] = time.dt.normalize().isin(HOLIDAYS).astype(int)
    return table


def build_features(data: UrbanEV, horizon: int = 24) -> pd.DataFrame:
    """Bảng dài đầy đủ: (giờ, khu), mục tiêu `rate`, và các đặc trưng.

    Bỏ các giờ đầu chưa đủ 1 tuần lịch sử (đặc trưng trễ 168 giờ còn trống).
    """
    if horizon < 1:
        raise ValueError("horizon phải >= 1 giờ")
    table = to_long(data)
    for name, wide in wide_features(data, horizon).items():
        table[name] = melt_wide(wide)
    table = add_calendar_features(table)

    first_usable = data.busy.index[0] + pd.Timedelta(hours=168 + horizon)
    return table[table["time"] >= first_usable].reset_index(drop=True)
