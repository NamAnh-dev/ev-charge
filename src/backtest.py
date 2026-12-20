"""Backtest theo thời gian: giả lập việc dùng model ngoài đời, từng tháng một.

Mỗi "fold" ứng với một tháng test (12/2022, 1/2023, 2/2023):
    train        mọi giờ TRƯỚC đoạn hiệu chỉnh      -> học model
    hiệu chỉnh   14 ngày ngay trước tháng test      -> học margin conformal
    test         cả tháng                           -> chỉ dùng để đo, model chưa từng thấy

    |---------- train ----------|-- hiệu chỉnh --|------ test (1 tháng) ------|

Vì sao không chia ngẫu nhiên? Chia ngẫu nhiên cho model "nhìn trộm" các giờ tương lai
(giờ 9 và giờ 11 cùng ngày rất giống nhau), kết quả đẹp hơn thực tế rất nhiều.

Trong tháng test, đặc trưng vẫn dùng dữ liệu thật đến lúc ra dự báo (dự báo cuốn chiếu:
mỗi ngày biết thêm dữ liệu hôm qua), nhưng model KHÔNG được train lại.
"""

from dataclasses import dataclass

import pandas as pd

from src.conformal import ConformalCalibrator
from src.model import baseline_predictions, predict_quantiles, train_quantile_models

CALIBRATION_DAYS = 14


@dataclass
class Fold:
    name: str                 # ví dụ "2023-01"
    calibration_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp    # không tính giờ này


def monthly_folds(
    times: pd.Series, n_test_months: int = 3, calibration_days: int = CALIBRATION_DAYS
) -> list[Fold]:
    """Tạo các fold, mỗi fold test một tháng (lấy n_test_months tháng cuối)."""
    times = pd.to_datetime(pd.Series(times))
    month_starts = sorted(times.dt.to_period("M").dt.to_timestamp().unique())
    if len(month_starts) < n_test_months + 1:
        raise ValueError("Dữ liệu quá ngắn so với số tháng test")

    last_hour = times.max() + pd.Timedelta(hours=1)
    folds = []
    for i in range(len(month_starts) - n_test_months, len(month_starts)):
        test_start = pd.Timestamp(month_starts[i])
        test_end = pd.Timestamp(month_starts[i + 1]) if i + 1 < len(month_starts) else last_hour
        folds.append(Fold(
            name=test_start.strftime("%Y-%m"),
            calibration_start=test_start - pd.Timedelta(days=calibration_days),
            test_start=test_start,
            test_end=test_end,
        ))
    return folds


def split_fold(table: pd.DataFrame, fold: Fold):
    """Chia bảng thành (train, hiệu chỉnh, test) theo thời gian."""
    time = table["time"]
    train = table[time < fold.calibration_start]
    calibration = table[(time >= fold.calibration_start) & (time < fold.test_start)]
    test = table[(time >= fold.test_start) & (time < fold.test_end)]
    return train, calibration, test


def run_fold(table: pd.DataFrame, fold: Fold, horizon: int, features: list[str], params=None):
    """Train trên train, hiệu chỉnh trên đoạn hiệu chỉnh, dự báo cả tháng test.

    Trả về (bảng dự báo của tháng test, các model đã train).
    Mọi cột dự báo là TỈ LỆ trụ bận (0 đến 1).
    """
    train, calibration, test = split_fold(table, fold)
    if train.empty or calibration.empty or test.empty:
        raise ValueError(f"Fold {fold.name} thiếu dữ liệu")

    models = train_quantile_models(train, features, params=params)
    calibration_pred = predict_quantiles(models, calibration, features)
    test_pred = predict_quantiles(models, test, features)

    result = test[["time", "zone", "capacity", "busy", "rate"]].copy()
    result["fold"] = fold.name
    for name, prediction in baseline_predictions(test, horizon).items():
        result[name] = prediction
    result[["q10", "q50", "q90"]] = test_pred[["q10", "q50", "q90"]]

    # Conformal: một margin chung, và một margin cho từng giờ trong ngày
    for suffix, groups_cal, groups_test in (
        ("cqr", None, None),
        ("cqr_hour", calibration["hour"], test["hour"]),
    ):
        calibrator = ConformalCalibrator(target_coverage=0.8).fit(
            calibration["rate"], calibration_pred["q10"], calibration_pred["q90"], groups_cal
        )
        lower, upper = calibrator.adjust(test_pred["q10"], test_pred["q90"], groups_test)
        result[f"q10_{suffix}"] = lower
        result[f"q90_{suffix}"] = upper
    return result, models
