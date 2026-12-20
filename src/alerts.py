"""Lớp quyết định 1 (vận hành): mỗi tối, dự báo khu nào NGÀY MAI sẽ có giờ "căng".

"Căng" = từ 90% trụ trở lên đang bận: tài xế đến dễ phải chờ hoặc đi trạm khác.
Người vận hành dùng cảnh báo để: báo tài xế qua app, điều xe sạc lưu động, giảm phí ở khu bên cạnh...
Họ chỉ xử lý được K khu mỗi ngày, nên câu hỏi là: **xếp hạng khu nào lên đầu?**

Bài học của project (xem README): model hồi quy dự báo số trụ theo giờ tốt hơn baseline về sai số
trung bình, nhưng KHÔNG tốt hơn các quy tắc đơn giản ở việc bắt sự kiện hiếm này.
Đặt lại đúng câu hỏi (theo ngày, phân loại có / không) và thêm đặc trưng "7 ngày qua căng bao nhiêu giờ"
thì model mới thắng rõ.

Các ngày khu nghi ngừng hoạt động (đầy 100% liên tục >= 24 giờ) hoặc dữ liệu "đứng yên" (nghi bị điền bù,
xem src/quality.py) bị bỏ khỏi train và đo: đó là việc của đội sửa chữa / đội dữ liệu,
không phải dự báo nhu cầu.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data import UrbanEV
from src.features import HOLIDAYS, neighbor_mean
from src.quality import FULL_RATE

DAILY_FEATURES = [
    "max_rate_yesterday",
    "mean_rate_yesterday",
    "tight_hours_yesterday",
    "tight_hours_last_7d",
    "tight_days_last_7d",
    "max_rate_last_7d",
    "tight_hours_same_day_last_week",
    "neighbor_max_yesterday",
    "city_mean_yesterday",
    "capacity",
    "day_of_week",
    "is_holiday",
]

CLASSIFIER_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}


def daily_table(
    data: UrbanEV, stuck: pd.DataFrame, frozen: pd.DataFrame | None = None, threshold: float = FULL_RATE
) -> pd.DataFrame:
    """Bảng (ngày, khu): đặc trưng tính đến HẾT HÔM QUA, mục tiêu = hôm nay có giờ căng không.

    Mọi đặc trưng theo ngày đều `shift(1)` trở lên: chỉ dùng dữ liệu của những ngày đã qua.
    """
    rate = data.busy / data.capacity
    tight = (rate >= threshold) & ~stuck              # giờ căng thật (không tính trạm hỏng)
    day = rate.index.normalize()

    max_rate = rate.groupby(day).max()
    tight_hours = tight.groupby(day).sum()
    wide = {
        "max_rate_yesterday": max_rate.shift(1),
        "mean_rate_yesterday": rate.groupby(day).mean().shift(1),
        "tight_hours_yesterday": tight_hours.shift(1),
        "tight_hours_last_7d": tight_hours.shift(1).rolling(7).sum(),
        "tight_days_last_7d": (tight_hours > 0).astype(int).shift(1).rolling(7).sum(),
        "max_rate_last_7d": max_rate.shift(1).rolling(7).max(),
        "tight_hours_same_day_last_week": tight_hours.shift(7),
        "neighbor_max_yesterday": neighbor_mean(rate, data.adjacency).groupby(day).max().shift(1),
        "is_tight": (tight_hours > 0).astype(int),
        "stuck_today": stuck.groupby(day).sum() > 0,
    }
    if frozen is not None:     # ngày có giờ dữ liệu đứng yên cũng bị bỏ khỏi train và đo
        wide["stuck_today"] = wide["stuck_today"] | (frozen.groupby(day).sum() > 0)
    city_mean = rate.groupby(day).mean().mean(axis=1).shift(1)

    parts = []
    for zone in data.zones:
        part = pd.DataFrame({name: table[zone] for name, table in wide.items()})
        part["city_mean_yesterday"] = city_mean
        part["capacity"] = int(data.capacity[zone])
        part["zone"] = zone
        parts.append(part)
    table = pd.concat(parts).rename_axis("day").reset_index()
    table["day_of_week"] = table["day"].dt.dayofweek
    table["is_holiday"] = table["day"].isin(HOLIDAYS).astype(int)
    return table.dropna(subset=DAILY_FEATURES).reset_index(drop=True)


def train_alert_model(train: pd.DataFrame) -> lgb.LGBMClassifier:
    """LightGBM phân loại: hôm nay khu này có giờ căng không (bỏ các ngày trạm hỏng)."""
    usable = train[~train["stuck_today"]]
    if usable["is_tight"].nunique() < 2:
        raise ValueError("Dữ liệu train chỉ có một loại ngày (toàn căng hoặc toàn không căng)")
    model = lgb.LGBMClassifier(**CLASSIFIER_PARAMS)
    model.fit(usable[DAILY_FEATURES], usable["is_tight"])
    return model


def top_k_metrics(table: pd.DataFrame, score: str, k: int) -> dict:
    """Mỗi ngày cảnh báo k khu có điểm cao nhất; precision, recall tính trên cả giai đoạn."""
    chosen = table.sort_values(score, ascending=False, kind="stable").groupby("day").head(k)
    total_tight = table["is_tight"].sum()
    return {
        "Precision": chosen["is_tight"].mean(),
        "Recall": chosen["is_tight"].sum() / total_tight if total_tight else np.nan,
    }


def alert_scores(daily: pd.DataFrame, months: list[str], hourly_predictions: pd.DataFrame | None = None):
    """Chấm điểm mọi (ngày, khu) của các tháng test bằng nhiều cách, model train lại cho từng tháng.

    Trả về bảng các ngày test (đã bỏ ngày trạm hỏng) với một cột điểm cho mỗi cách.
    """
    scored = []
    for month in months:
        start = pd.Timestamp(f"{month}-01")
        end = start + pd.offsets.MonthBegin(1)
        model = train_alert_model(daily[daily["day"] < start])
        test = daily[(daily["day"] >= start) & (daily["day"] < end) & ~daily["stuck_today"]].copy()
        test["Model phân loại theo ngày"] = model.predict_proba(test[DAILY_FEATURES])[:, 1]
        scored.append(test)
    result = pd.concat(scored, ignore_index=True)
    result["Hôm qua: tỉ lệ bận cao nhất"] = result["max_rate_yesterday"]
    # quy tắc đơn giản thứ hai; cộng thêm một phần rất nhỏ (< 1 giờ) chỉ để phá thế hoà giữa các khu
    result["7 ngày qua: số giờ căng"] = result["tight_hours_last_7d"] + result["max_rate_yesterday"] / 10

    if hourly_predictions is not None:     # điểm từ model hồi quy theo giờ: P90 cao nhất trong ngày
        hourly = hourly_predictions.assign(day=hourly_predictions["time"].dt.normalize())
        peak = hourly.groupby(["day", "zone"])["q90_cqr_hour"].max().rename("Model hồi quy: P90 cao nhất")
        result = result.merge(peak.reset_index(), on=["day", "zone"], how="left")
    return result


ALERT_SCORES = [
    "Hôm qua: tỉ lệ bận cao nhất",
    "7 ngày qua: số giờ căng",
    "Model hồi quy: P90 cao nhất",
    "Model phân loại theo ngày",
]


def compare_alerts(scored: pd.DataFrame, k_values=(5, 8, 12)) -> pd.DataFrame:
    """Bảng so sánh: PR-AUC và precision / recall khi mỗi ngày chỉ cảnh báo k khu."""
    rows = {}
    for score in [name for name in ALERT_SCORES if name in scored.columns]:
        usable = scored.dropna(subset=[score])
        row = {"PR-AUC": average_precision_score(usable["is_tight"], usable[score])}
        for k in k_values:
            metrics = top_k_metrics(usable, score, k)
            row[f"Precision (k={k})"] = metrics["Precision"]
            row[f"Recall (k={k})"] = metrics["Recall"]
        rows[score] = row
    return pd.DataFrame(rows).T
