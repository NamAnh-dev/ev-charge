"""Kiểm tra: bỏ các ngày nghi trạm hỏng / dữ liệu đứng yên khỏi tập đo có làm model trông tốt giả không?

Ngoài đời, tối hôm trước KHÔNG biết ngày mai trạm nào hỏng, nên phải đo thêm trên mọi ngày. Hai cách gán nhãn:
    căng thật      giờ đầy, không tính các chuỗi nghi trạm hỏng (cùng định nghĩa với README)
    cứ đầy là tính tài xế đến nơi không sạc được, bất kể vì đông khách hay vì trạm hỏng

Model giữ nguyên cách train (bỏ ngày nghi hỏng khỏi TRAIN); chỉ đổi tập ĐO.
Chạy (~1 phút): python -m src.alerts_all_days  ->  reports/alerts_all_days.md
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from src.alerts import DAILY_FEATURES, daily_table, train_alert_model
from src.data import load_urbanev
from src.quality import FULL_RATE, frozen_mask, stuck_full_mask

REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "alerts_all_days.md"
TEST_MONTHS = ["2022-12", "2023-01", "2023-02"]
SCORES = {"Model phân loại theo ngày": "model", "7 ngày qua: số giờ căng": "rule_7d",
          "Hôm qua: tỉ lệ bận cao nhất": "max_rate_yesterday"}


def full_for_any_reason(busy: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Bảng dài (day, zone, full_any): 1 nếu ngày đó khu có giờ đạt ngưỡng đầy, kể cả khi nghi trạm hỏng."""
    rate = busy / capacity
    full = (rate >= FULL_RATE).groupby(rate.index.normalize()).any().astype(int)
    return full.rename_axis(index="day", columns="zone").stack().rename("full_any").reset_index()


def score_all_days(daily: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    """Chấm điểm MỌI (ngày, khu) của các tháng test; mỗi tháng train lại trên dữ liệu trước đó."""
    parts = []
    for month in months:
        start = pd.Timestamp(f"{month}-01")
        model = train_alert_model(daily[daily["day"] < start])
        test = daily[(daily["day"] >= start) & (daily["day"] < start + pd.offsets.MonthBegin(1))].copy()
        test["model"] = model.predict_proba(test[DAILY_FEATURES])[:, 1]
        parts.append(test)
    scored = pd.concat(parts, ignore_index=True)
    scored["rule_7d"] = scored["tight_hours_last_7d"] + scored["max_rate_yesterday"] / 10
    return scored


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = load_urbanev()
    daily = daily_table(data, stuck_full_mask(data.busy, data.capacity), frozen_mask(data.busy))
    scored = score_all_days(daily, TEST_MONTHS).merge(full_for_any_reason(data.busy, data.capacity),
                                                      on=["day", "zone"])
    views = {
        "Bỏ ngày nghi hỏng (như README)": (scored[~scored["stuck_today"]], "is_tight"),
        "Mọi ngày, nhãn: căng thật": (scored, "is_tight"),
        "Mọi ngày, nhãn: cứ đầy là tính": (scored, "full_any"),
    }
    rows = {}
    for view, (part, label) in views.items():
        rows[view] = {"Số (ngày, khu)": f"{len(part):,}", "Tỉ lệ căng": f"{part[label].mean():.1%}",
                      **{name: f"{average_precision_score(part[label], part[score]):.2f}"
                         for name, score in SCORES.items()}}
    lines = ["# Cảnh báo ngày mai: đo trên mọi ngày", "",
             "File này do `python -m src.alerts_all_days` tự sinh ra. Đừng sửa tay.", "",
             f"PR-AUC trên 3 tháng test. {scored['stuck_today'].mean():.1%} số (ngày, khu) có giờ nghi "
             "trạm hỏng hoặc dữ liệu đứng yên.", "",
             pd.DataFrame(rows).T.to_markdown(disable_numparse=True), ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
