"""Lớp quyết định 1 (vận hành): cảnh báo trước 24 giờ những (khu, giờ) sắp "căng".

"Căng" = từ 90% trụ trở lên đang bận: tài xế đến dễ phải chờ hoặc đi trạm khác.
Người vận hành có thể dùng cảnh báo để: báo tài xế qua app, điều xe sạc lưu động,
hoặc giảm phí dịch vụ ở khu bên cạnh cho bớt dồn.

So sánh các quy tắc cảnh báo bằng:
    precision  trong các lần cảnh báo, bao nhiêu % đúng là căng (cảnh báo sai nhiều thì người dùng bỏ qua)
    recall     trong các giờ căng thật, bao nhiêu % được báo trước
Các giờ nghi trạm ngừng hoạt động (đầy 100% liên tục >= 24 giờ, xem src/quality.py) bị loại khỏi
phép đo: đó là việc của đội sửa chữa, không phải dự báo nhu cầu.
"""

import numpy as np
import pandas as pd

from src.quality import FULL_RATE


def alert_metrics(is_tight, alerted, n_days: float) -> dict:
    is_tight, alerted = np.asarray(is_tight, bool), np.asarray(alerted, bool)
    hits = int((is_tight & alerted).sum())
    n_alerts, n_tight = int(alerted.sum()), int(is_tight.sum())
    return {
        "Cảnh báo / ngày": n_alerts / n_days,
        "Giờ căng thật / ngày": n_tight / n_days,
        "Precision": hits / n_alerts if n_alerts else float("nan"),
        "Recall": hits / n_tight if n_tight else float("nan"),
    }


def alert_rules(predictions: pd.DataFrame, threshold: float = FULL_RATE) -> dict[str, pd.Series]:
    """Các quy tắc cảnh báo cần so sánh (True = cảnh báo)."""
    return {
        "Lúc ra dự báo đang căng": predictions["Giữ nguyên lúc dự báo"] >= threshold,
        "Tuần trước cùng giờ căng": predictions["Cùng giờ tuần trước"] >= threshold,
        "Model: P50 >= 90%": predictions["q50"] >= threshold,
        "Model: P90 >= 90%": predictions["q90"] >= threshold,
        "Model: P90 hiệu chỉnh >= 90%": predictions["q90_cqr_hour"] >= threshold,
    }


def compare_alert_rules(predictions: pd.DataFrame, threshold: float = FULL_RATE) -> pd.DataFrame:
    """Bảng so sánh các quy tắc, chỉ tính trên các giờ KHÔNG nghi trạm ngừng hoạt động.

    `predictions` cần cột `stuck` (True/False) và cột `rate` (tỉ lệ bận thật).
    """
    usable = ~predictions["stuck"].astype(bool)
    n_days = predictions.loc[usable, "time"].dt.normalize().nunique()
    is_tight = predictions.loc[usable, "rate"] >= threshold
    rows = {}
    for name, alerted in alert_rules(predictions, threshold).items():
        rows[name] = alert_metrics(is_tight, alerted[usable], n_days)
    return pd.DataFrame(rows).T
