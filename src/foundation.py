"""So sánh với model nền tảng (foundation model) Chronos-2 của Amazon: dùng ngay, KHÔNG train.

Chronos-2 (120 triệu tham số, giấy phép Apache-2.0) được huấn luyện trước trên rất nhiều chuỗi thời gian.
Đưa cho nó lịch sử vài tuần của một khu, nó trả về các phân vị cho 24 giờ tới ("zero-shot").
Câu hỏi của project: model nền tảng không biết gì về Thâm Quyến có thắng LightGBM tự train không?

Cài thêm: pip install -r requirements-chronos.txt (lần chạy đầu tự tải khoảng 480 MB trọng số).

Cách đánh giá giống hệt LightGBM: với mỗi giờ cần dự báo t, chỉ đưa lịch sử đến giờ t - horizon.
Mỗi "giờ ra dự báo" (origin) dự báo 24 bước, ta lấy bước 1 (horizon 1) và bước 24 (horizon 24).
"""

import numpy as np
import pandas as pd

MODEL_ID = "amazon/chronos-2"
CONTEXT_HOURS = 512                 # khoảng 3 tuần lịch sử cho mỗi lần dự báo
PREDICTION_HOURS = 24
QUANTILE_LEVELS = [0.1, 0.5, 0.9]


def load_chronos_predictor(device: str = "cpu"):
    """Trả về hàm dự báo: (mảng lịch sử [số chuỗi, 1, độ dài], số bước) -> mảng [số chuỗi, số bước, 3]."""
    from chronos import Chronos2Pipeline  # import ở đây để project vẫn chạy khi chưa cài Chronos

    pipeline = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=device)

    def predict(contexts: np.ndarray, prediction_length: int) -> np.ndarray:
        quantiles, _ = pipeline.predict_quantiles(
            contexts.astype(np.float32), prediction_length=prediction_length, quantile_levels=QUANTILE_LEVELS
        )
        return np.stack([q[0].cpu().numpy() for q in quantiles])   # mỗi phần tử: [1, số bước, 3]

    return predict


def context_windows(rate: pd.DataFrame, origins: pd.DatetimeIndex, context_hours: int) -> np.ndarray:
    """Cắt lịch sử: mỗi (giờ ra dự báo, khu) một đoạn dài context_hours, kết thúc đúng ở giờ ra dự báo.

    Kết quả có dạng [số origin x số khu, 1, context_hours], thứ tự: origin trước, khu sau.
    """
    values = rate.to_numpy(dtype=float)
    positions = rate.index.get_indexer(origins)
    if (positions < context_hours - 1).any() or (positions < 0).any():
        raise ValueError("Không đủ lịch sử trước giờ ra dự báo")
    windows = [values[p - context_hours + 1: p + 1].T for p in positions]   # mỗi cái [khu, giờ]
    return np.concatenate(windows)[:, None, :]


def rolling_forecast(
    predictor,
    rate: pd.DataFrame,
    target_start: pd.Timestamp,
    target_end: pd.Timestamp,
    horizons=(1, 24),
    context_hours: int = CONTEXT_HOURS,
    origins_per_batch: int = 24,
) -> pd.DataFrame:
    """Dự báo cuốn chiếu cho mọi giờ trong [target_start, target_end), cho từng horizon.

    Trả về bảng dài: horizon, time (giờ được dự báo), zone, q10, q50, q90 (tỉ lệ, đã cắt về [0, 1]).
    """
    max_h = max(horizons)
    first_origin = target_start - pd.Timedelta(hours=max_h)
    origins = pd.date_range(first_origin, target_end - pd.Timedelta(hours=1), freq="h")
    zones = list(rate.columns)
    parts = []
    for start in range(0, len(origins), origins_per_batch):
        batch = origins[start: start + origins_per_batch]
        forecast = predictor(context_windows(rate, batch, context_hours), PREDICTION_HOURS)
        forecast = np.sort(np.clip(forecast, 0, 1), axis=2)            # P10 <= P50 <= P90
        for h in horizons:
            step = forecast[:, h - 1, :]                               # bước thứ h
            parts.append(pd.DataFrame({
                "horizon": h,
                "time": np.repeat(batch + pd.Timedelta(hours=h), len(zones)),
                "zone": np.tile(zones, len(batch)),
                "q10": step[:, 0],
                "q50": step[:, 1],
                "q90": step[:, 2],
            }))
    result = pd.concat(parts, ignore_index=True)
    inside = (result["time"] >= target_start) & (result["time"] < target_end)
    return result[inside].sort_values(["horizon", "zone", "time"], ignore_index=True)
