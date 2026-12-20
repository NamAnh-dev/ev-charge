"""Các thước đo sai số, tính theo SỐ TRỤ (dễ hiểu hơn tỉ lệ: "lệch 3 trụ" thay vì "lệch 0,05").

Dự báo điểm:
    MAE   sai số tuyệt đối trung bình (trụ)
    RMSE  phạt nặng các lần lệch lớn (trụ)
    WAPE  tổng sai số / tổng số trụ bận: so được giữa khu lớn và khu nhỏ

Dự báo khoảng [dưới, trên] với mục tiêu phủ 80%:
    coverage  % giờ mà giá trị thật nằm trong khoảng (mong muốn gần 80%)
    width     độ rộng trung bình của khoảng (trụ): hẹp hơn thì hữu ích hơn, nếu vẫn phủ đủ
    pinball   sai số dành cho phân vị (quantile loss)
"""

import numpy as np


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def wape(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    return float(np.abs(actual - np.asarray(predicted)).sum() / actual.sum())


def coverage(actual, lower, upper) -> float:
    actual = np.asarray(actual)
    return float(np.mean((actual >= np.asarray(lower)) & (actual <= np.asarray(upper))))


def mean_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def pinball_loss(actual, predicted, quantile: float) -> float:
    """Phạt dự báo thấp với trọng số `quantile`, dự báo cao với trọng số `1 - quantile`."""
    diff = np.asarray(actual) - np.asarray(predicted)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))
