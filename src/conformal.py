"""Hiệu chỉnh khoảng dự báo bằng conformal (CQR: Conformalized Quantile Regression).

Vấn đề: model phân vị nói "khoảng [P10, P90] chứa giá trị thật 80% số giờ",
nhưng thực tế có thể chỉ 70% (khoảng quá hẹp, tự tin quá) hoặc 90% (quá rộng).

Cách sửa (Romano và cộng sự, 2019), rất đơn giản:
    1. Giữ riêng một đoạn dữ liệu "hiệu chỉnh" (calibration) model chưa từng học.
    2. Với mỗi giờ trong đoạn đó, đo xem giá trị thật nằm NGOÀI khoảng bao xa:
           điểm lệch = max(dưới - thật, thật - trên)   (âm nếu nằm trong khoảng)
    3. Lấy phân vị 80% của các điểm lệch -> một con số `margin`.
    4. Khoảng mới = [dưới - margin, trên + margin]: nới ra nếu margin > 0, thu hẹp nếu margin < 0.

Đảm bảo lý thuyết chỉ đúng khi dữ liệu hiệu chỉnh "giống" dữ liệu tương lai (exchangeable).
Chuỗi thời gian có ngày lễ, mùa vụ nên không hoàn toàn thoả, vì vậy phải ĐO lại độ phủ trên tập test.
"""

import math

import numpy as np


def conformity_scores(actual, lower, upper) -> np.ndarray:
    """Giá trị thật nằm ngoài khoảng bao xa (âm nếu nằm trong)."""
    actual = np.asarray(actual)
    return np.maximum(np.asarray(lower) - actual, actual - np.asarray(upper))


def conformal_margin(scores, target_coverage: float = 0.8) -> float:
    """Phân vị (có hiệu chỉnh mẫu hữu hạn) của điểm lệch: lượng cần nới khoảng ra."""
    scores = np.asarray(scores)
    n = len(scores)
    if n == 0:
        raise ValueError("Cần ít nhất một điểm dữ liệu hiệu chỉnh")
    level = min(1.0, math.ceil((n + 1) * target_coverage) / n)
    return float(np.quantile(scores, level, method="higher"))


class ConformalCalibrator:
    """Học `margin` trên đoạn hiệu chỉnh, rồi nới / thu khoảng dự báo của đoạn test.

    groups = None       -> một margin chung cho mọi giờ
    groups = giờ (0-23) -> một margin riêng cho từng giờ trong ngày. Lý do: ban đêm trạm đông
                           và ổn định, ban ngày biến động hơn; margin chung có thể phủ đủ
                           "trung bình" nhưng thiếu ở giờ khó, thừa ở giờ dễ.
    """

    def __init__(self, target_coverage: float = 0.8):
        self.target_coverage = target_coverage
        self.margins: dict[int, float] = {}

    def fit(self, actual, lower, upper, groups=None) -> "ConformalCalibrator":
        scores = conformity_scores(actual, lower, upper)
        groups = np.zeros(len(scores), dtype=int) if groups is None else np.asarray(groups)
        for group in np.unique(groups):
            self.margins[int(group)] = conformal_margin(scores[groups == group], self.target_coverage)
        return self

    def adjust(self, lower, upper, groups=None):
        """Trả về khoảng mới, cắt về [0, 1] vì tỉ lệ trụ bận không thể âm hay vượt 100%."""
        lower, upper = np.asarray(lower), np.asarray(upper)
        groups = np.zeros(len(lower), dtype=int) if groups is None else np.asarray(groups)
        margin = np.array([self.margins[int(group)] for group in groups])
        return np.clip(lower - margin, 0, 1), np.clip(upper + margin, 0, 1)
