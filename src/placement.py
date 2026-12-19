"""Lớp quyết định 2 (quy hoạch): có thêm N trụ sạc, đặt vào khu nào?

Mục tiêu: giảm nhiều nhất số "giờ căng" (giờ mà >= 90% trụ của khu đang bận) trong tháng tới.

Cách chọn tham lam (greedy), dễ giải thích:
    lặp N lần: đặt 1 trụ vào khu mà thêm trụ ở đó giảm được nhiều giờ căng nhất (tính trên lịch sử).
    Vì số trụ là số nguyên, thêm 1 trụ đôi khi chưa đổi gì nhưng thêm 2-3 trụ thì có, nên mức lợi
    của một khu = mức giảm tốt nhất TÍNH TRÊN MỖI TRỤ khi thêm 1 đến LOOKAHEAD trụ.

Giả định quan trọng (ghi rõ trong README):
    - Nhu cầu không đổi khi thêm trụ. Thật ra khu luôn đầy có thể đang "giấu" nhu cầu
      (khách thấy đầy thì đi chỗ khác): thêm trụ có thể vẫn chưa hết căng (số giờ căng giảm được
      là con số lạc quan), dù số khách được phục vụ thêm có thể còn nhiều hơn.
    - Giờ nghi trạm ngừng hoạt động không tính là giờ căng: thêm trụ không sửa được trạm hỏng.
"""

import numpy as np
import pandas as pd

from src.quality import FULL_RATE

LOOKAHEAD = 5


def tight_hours_curve(
    busy: np.ndarray, capacity: int, max_extra: int, threshold: float = FULL_RATE
) -> np.ndarray:
    """Số giờ căng của MỘT khu nếu thêm 0, 1, ..., max_extra trụ (bỏ qua giờ NaN)."""
    values = np.sort(busy[~np.isnan(busy)])
    curve = np.empty(max_extra + 1)
    for extra in range(max_extra + 1):
        limit = threshold * (capacity + extra)
        curve[extra] = len(values) - np.searchsorted(values, limit, side="left")   # số giờ busy >= limit
    return curve


def allocate_greedy(
    busy: pd.DataFrame, capacity: pd.Series, n_new: int, threshold: float = FULL_RATE
) -> pd.Series:
    """Chia n_new trụ cho các khu theo cách tham lam ở trên. Trả về số trụ thêm cho mỗi khu."""
    zones = list(busy.columns)
    curves = {zone: tight_hours_curve(busy[zone].to_numpy(float), int(capacity[zone]),
                                      n_new + LOOKAHEAD, threshold) for zone in zones}
    extra = dict.fromkeys(zones, 0)
    for _ in range(n_new):
        best_zone, best_gain = None, 0.0
        for zone in zones:
            curve, now = curves[zone], extra[zone]
            gain = max((curve[now] - curve[now + j]) / j for j in range(1, LOOKAHEAD + 1))
            if gain > best_gain:
                best_zone, best_gain = zone, gain
        if best_zone is None:          # không khu nào còn giờ căng: dừng, không đặt bừa
            break
        extra[best_zone] += 1
    return pd.Series(extra, name="extra_piles")


def allocate_proportional(capacity: pd.Series, n_new: int) -> pd.Series:
    """Cách "công bằng" không cần dữ liệu: chia theo tỉ lệ số trụ đang có (làm tròn phần dư lớn nhất)."""
    exact = n_new * capacity / capacity.sum()
    extra = np.floor(exact).astype(int)
    leftover = n_new - extra.sum()
    extra[(exact - extra).sort_values(ascending=False).index[:leftover]] += 1
    return extra.rename("extra_piles")


def total_tight_hours(
    busy: pd.DataFrame, capacity: pd.Series, extra: pd.Series, threshold: float = FULL_RATE
) -> int:
    """Tổng số (khu, giờ) căng nếu khu được thêm `extra` trụ (giờ NaN không tính)."""
    new_capacity = capacity + extra.reindex(capacity.index, fill_value=0)
    return int(busy.ge(threshold * new_capacity, axis=1).sum().sum())


def compare_plans(
    history: pd.DataFrame,
    history_stuck: pd.DataFrame,
    future: pd.DataFrame,
    future_stuck: pd.DataFrame,
    capacity: pd.Series,
    n_new: int = 100,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """So sánh các cách đặt n_new trụ: quyết định bằng `history`, chấm điểm bằng `future`.

    Giờ nghi trạm ngừng hoạt động bị thay bằng NaN (không tính) ở dữ liệu chấm điểm.
    Hai thước đo:
        "Trụ đặt đúng chỗ"      % trụ mới nằm ở khu THẬT SỰ có giờ căng trong tháng tới.
                                Không cần giả định gì; rải đều mỗi khu một trụ sẽ bị điểm thấp.
        "Giảm được (lạc quan)"  % giờ căng biến mất NẾU nhu cầu không đổi. Lạc quan vì dữ liệu bị
                                cắt ngọn: khi khu đầy, số trụ bận không thể vượt sức chứa, nên chỉ cần
                                thêm vài trụ là "hết căng" trên giấy, dù nhu cầu thật có thể cao hơn.
    """
    clean_history = history.mask(history_stuck)
    clean_future = future.mask(future_stuck)
    plans = {
        "Không thêm trụ": pd.Series(0, index=capacity.index),
        "Chia theo số trụ đang có": allocate_proportional(capacity, n_new),
        "Theo lịch sử 4 tuần (chưa lọc trạm hỏng)": allocate_greedy(history, capacity, n_new),
        "Theo lịch sử 4 tuần (đã lọc trạm hỏng)": allocate_greedy(clean_history, capacity, n_new),
        "Biết trước tháng tới (trần lý thuyết)": allocate_greedy(clean_future, capacity, n_new),
    }
    broken_zones = history_stuck.columns[history_stuck.any()]     # khu có giờ nghi hỏng trong 4 tuần trước
    tight_future = clean_future.ge(FULL_RATE * capacity, axis=1)
    zones_tight_next_month = tight_future.columns[tight_future.any()]
    before = int(tight_future.sum().sum())
    rows = {}
    for name, extra in plans.items():
        rows[name] = {
            "Số trụ đã đặt": int(extra.sum()),
            "Trụ vào khu nghi hỏng": int(extra.reindex(broken_zones, fill_value=0).sum()),
            "Trụ vào khu có giờ căng tháng tới": int(
                extra.reindex(zones_tight_next_month, fill_value=0).sum()
            ),
            "Giờ căng tháng tới": before,
            "Giờ căng còn lại (nếu nhu cầu không đổi)": total_tight_hours(clean_future, capacity, extra),
        }
    return add_rates(pd.DataFrame(rows).T), plans


def add_rates(table: pd.DataFrame) -> pd.DataFrame:
    """Thêm 2 cột tỉ lệ từ các cột đếm (dùng được cả sau khi cộng nhiều tháng lại)."""
    table = table.copy()
    piles = table["Số trụ đã đặt"].replace(0, np.nan)
    tight = table["Giờ căng tháng tới"].replace(0, np.nan)
    table["Trụ đặt đúng chỗ"] = table["Trụ vào khu có giờ căng tháng tới"] / piles
    table["Giảm được (lạc quan)"] = 1 - table["Giờ căng còn lại (nếu nhu cầu không đổi)"] / tight
    return table
