"""Kiểm tra chất lượng dữ liệu: tìm các giờ "đầy" đáng ngờ.

Trong UrbanEV, "trụ bận" gồm cả trụ hỏng / không sẵn sàng. Một khu báo đầy 100% liên tục
nhiều ngày (cả ban đêm lẫn ban ngày) gần như chắc chắn là trạm ngừng hoạt động, không phải đông khách.
Nếu không tách các giờ này ra, ta sẽ "cảnh báo quá tải" và "đặt thêm trụ" vào chỗ trạm đang hỏng.
"""

import pandas as pd

FULL_RATE = 0.9          # từ 90% trụ bận trở lên: tài xế đến dễ phải chờ, coi là "căng"
STUCK_MIN_HOURS = 24     # đầy 100% liên tục từ 24 giờ trở lên: nghi trạm ngừng hoạt động
FROZEN_MIN_HOURS = 24    # số trụ bận không đổi suốt từ 24 giờ trở lên: nghi dữ liệu bị điền bù


def run_lengths(flags: pd.Series) -> pd.Series:
    """Với mỗi giờ True, trả về độ dài của chuỗi True liên tiếp chứa giờ đó (giờ False -> 0).

    Ví dụ: [F, T, T, T, F, T] -> [0, 3, 3, 3, 0, 1]
    """
    flags = flags.astype(bool)
    run_id = (flags != flags.shift()).cumsum()           # mỗi lần đổi trạng thái thì sang chuỗi mới
    lengths = flags.groupby(run_id).transform("size")
    return lengths.where(flags, 0)


def stuck_full_mask(
    busy: pd.DataFrame, capacity: pd.Series, min_hours: int = STUCK_MIN_HOURS
) -> pd.DataFrame:
    """True ở các (giờ, khu) thuộc một chuỗi đầy 100% kéo dài ít nhất min_hours giờ."""
    full = busy.ge(capacity, axis=1)
    return full.apply(lambda column: run_lengths(column) >= min_hours)


def frozen_mask(busy: pd.DataFrame, min_hours: int = FROZEN_MIN_HOURS) -> pd.DataFrame:
    """True ở các (giờ, khu) mà số trụ bận KHÔNG ĐỔI so với giờ trước, liên tục ít nhất min_hours giờ.

    Ngoài đời, một khu 20 trụ gần như không thể giữ đúng một con số suốt cả ngày đêm. Nhóm tác giả UrbanEV
    ghi rằng giá trị thiếu được điền bằng giá trị trước đó (forward fill), nên các đoạn "đứng yên" dài
    nhiều khả năng là lúc mất dữ liệu. Ở các đoạn này, cách "giữ nguyên" đúng gần như tuyệt đối,
    nên phải đo riêng, nếu không baseline sẽ trông mạnh hơn thực tế.
    """
    unchanged = busy.diff().eq(0)
    return unchanged.apply(lambda column: run_lengths(column) >= min_hours)


def stuck_long(busy: pd.DataFrame, capacity: pd.Series, min_hours: int = STUCK_MIN_HOURS) -> pd.DataFrame:
    """Như stuck_full_mask nhưng ở dạng bảng dài (time, zone, stuck) để ghép với bảng dự báo."""
    stuck = stuck_full_mask(busy, capacity, min_hours)
    long = stuck.reset_index().melt(id_vars="time", var_name="zone", value_name="stuck")
    long["zone"] = long["zone"].astype(str)
    return long


def describe_stuck(busy: pd.DataFrame, capacity: pd.Series, min_hours: int = STUCK_MIN_HOURS) -> pd.DataFrame:
    """Bảng tóm tắt: khu nào có bao nhiêu giờ bị nghi ngừng hoạt động."""
    stuck = stuck_full_mask(busy, capacity, min_hours)
    full = busy.ge(capacity, axis=1)
    summary = pd.DataFrame({
        "capacity": capacity,
        "full_hours": full.sum(),
        "stuck_hours": stuck.sum(),
    })
    return summary[summary["full_hours"] > 0].sort_values("stuck_hours", ascending=False)


def full_run_lengths(busy: pd.DataFrame, capacity: pd.Series) -> pd.Series:
    """Độ dài (giờ) của từng lần "đầy 100% liên tục", gộp mọi khu. Mỗi lần đầy đếm một lần."""
    lengths = []
    for zone in busy.columns:
        full = busy[zone] >= capacity[zone]
        run_id = (full != full.shift()).cumsum()
        runs = full.groupby(run_id).agg(["first", "size"])
        lengths += runs.loc[runs["first"], "size"].tolist()
    return pd.Series(lengths, name="hours", dtype=int)


def threshold_sensitivity(
    busy: pd.DataFrame, capacity: pd.Series, thresholds=(6, 12, 24, 48, 168)
) -> pd.DataFrame:
    """Ngưỡng "bao nhiêu giờ liền thì coi là hỏng" thay đổi thì kết luận có đổi không?"""
    total_full = int(busy.ge(capacity, axis=1).sum().sum())
    rows = {}
    for hours in thresholds:
        stuck = stuck_full_mask(busy, capacity, hours)
        rows[f">= {hours} giờ liền"] = {
            "Số khu": int(stuck.any().sum()),
            "Giờ bị coi là hỏng": int(stuck.sum().sum()),
            "% giờ đầy": stuck.sum().sum() / total_full if total_full else float("nan"),
        }
    return pd.DataFrame(rows).T
