"""Đọc bộ dữ liệu UrbanEV (Thâm Quyến, Trung Quốc) và chuyển sang bảng "dài".

Dữ liệu (tải bằng `python -m src.download`, giấy phép CC0, KHÔNG phải dữ liệu Việt Nam):
    occupancy.csv   số trụ sạc đang bận hoặc không sẵn sàng, theo giờ, mỗi cột một khu (275 khu)
    e_price.csv     giá điện (tệ/kWh), cùng hình dạng
    s_price.csv     phí dịch vụ (tệ/kWh), cùng hình dạng
    inf.csv         mỗi hàng một TRẠM: station_id, toạ độ, charge_count (số trụ), TAZID (mã khu)...
    adj.csv         ma trận kề 275 x 275 giữa các khu (1 = hai khu sát nhau)

Hai kiểu bảng:
    bảng "rộng" (wide): mỗi hàng một giờ, mỗi cột một khu -> dễ nhìn, dễ tính theo cả thành phố
    bảng "dài" (long):  mỗi hàng là một cặp (giờ, khu)   -> dễ tạo đặc trưng, train MỘT model cho mọi khu

Lưu ý khi đọc dữ liệu:
    - Sức chứa một khu = TỔNG số trụ của các trạm trong khu (inf.csv là theo trạm, không theo khu).
    - "Bận" gồm cả trụ hỏng / không sẵn sàng (theo ghi chú của nhóm tác giả),
      nên "đầy" chưa chắc là đông khách.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

WIDE_FILES = {"busy": "occupancy.csv", "e_price": "e_price.csv", "s_price": "s_price.csv"}


@dataclass
class UrbanEV:
    """Toàn bộ dữ liệu cần dùng, đã kiểm tra khớp nhau (cùng giờ, cùng danh sách khu)."""

    busy: pd.DataFrame        # giờ x khu: số trụ đang bận
    e_price: pd.DataFrame     # giờ x khu: giá điện (tệ/kWh)
    s_price: pd.DataFrame     # giờ x khu: phí dịch vụ (tệ/kWh)
    capacity: pd.Series       # khu -> tổng số trụ
    adjacency: pd.DataFrame   # khu x khu: 1 nếu hai khu sát nhau (đã bỏ đường chéo)

    @property
    def zones(self) -> list[str]:
        return list(self.busy.columns)


def read_wide(path: Path) -> pd.DataFrame:
    """Đọc một file dạng rộng: cột đầu là thời gian, các cột còn lại là mã khu."""
    table = pd.read_csv(path, index_col=0)
    table.index = pd.to_datetime(table.index)
    table.index.name = "time"
    table.columns = table.columns.astype(str)
    return table


def zone_capacity(stations: pd.DataFrame) -> pd.Series:
    """Cộng số trụ của các trạm theo khu (TAZID)."""
    capacity = stations.groupby("TAZID")["charge_count"].sum()
    capacity.index = capacity.index.astype(str)
    capacity.name = "capacity"
    return capacity


def read_adjacency(path: Path) -> pd.DataFrame:
    """Ma trận kề: hàng đầu là mã khu; bỏ đường chéo (một khu không tự là "hàng xóm" của chính nó)."""
    adjacency = pd.read_csv(path)
    adjacency.columns = adjacency.columns.astype(str)
    adjacency.index = adjacency.columns
    values = adjacency.to_numpy(copy=True)
    np.fill_diagonal(values, 0)
    return pd.DataFrame(values, index=adjacency.index, columns=adjacency.columns)


def load_urbanev(raw_dir: Path = RAW_DIR) -> UrbanEV:
    """Đọc các file cần thiết và kiểm tra chúng khớp nhau."""
    raw_dir = Path(raw_dir)
    if not (raw_dir / WIDE_FILES["busy"]).exists():
        raise FileNotFoundError(f"Chưa có dữ liệu trong {raw_dir}. Chạy: python -m src.download")

    wide = {name: read_wide(raw_dir / filename) for name, filename in WIDE_FILES.items()}
    capacity = zone_capacity(pd.read_csv(raw_dir / "inf.csv"))
    adjacency = read_adjacency(raw_dir / "adj.csv")

    data = UrbanEV(
        busy=wide["busy"],
        e_price=wide["e_price"],
        s_price=wide["s_price"],
        capacity=capacity.reindex(wide["busy"].columns),
        adjacency=adjacency.loc[wide["busy"].columns, wide["busy"].columns],
    )
    check_consistency(data)
    return data


def check_consistency(data: UrbanEV) -> None:
    """Dừng ngay nếu các bảng không khớp nhau, thay vì để lỗi lộ ra ở bước sau."""
    for name in ("e_price", "s_price"):
        table = getattr(data, name)
        if not table.index.equals(data.busy.index) or list(table.columns) != data.zones:
            raise ValueError(f"Bảng {name} không cùng giờ / cùng khu với bảng số trụ bận")
    if data.capacity.isna().any() or (data.capacity <= 0).any():
        raise ValueError("Có khu không có thông tin số trụ")
    if (data.busy < 0).any().any():
        raise ValueError("Số trụ bận bị âm")
    if (data.busy.gt(data.capacity, axis=1)).any().any():
        raise ValueError("Có giờ số trụ bận lớn hơn tổng số trụ của khu")


def melt_wide(table: pd.DataFrame) -> pd.Series:
    """Duỗi bảng rộng (giờ x khu) thành một cột dài, xếp theo khu rồi theo giờ.

    Mọi bảng rộng cùng giờ, cùng khu sẽ duỗi ra cùng một thứ tự hàng,
    nên có thể ghép các cột lại với nhau mà không cần merge.
    """
    return pd.Series(table.to_numpy().ravel(order="F"))


def to_long(data: UrbanEV) -> pd.DataFrame:
    """Chuyển sang bảng dài: mỗi hàng là (giờ, khu) kèm số trụ bận, sức chứa, giá."""
    n_times = len(data.busy.index)
    long = pd.DataFrame({
        "time": np.tile(data.busy.index.to_numpy(), len(data.zones)),
        "zone": np.repeat(data.zones, n_times),
    })
    for name in ("busy", "e_price", "s_price"):
        long[name] = melt_wide(getattr(data, name))
    long["capacity"] = long["zone"].map(data.capacity).astype(int)
    long["rate"] = long["busy"] / long["capacity"]      # tỉ lệ trụ bận, từ 0 đến 1
    return long
