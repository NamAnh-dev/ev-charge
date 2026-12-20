"""Dữ liệu GIẢ có cùng định dạng UrbanEV, dùng cho test và CI (không cần tải dữ liệu thật).

Dữ liệu giả có vài quy luật giống dữ liệu thật để model có thứ để học:
    - ban đêm đông hơn ban ngày (giá điện đêm rẻ)
    - cuối tuần đông hơn một chút
    - mỗi khu một mức đông riêng, dao động "dính" theo giờ trước (nhiễu AR(1))
    - 2 khu đầu "hay đầy" (ban đêm thường chạm 90% trụ) để test phần cảnh báo
Mọi con số tính trên dữ liệu này KHÔNG phải kết quả thật của project.
"""

import numpy as np
import pandas as pd

from src.data import UrbanEV


def tou_electricity_price(hours: np.ndarray) -> np.ndarray:
    """Giá điện theo khung giờ (giống cấu trúc 3 mức trong dữ liệu thật)."""
    price = np.full(len(hours), 1.03)
    price[(hours <= 6) | (hours == 23)] = 0.92                       # giờ thấp điểm
    price[np.isin(hours, [9, 10, 11, 14, 15, 16, 19, 20])] = 1.12    # giờ cao điểm
    return price


def make_synthetic_urbanev(
    n_zones: int = 8,
    n_days: int = 120,
    start: str = "2022-09-01",
    seed: int = 0,
) -> UrbanEV:
    """Tạo bộ dữ liệu giả n_zones khu, n_days ngày, theo giờ."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=n_days * 24, freq="h", name="time")
    zones = [str(101 + i) for i in range(n_zones)]
    hours = times.hour.to_numpy()

    capacity = pd.Series(rng.integers(6, 60, n_zones), index=zones, name="capacity")
    base_rate = rng.uniform(0.15, 0.45, n_zones)
    base_rate[:2] = 0.75                                              # 2 khu "hay đầy" để có giờ căng
    daily_shape = 1 + 0.3 * np.cos(2 * np.pi * (hours - 3) / 24)     # đỉnh lúc 3 giờ sáng
    weekend = np.where(times.dayofweek >= 5, 1.05, 1.0)

    noise = np.zeros((len(times), n_zones))
    for t in range(1, len(times)):
        noise[t] = 0.8 * noise[t - 1] + rng.normal(0, 0.05, n_zones)

    rate = base_rate * (daily_shape * weekend)[:, None] + noise
    busy = np.round(np.clip(rate, 0, 1) * capacity.to_numpy())

    e_price = np.repeat(tou_electricity_price(hours)[:, None], n_zones, axis=1)
    s_price = np.where(e_price > 1.1, 0.66, 0.84)                     # phí dịch vụ ngược chiều giá điện

    adjacency = np.zeros((n_zones, n_zones), dtype=int)
    for i in range(n_zones):                                          # các khu xếp thành vòng tròn
        adjacency[i, (i + 1) % n_zones] = adjacency[(i + 1) % n_zones, i] = 1

    def wide(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=times, columns=zones)

    return UrbanEV(
        busy=wide(busy),
        e_price=wide(e_price),
        s_price=wide(s_price),
        capacity=capacity,
        adjacency=pd.DataFrame(adjacency, index=zones, columns=zones),
    )


def write_raw_files(data: UrbanEV, folder) -> None:
    """Ghi dữ liệu ra file y như định dạng gốc của UrbanEV (để test hàm đọc file)."""
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, filename in (("busy", "occupancy.csv"), ("e_price", "e_price.csv"), ("s_price", "s_price.csv")):
        table = getattr(data, name).copy()
        table.index = table.index.strftime("%Y-%m-%d %H:%M:%S")
        table.to_csv(folder / filename)

    # inf.csv theo TRẠM: chia mỗi khu thành 2 trạm để test việc cộng số trụ theo khu.
    # Toạ độ giả quanh Thâm Quyến, hai trạm của một khu cách nhau 0,01 độ.
    stations = []
    for i, (zone, total) in enumerate(data.capacity.items()):
        first = int(total) // 2
        place = {"TAZID": int(zone), "latitude": 22.5 + 0.1 * i, "longitude": 114.0}
        stations.append({"station_id": f"{zone}1", "charge_count": first, **place})
        stations.append({"station_id": f"{zone}2", "charge_count": int(total) - first,
                         **place, "longitude": 114.01})
    pd.DataFrame(stations).to_csv(folder / "inf.csv", index=False)

    with_diagonal = data.adjacency.to_numpy().copy()
    np.fill_diagonal(with_diagonal, 1)                                # file gốc có 1 trên đường chéo
    pd.DataFrame(with_diagonal, columns=data.zones).to_csv(folder / "adj.csv", index=False)
