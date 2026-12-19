"""Tải dữ liệu UrbanEV từ kho GitHub chính thức của nhóm tác giả (giấy phép CC0, khoảng 50 MB).

Chạy (từ thư mục ev-charge):
    python -m src.download

Nguồn: https://github.com/IntelligentSystemsLab/UrbanEV (thư mục data)
Bài báo: Li et al., "UrbanEV: An Open Benchmark Dataset for Urban Electric Vehicle Charging Demand
Prediction", Scientific Data 12, 523 (2025), doi:10.1038/s41597-025-04874-4
"""

import urllib.request
from pathlib import Path

from src.data import RAW_DIR

BASE_URL = "https://raw.githubusercontent.com/IntelligentSystemsLab/UrbanEV/main/data/"

FILES = [
    "occupancy.csv",        # 5,5 MB  số trụ bận theo giờ
    "volume.csv",           # 16,5 MB lượng điện sạc (kWh), chưa dùng trong model chính
    "e_price.csv",          # 12,1 MB giá điện
    "s_price.csv",          # 15,0 MB phí dịch vụ
    "inf.csv",              # thông tin trạm: số trụ, toạ độ, mã khu
    "adj.csv",              # ma trận kề giữa các khu
    "distance.csv",         # khoảng cách giữa các khu (mét)
    "weather_central.csv",  # thời tiết trạm Phúc Điền
    "weather_header.txt",   # giải thích cột thời tiết
]


def download(raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        target = raw_dir / filename
        if target.exists():
            print(f"Đã có {filename}, bỏ qua")
            continue
        print(f"Đang tải {filename} ...")
        urllib.request.urlretrieve(BASE_URL + filename, target)
    print(f"Xong. Dữ liệu nằm trong {raw_dir}")


if __name__ == "__main__":
    download()
