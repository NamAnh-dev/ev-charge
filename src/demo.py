"""Bộ dữ liệu demo nhỏ, để app chạy được ngay sau khi clone (hoặc trên Streamlit Cloud).

Bản đầy đủ cần tải UrbanEV (~50 MB) rồi chạy backtest (vài phút) mới có kết quả cho app.
Bộ demo chỉ giữ đúng những cột app cần, lưu gọn trong thư mục `demo/` (có trên GitHub):
    predictions_h24.parquet   dự báo trước 24 giờ của 3 tháng test (P50 và khoảng 80% đã hiệu chỉnh)
    alerts_daily.parquet      điểm cảnh báo theo ngày của model phân loại
    busy.parquet              bảng rộng giờ x khu: số trụ đang bận (cho tab "Đặt thêm trụ")
    capacity.csv              số trụ của mỗi khu
    zone_locations.csv        toạ độ mỗi khu (để vẽ bản đồ)

Dữ liệu gốc UrbanEV có giấy phép CC0 nên được phép chia sẻ lại.

Tạo lại bộ demo (cần chạy backtest trước):
    python -m src.demo
"""

import sys
from pathlib import Path

import pandas as pd

from src.data import RAW_DIR, load_urbanev

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
DEMO_DIR = ROOT / "demo"

PREDICTION_COLUMNS = ["time", "zone", "fold", "capacity", "busy", "stuck",
                      "q50", "q10_cqr_hour", "q90_cqr_hour"]
ALERT_COLUMNS = ["day", "zone", "capacity", "is_tight", "tight_hours_last_7d", "Model phân loại theo ngày"]
# Tỉ lệ bận làm tròn 0,001: khu lớn nhất 373 trụ thì lệch tối đa ~0,2 trụ, không thấy trên biểu đồ.
DECIMALS = 3


def compact(table: pd.DataFrame) -> pd.DataFrame:
    """Làm tròn cột số thực, đổi sang float32. Cùng với nén zstd, file nhỏ đi khoảng 4 lần (10 -> 2,7 MB)."""
    table = table.copy()
    float_columns = table.select_dtypes("float64").columns
    table[float_columns] = table[float_columns].round(DECIMALS).astype("float32")
    return table


def zone_locations(stations: pd.DataFrame) -> pd.DataFrame:
    """Toạ độ mỗi khu = trung bình toạ độ các trạm trong khu."""
    stations = stations.assign(zone=stations["TAZID"].astype(str))
    return stations.groupby("zone")[["latitude", "longitude"]].mean()


def make_demo(processed_dir: Path = PROCESSED_DIR, raw_dir: Path = RAW_DIR,
              out_dir: Path = DEMO_DIR) -> dict[str, float]:
    """Ghi bộ demo vào out_dir, trả về kích thước từng file (MB)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_parquet(Path(processed_dir) / "predictions_h24.parquet", columns=PREDICTION_COLUMNS)
    compact(predictions).to_parquet(out_dir / "predictions_h24.parquet", index=False, compression="zstd")

    alerts = pd.read_parquet(Path(processed_dir) / "alerts_daily.parquet", columns=ALERT_COLUMNS)
    compact(alerts).to_parquet(out_dir / "alerts_daily.parquet", index=False, compression="zstd")

    data = load_urbanev(raw_dir)
    # float32 chứ không phải số nguyên: dữ liệu gốc có vài giá trị lẻ 0,5 (691 ô, chắc do nội suy)
    data.busy.astype("float32").to_parquet(out_dir / "busy.parquet", compression="zstd")
    data.capacity.to_csv(out_dir / "capacity.csv")
    zone_locations(pd.read_csv(Path(raw_dir) / "inf.csv")).round(5).to_csv(out_dir / "zone_locations.csv")

    return {path.name: round(path.stat().st_size / 1e6, 2) for path in sorted(out_dir.glob("*.*"))
            if path.suffix in {".parquet", ".csv"}}


def load_demo_busy(demo_dir: Path = DEMO_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Đọc lại bảng số trụ bận (giờ x khu) và số trụ mỗi khu từ bộ demo."""
    busy = pd.read_parquet(Path(demo_dir) / "busy.parquet").astype(float)
    capacity = pd.read_csv(Path(demo_dir) / "capacity.csv", index_col=0)["capacity"]
    capacity.index = capacity.index.astype(str)
    return busy, capacity


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sizes = make_demo()
    for name, megabytes in sizes.items():
        print(f"{name:28s} {megabytes:6.2f} MB")
    print(f"Tổng: {sum(sizes.values()):.2f} MB, ghi vào {DEMO_DIR}")


if __name__ == "__main__":
    main()
