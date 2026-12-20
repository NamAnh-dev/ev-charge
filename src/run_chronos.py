"""Chạy Chronos-2 cuốn chiếu cho một tháng test, lưu dự báo để so với LightGBM.

Chạy (từ thư mục ev-charge, cần pip install -r requirements-chronos.txt):
    python -m src.run_chronos --month 2023-02

Trên CPU laptop: khoảng 19 ms mỗi chuỗi với 168 giờ lịch sử -> một tháng (672 giờ x 275 khu) mất gần 1 giờ.
Kết quả: data/processed/chronos_<tháng>.parquet
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src.data import load_urbanev
from src.foundation import load_chronos_predictor, rolling_forecast

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", default="2023-02", help="tháng test, ví dụ 2023-02")
    parser.add_argument("--context", type=int, default=168, help="số giờ lịch sử đưa vào model")
    args = parser.parse_args()

    data = load_urbanev()
    rate = data.busy / data.capacity
    start = pd.Timestamp(f"{args.month}-01")
    end = min(start + pd.offsets.MonthBegin(1), rate.index[-1] + pd.Timedelta(hours=1))

    began = time.time()
    predictor = load_chronos_predictor()
    forecast = rolling_forecast(predictor, rate, start, end, horizons=(1, 24), context_hours=args.context)
    forecast["context_hours"] = args.context

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"chronos_{args.month}.parquet"
    forecast.to_parquet(path, index=False)
    print(f"Xong sau {(time.time() - began) / 60:.1f} phút, {len(forecast):,} dự báo -> {path}")


if __name__ == "__main__":
    main()
