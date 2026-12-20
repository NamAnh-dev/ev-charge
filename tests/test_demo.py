"""Bộ demo cho app: chỉ giữ cột app cần, làm tròn đúng, và đọc lại khớp dữ liệu gốc."""

import pandas as pd
import pytest

from src.data import load_urbanev
from src.demo import ALERT_COLUMNS, DECIMALS, PREDICTION_COLUMNS, load_demo_busy, make_demo, zone_locations
from src.synthetic import write_raw_files


def write_fake_results(folder, data) -> None:
    """Giả lập file kết quả backtest: đủ cột app cần, thêm vài cột thừa để xem có bị bỏ không."""
    folder.mkdir(parents=True, exist_ok=True)
    last_week = data.busy.iloc[-168:]
    long = last_week.stack().rename("busy").reset_index()
    long.columns = ["time", "zone", "busy"]
    long["capacity"] = long["zone"].map(data.capacity)
    long["fold"] = "2023-02"
    long["stuck"] = False
    rate = long["busy"] / long["capacity"]
    long["q50"] = rate + 0.0123456          # nhiều chữ số lẻ để kiểm tra làm tròn
    long["q10_cqr_hour"] = rate - 0.1
    long["q90_cqr_hour"] = rate + 0.1
    long["rate"] = rate                      # cột thừa: app tự tính lại từ busy / capacity
    long["q10"] = rate - 0.2                 # cột thừa
    long.to_parquet(folder / "predictions_h24.parquet", index=False)

    days = pd.DataFrame({"day": pd.to_datetime(["2023-02-27"] * 2), "zone": data.zones[:2]})
    days["capacity"] = days["zone"].map(data.capacity)
    days["is_tight"] = [1, 0]
    days["tight_hours_last_7d"] = [5.0, 0.0]
    days["Model phân loại theo ngày"] = [0.87654321, 0.1]
    days["max_rate_yesterday"] = [0.9, 0.2]  # cột thừa
    days.to_parquet(folder / "alerts_daily.parquet", index=False)


@pytest.fixture
def demo_dir(tmp_path, fake_data):
    raw_dir, processed_dir, out_dir = tmp_path / "raw", tmp_path / "processed", tmp_path / "demo"
    write_raw_files(fake_data, raw_dir)
    write_fake_results(processed_dir, fake_data)
    make_demo(processed_dir, raw_dir, out_dir)
    return out_dir


def test_demo_keeps_only_columns_the_app_needs(demo_dir):
    predictions = pd.read_parquet(demo_dir / "predictions_h24.parquet")
    alerts = pd.read_parquet(demo_dir / "alerts_daily.parquet")
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert list(alerts.columns) == ALERT_COLUMNS


def test_demo_rounds_rates_to_three_decimals(demo_dir, fake_data):
    predictions = pd.read_parquet(demo_dir / "predictions_h24.parquet")
    first = predictions.iloc[0]
    expected = round(first["busy"] / first["capacity"] + 0.0123456, DECIMALS)
    assert first["q50"] == pytest.approx(expected, abs=1e-6)

    alerts = pd.read_parquet(demo_dir / "alerts_daily.parquet")
    assert alerts["Model phân loại theo ngày"].iloc[0] == pytest.approx(0.877, abs=1e-6)


def test_demo_busy_reads_back_same_as_raw_files(demo_dir, tmp_path):
    busy, capacity = load_demo_busy(demo_dir)
    original = load_urbanev(tmp_path / "raw")
    pd.testing.assert_frame_equal(busy, original.busy, check_freq=False)
    assert capacity.to_dict() == original.capacity.to_dict()


def test_zone_location_is_mean_of_its_stations():
    stations = pd.DataFrame({
        "TAZID": [101, 101, 202],
        "latitude": [22.0, 22.2, 23.0],
        "longitude": [114.0, 114.4, 115.0],
    })
    locations = zone_locations(stations)
    assert locations.loc["101", "latitude"] == pytest.approx(22.1)
    assert locations.loc["101", "longitude"] == pytest.approx(114.2)
    assert locations.loc["202", "latitude"] == pytest.approx(23.0)
