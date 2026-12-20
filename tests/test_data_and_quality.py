import numpy as np
import pandas as pd
import pytest

from src.data import load_urbanev, read_adjacency, to_long, zone_capacity
from src.quality import (
    describe_stuck,
    frozen_mask,
    full_run_lengths,
    run_lengths,
    stuck_full_mask,
    threshold_sensitivity,
)
from src.synthetic import make_synthetic_urbanev, write_raw_files


def test_load_urbanev_reads_files_written_in_original_format(tmp_path, fake_data):
    write_raw_files(fake_data, tmp_path)
    loaded = load_urbanev(tmp_path)

    assert loaded.zones == fake_data.zones
    pd.testing.assert_frame_equal(loaded.busy, fake_data.busy, check_freq=False)
    # inf.csv chia mỗi khu thành 2 trạm: sức chứa phải được cộng lại đúng
    assert loaded.capacity.tolist() == fake_data.capacity.tolist()
    # đường chéo của ma trận kề phải bị bỏ
    assert np.diag(loaded.adjacency.to_numpy()).sum() == 0


def test_load_urbanev_without_files_gives_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.download"):
        load_urbanev(tmp_path)


def test_load_urbanev_rejects_busy_above_capacity(tmp_path, fake_data):
    write_raw_files(fake_data, tmp_path)
    occupancy = pd.read_csv(tmp_path / "occupancy.csv", index_col=0)
    occupancy.iloc[5, 0] = 10_000
    occupancy.to_csv(tmp_path / "occupancy.csv")
    with pytest.raises(ValueError, match="lớn hơn tổng số trụ"):
        load_urbanev(tmp_path)


def test_zone_capacity_sums_stations_by_zone():
    stations = pd.DataFrame({"TAZID": [7, 7, 9], "charge_count": [3, 4, 10]})
    capacity = zone_capacity(stations)
    assert capacity.to_dict() == {"7": 7, "9": 10}


def test_read_adjacency_removes_diagonal(tmp_path):
    pd.DataFrame([[1, 1], [1, 1]], columns=["a", "b"]).to_csv(tmp_path / "adj.csv", index=False)
    adjacency = read_adjacency(tmp_path / "adj.csv")
    assert adjacency.loc["a", "a"] == 0 and adjacency.loc["a", "b"] == 1


def test_to_long_has_one_row_per_hour_and_zone(fake_data):
    long = to_long(fake_data)
    assert len(long) == fake_data.busy.size
    row = long.iloc[30]
    assert row["busy"] == fake_data.busy.loc[row["time"], row["zone"]]
    assert row["rate"] == pytest.approx(row["busy"] / fake_data.capacity[row["zone"]])


def test_synthetic_data_is_reproducible_and_valid():
    first = make_synthetic_urbanev(n_zones=3, n_days=10, seed=1)
    second = make_synthetic_urbanev(n_zones=3, n_days=10, seed=1)
    pd.testing.assert_frame_equal(first.busy, second.busy)
    assert (first.busy.le(first.capacity, axis=1)).all().all()
    assert (first.busy >= 0).all().all()


def test_run_lengths():
    flags = pd.Series([False, True, True, True, False, True])
    assert run_lengths(flags).tolist() == [0, 3, 3, 3, 0, 1]


def test_stuck_full_mask_flags_only_long_full_runs():
    times = pd.date_range("2022-09-01", periods=40, freq="h")
    busy = pd.DataFrame({"a": [5] * 40, "b": [2] * 40}, index=times)
    busy.iloc[0:30, 0] = 10          # khu a đầy 30 giờ liền -> nghi ngừng hoạt động
    busy.iloc[35:38, 0] = 10         # đầy 3 giờ -> bình thường (giờ cao điểm)
    capacity = pd.Series({"a": 10, "b": 4})

    stuck = stuck_full_mask(busy, capacity, min_hours=24)
    assert stuck["a"].sum() == 30
    assert not stuck["a"].iloc[35:38].any()
    assert stuck["b"].sum() == 0

    summary = describe_stuck(busy, capacity, min_hours=24)
    assert summary.loc["a", "full_hours"] == 33 and summary.loc["a", "stuck_hours"] == 30
    assert "b" not in summary.index


def test_full_run_lengths_counts_each_run_once():
    times = pd.date_range("2022-09-01", periods=10, freq="h")
    busy = pd.DataFrame({"a": [4, 4, 1, 4, 1, 4, 4, 4, 1, 1], "b": [1] * 10}, index=times)
    lengths = full_run_lengths(busy, pd.Series({"a": 4, "b": 4}))
    assert sorted(lengths.tolist()) == [1, 2, 3]


def test_threshold_sensitivity_flags_fewer_hours_for_stricter_threshold():
    times = pd.date_range("2022-09-01", periods=60, freq="h")
    busy = pd.DataFrame({"a": [5] * 60}, index=times)
    busy.iloc[0:30, 0] = 10              # đầy 30 giờ liền
    busy.iloc[40:45, 0] = 10             # đầy 5 giờ liền
    table = threshold_sensitivity(busy, pd.Series({"a": 10}), thresholds=(3, 24, 48))
    assert table["Giờ bị coi là hỏng"].tolist() == [35, 30, 0]


def test_frozen_mask_flags_long_unchanged_runs_at_any_level():
    times = pd.date_range("2022-09-01", periods=60, freq="h")
    values = list(range(10)) + [7] * 31 + list(range(19))     # đứng yên ở mức 7 trong 31 giờ
    busy = pd.DataFrame({"a": values}, index=times)
    frozen = frozen_mask(busy, min_hours=24)
    assert frozen["a"].sum() == 30                             # 30 giờ "không đổi so với giờ trước"
    assert not frozen["a"].iloc[:10].any()
