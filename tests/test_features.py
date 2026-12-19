import numpy as np
import pandas as pd
import pytest

from src.features import build_features, feature_columns, lag_hours, neighbor_mean, price_lag


def test_lag_hours_never_smaller_than_horizon():
    assert lag_hours(1) == [1, 24, 48, 168]
    assert lag_hours(24) == [24, 48, 168]
    assert all(lag >= 30 for lag in lag_hours(30))


def test_price_lag_is_a_whole_number_of_days_known_in_advance():
    assert price_lag(1) == 24
    assert price_lag(24) == 24
    assert price_lag(25) == 48


@pytest.mark.parametrize("horizon", [1, 24])
def test_build_features_has_all_columns_without_missing_values(fake_data, horizon):
    table = build_features(fake_data, horizon)
    columns = feature_columns(horizon)
    assert set(columns) <= set(table.columns)
    assert not table[columns].isna().any().any()
    # bỏ đúng tuần đầu (chưa đủ lịch sử)
    assert table["time"].min() == fake_data.busy.index[0] + pd.Timedelta(hours=168 + horizon)


def test_lag_feature_equals_value_horizon_hours_before(fake_data):
    table = build_features(fake_data, horizon=24)
    row = table.iloc[100]
    before = row["time"] - pd.Timedelta(hours=24)
    expected = fake_data.busy.loc[before, row["zone"]] / fake_data.capacity[row["zone"]]
    assert row["rate_lag_24h"] == pytest.approx(expected)


@pytest.mark.parametrize("horizon", [1, 24])
def test_features_do_not_use_the_future(fake_data, horizon):
    """Đổi toàn bộ dữ liệu SAU thời điểm ra dự báo: đặc trưng không được thay đổi."""
    table = build_features(fake_data, horizon)
    target_time = table["time"].iloc[len(table) // 3]
    origin = target_time - pd.Timedelta(hours=horizon)

    changed = make_copy(fake_data)
    future = changed.busy.index > origin
    changed.busy.loc[future] = 0
    changed.e_price.loc[future] = 99.0
    changed.s_price.loc[future] = 99.0

    columns = feature_columns(horizon)
    before = table[table["time"] == target_time][columns].reset_index(drop=True)
    after_table = build_features(changed, horizon)
    after = after_table[after_table["time"] == target_time][columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_neighbor_mean_uses_only_adjacent_zones():
    rate = pd.DataFrame({"a": [0.2], "b": [0.4], "c": [1.0]})
    adjacency = pd.DataFrame([[0, 1, 0], [1, 0, 1], [0, 1, 0]], index=list("abc"), columns=list("abc"))
    result = neighbor_mean(rate, adjacency)
    assert result.loc[0, "a"] == pytest.approx(0.4)
    assert result.loc[0, "b"] == pytest.approx(0.6)


def test_neighbor_mean_is_nan_for_isolated_zone():
    rate = pd.DataFrame({"a": [0.2], "b": [0.4]})
    adjacency = pd.DataFrame([[0, 0], [0, 0]], index=["a", "b"], columns=["a", "b"])
    assert np.isnan(neighbor_mean(rate, adjacency).loc[0, "a"])


def make_copy(data):
    from src.data import UrbanEV

    return UrbanEV(
        busy=data.busy.copy(),
        e_price=data.e_price.copy(),
        s_price=data.s_price.copy(),
        capacity=data.capacity.copy(),
        adjacency=data.adjacency.copy(),
    )
