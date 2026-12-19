"""Dữ liệu giả có cùng định dạng UrbanEV, để test mà không cần tải dữ liệu thật."""

import pytest

from src.synthetic import make_synthetic_urbanev


@pytest.fixture(scope="session")
def fake_data():
    return make_synthetic_urbanev(n_zones=8, n_days=120, seed=0)
