"""Test giao diện Streamlit bằng AppTest (không cần trình duyệt).

Cần file data/processed/predictions_h24.parquet do `python -m src.run_backtest` tạo ra; chưa có thì bỏ qua.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_FILE = str(ROOT / "app" / "streamlit_app.py")
PREDICTIONS_PATH = ROOT / "data" / "processed" / "predictions_h24.parquet"

pytestmark = pytest.mark.skipif(not PREDICTIONS_PATH.exists(), reason="Chưa chạy python -m src.run_backtest")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_FILE, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def test_app_has_three_tabs(app):
    assert [tab.label for tab in app.tabs] == ["Ngày mai khu nào căng?", "Xem một khu", "Đặt thêm trụ"]


def test_changing_zone_and_piles_does_not_crash(app):
    app.selectbox[0].set_value(app.selectbox[0].options[3]).run()
    assert not app.exception
    app.slider[-1].set_value(100).run()
    assert not app.exception
