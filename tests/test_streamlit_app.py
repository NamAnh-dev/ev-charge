"""Test giao diện Streamlit bằng AppTest (không cần trình duyệt).

Có kết quả backtest thật (data/processed/) thì test trên đó; chưa có (vd. trên CI) thì test trên
bộ demo trong demo/.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_FILE = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_FILE, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def test_app_has_three_tabs(app):
    assert [tab.label for tab in app.tabs] == ["Ngày mai khu nào căng?", "Xem một khu", "Đặt thêm trụ"]


def test_alert_tab_shows_three_numbers(app):
    labels = [metric.label for metric in app.metric]
    assert labels == ["Khu được cảnh báo", "Trong đó thật sự căng", "Khu căng mà không được báo"]


def test_changing_zone_and_piles_does_not_crash(app):
    app.selectbox[0].set_value(app.selectbox[0].options[3]).run()
    assert not app.exception
    app.slider[-1].set_value(100).run()
    assert not app.exception
