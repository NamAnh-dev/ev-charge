import pandas as pd

from src.run_backtest import markdown, point_table


def make_predictions():
    return pd.DataFrame({
        "busy": [10, 20],
        "capacity": [20, 40],
        "Giữ nguyên lúc dự báo": [0.4, 0.4],      # dự báo 8 và 16 trụ -> sai 2 và 4
        "Cùng giờ tuần trước": [0.5, 0.5],        # dự báo 10 và 20 trụ -> đúng
        "TB cùng giờ 7 ngày": [0.5, 0.45],
        "LightGBM (P50)": [0.45, 0.5],
    })


def test_point_table_errors_are_in_piles():
    table = point_table(make_predictions())
    assert table.loc["Giữ nguyên lúc dự báo", "MAE (trụ)"] == 3.0
    assert table.loc["Cùng giờ tuần trước", "MAE (trụ)"] == 0.0
    assert table.loc["Cùng giờ tuần trước", "Giảm MAE so với giữ nguyên"] == 1.0


def test_markdown_formats_percent_and_integer_columns():
    table = pd.DataFrame({"Precision": [0.1234], "Số trụ": [12.0], "MAE (trụ)": [2.345]}, index=["a"])
    text = markdown(table)
    assert "12.3%" in text           # cột tỉ lệ -> %
    assert "2.35" in text            # cột số thực -> 2 chữ số thập phân
    assert "12.00" not in text       # cột số nguyên -> không có phần thập phân
