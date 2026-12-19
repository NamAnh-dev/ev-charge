"""Giao diện EV Charge: xem dự báo, cảnh báo khu sắp căng, thử đặt thêm trụ.

Chạy (từ thư mục ev-charge, sau khi đã chạy python -m src.run_backtest):
    python -m streamlit run app/streamlit_app.py

Mọi dự báo ở đây là kết quả backtest (model chưa thấy tháng đó), trên dữ liệu Thâm Quyến 2022-2023.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # để import được src/ khi chạy bằng streamlit

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.data import load_urbanev  # noqa: E402
from src.placement import compare_plans  # noqa: E402
from src.quality import FULL_RATE, stuck_full_mask  # noqa: E402

PREDICTIONS_PATH = ROOT / "data" / "processed" / "predictions_h24.parquet"
STATIONS_PATH = ROOT / "data" / "raw" / "inf.csv"


@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(PREDICTIONS_PATH)


@st.cache_resource
def load_data():
    data = load_urbanev()
    return data, stuck_full_mask(data.busy, data.capacity)


@st.cache_data
def zone_locations() -> pd.DataFrame:
    """Toạ độ mỗi khu = trung bình toạ độ các trạm trong khu (để vẽ bản đồ)."""
    stations = pd.read_csv(STATIONS_PATH)
    stations["zone"] = stations["TAZID"].astype(str)
    return stations.groupby("zone")[["latitude", "longitude"]].mean()


def tab_tomorrow(predictions: pd.DataFrame) -> None:
    st.subheader("Ngày mai khu nào sẽ căng?")
    st.caption(f"Căng = từ {FULL_RATE:.0%} trụ trở lên đang bận. Dự báo được làm trước 24 giờ.")
    days = sorted(predictions["time"].dt.date.unique())
    day = st.select_slider("Chọn ngày", options=days, value=days[len(days) // 2])

    today = predictions[(predictions["time"].dt.date == day) & ~predictions["stuck"]]
    by_zone = today.groupby("zone").agg(
        capacity=("capacity", "first"),
        forecast_tight_hours=("q90_cqr_hour", lambda q: int((q >= FULL_RATE).sum())),
        actual_tight_hours=("rate", lambda r: int((r >= FULL_RATE).sum())),
        peak_p90=("q90_cqr_hour", "max"),
    )
    warned = by_zone[by_zone["forecast_tight_hours"] > 0].sort_values("forecast_tight_hours", ascending=False)

    left, middle, right = st.columns(3)
    left.metric("Khu được cảnh báo", len(warned))
    middle.metric("Trong đó thật sự căng", int((warned["actual_tight_hours"] > 0).sum()))
    right.metric("Khu căng mà không được báo",
                 int(((by_zone["actual_tight_hours"] > 0) & (by_zone["forecast_tight_hours"] == 0)).sum()))

    table = warned.rename(columns={
        "capacity": "Số trụ",
        "forecast_tight_hours": "Số giờ dự báo căng (P90)",
        "actual_tight_hours": "Số giờ căng thật",
        "peak_p90": "P90 cao nhất",
    })
    st.dataframe(table.style.format({"P90 cao nhất": "{:.0%}"}), width="stretch")

    if STATIONS_PATH.exists() and not warned.empty:
        points = zone_locations().join(warned, how="inner").reset_index()
        points["size"] = 200 + 30 * points["capacity"]
        st.map(points, latitude="latitude", longitude="longitude", size="size")


def tab_zone(predictions: pd.DataFrame) -> None:
    st.subheader("Dự báo của một khu")
    zones = predictions.groupby("zone")["capacity"].first().sort_values(ascending=False)
    zone = st.selectbox("Khu (xếp theo số trụ)", zones.index, format_func=lambda z: f"{z} ({zones[z]} trụ)")
    part = predictions[predictions["zone"] == zone].sort_values("time")
    start = st.date_input("Bắt đầu từ ngày", part["time"].min().date(),
                          min_value=part["time"].min().date(), max_value=part["time"].max().date())
    week_start = pd.Timestamp(start)
    week = part[(part["time"] >= week_start) & (part["time"] < week_start + pd.Timedelta(days=7))]
    if week.empty:
        st.info("Không có dữ liệu trong tuần này.")
        return

    capacity = int(week["capacity"].iloc[0])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(week["time"], week["q10_cqr_hour"] * capacity, week["q90_cqr_hour"] * capacity,
                    alpha=0.25, label="Khoảng dự báo 80%")
    ax.plot(week["time"], week["q50"] * capacity, label="Dự báo P50")
    ax.plot(week["time"], week["busy"], color="black", linewidth=1, label="Thực tế")
    ax.axhline(FULL_RATE * capacity, color="red", linestyle="--", linewidth=1, label="Ngưỡng căng")
    ax.set_ylabel("Số trụ đang bận")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    inside = ((week["rate"] >= week["q10_cqr_hour"]) & (week["rate"] <= week["q90_cqr_hour"])).mean()
    error = (week["busy"] - week["q50"] * capacity).abs().mean()
    st.write(f"Tuần này: sai trung bình **{error:.1f} trụ**, "
             f"giá trị thật nằm trong khoảng **{inside:.0%}** số giờ.")
    if week["stuck"].any():
        st.warning(f"Có {int(week['stuck'].sum())} giờ khu này đầy 100% liên tục, nghi trạm ngừng hoạt động.")


def tab_placement(predictions: pd.DataFrame) -> None:
    st.subheader("Có thêm trụ sạc, nên đặt ở đâu?")
    st.caption("Quyết định bằng 4 tuần trước tháng, chấm điểm bằng số giờ căng trong cả tháng đó. "
               "Giả định nhu cầu không đổi khi thêm trụ.")
    data, stuck = load_data()
    month = st.radio("Tháng", sorted(predictions["fold"].unique()), horizontal=True)
    n_new = st.slider("Số trụ mới", min_value=20, max_value=300, value=100, step=20)

    start = pd.Timestamp(f"{month}-01")
    history = slice(start - pd.Timedelta(days=28), start - pd.Timedelta(hours=1))
    future = slice(start, start + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1))
    table, plans = compare_plans(data.busy.loc[history], stuck.loc[history],
                                 data.busy.loc[future], stuck.loc[future], data.capacity, n_new)
    st.dataframe(table.style.format({"Giảm được": "{:.0%}"}), width="stretch")

    st.write("Các khu nhận nhiều trụ nhất:")
    compare = pd.DataFrame({
        "Chưa lọc trạm hỏng": plans["Theo lịch sử 4 tuần (chưa lọc trạm hỏng)"],
        "Đã lọc trạm hỏng": plans["Theo lịch sử 4 tuần (đã lọc trạm hỏng)"],
    })
    compare = compare[(compare > 0).any(axis=1)].sort_values("Đã lọc trạm hỏng", ascending=False)
    st.bar_chart(compare.head(15))


def main() -> None:
    st.set_page_config(page_title="EV Charge", layout="wide")
    st.title("EV Charge: trạm sạc nào sắp quá tải?")
    st.write("Dữ liệu UrbanEV: 275 khu, 17.532 trụ sạc công cộng ở Thâm Quyến (Trung Quốc), 9/2022 – 2/2023. "
             "**Không phải dữ liệu Việt Nam.**")
    if not PREDICTIONS_PATH.exists():
        st.error("Chưa có kết quả. Chạy lần lượt: `python -m src.download` rồi `python -m src.run_backtest`.")
        st.stop()

    predictions = load_predictions()
    tomorrow, zone, placement = st.tabs(["Ngày mai khu nào căng?", "Xem một khu", "Đặt thêm trụ"])
    with tomorrow:
        tab_tomorrow(predictions)
    with zone:
        tab_zone(predictions)
    with placement:
        tab_placement(predictions)


main()
