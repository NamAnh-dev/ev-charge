"""Giao diện EV Charge: xem dự báo, cảnh báo khu sắp căng, thử đặt thêm trụ.

Chạy (từ thư mục ev-charge):
    python -m streamlit run app/streamlit_app.py

Nếu chưa tải dữ liệu và chạy backtest, app dùng bộ demo nhỏ trong thư mục demo/ (cùng kết quả, đã làm gọn).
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
from src.demo import DEMO_DIR, load_demo_busy, zone_locations  # noqa: E402
from src.placement import compare_plans  # noqa: E402
from src.quality import FULL_RATE, stuck_full_mask  # noqa: E402

REAL_DIR = ROOT / "data" / "processed"
USE_DEMO = not (REAL_DIR / "predictions_h24.parquet").exists()   # chưa chạy backtest -> dùng bộ demo
DATA_DIR = DEMO_DIR if USE_DEMO else REAL_DIR
PREDICTIONS_PATH = DATA_DIR / "predictions_h24.parquet"
ALERTS_PATH = DATA_DIR / "alerts_daily.parquet"
STATIONS_PATH = ROOT / "data" / "raw" / "inf.csv"
MODEL_SCORE = "Model phân loại theo ngày"


@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(PREDICTIONS_PATH)


@st.cache_data
def load_alerts() -> pd.DataFrame:
    return pd.read_parquet(ALERTS_PATH)


@st.cache_resource
def load_busy() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Số trụ bận (giờ x khu), số trụ mỗi khu, và giờ nghi trạm hỏng."""
    if USE_DEMO:
        busy, capacity = load_demo_busy()
    else:
        data = load_urbanev()
        busy, capacity = data.busy, data.capacity
    return busy, capacity, stuck_full_mask(busy, capacity)


@st.cache_data
def load_zone_locations() -> pd.DataFrame | None:
    """Toạ độ mỗi khu để vẽ bản đồ; None nếu không có file."""
    if USE_DEMO:
        return pd.read_csv(DEMO_DIR / "zone_locations.csv", index_col=0, dtype={"zone": str})
    if STATIONS_PATH.exists():
        return zone_locations(pd.read_csv(STATIONS_PATH))
    return None


def tab_tomorrow() -> None:
    st.subheader("Tối nay: ngày mai khu nào sẽ căng?")
    st.caption(f"Căng = ít nhất 1 giờ có từ {FULL_RATE:.0%} trụ trở lên đang bận. Model phân loại theo ngày, "
               "chỉ dùng dữ liệu đến hết hôm trước. Không tính các ngày khu nghi ngừng hoạt động.")
    if not ALERTS_PATH.exists():
        st.info("Chưa có điểm cảnh báo. Chạy lại `python -m src.run_backtest`.")
        return
    alerts = load_alerts()
    days = sorted(alerts["day"].dt.date.unique())
    day = st.select_slider("Chọn ngày", options=days, value=days[len(days) // 2])
    k = st.slider("Mỗi ngày đội vận hành xử lý được bao nhiêu khu?", min_value=3, max_value=20, value=8)

    today = alerts[alerts["day"].dt.date == day].sort_values(MODEL_SCORE, ascending=False)
    warned = today.head(k)
    left, middle, right = st.columns(3)
    left.metric("Khu được cảnh báo", len(warned))
    middle.metric("Trong đó thật sự căng", int(warned["is_tight"].sum()))
    right.metric("Khu căng mà không được báo", int(today["is_tight"].sum() - warned["is_tight"].sum()))

    columns = [MODEL_SCORE, "is_tight", "tight_hours_last_7d", "capacity"]
    table = warned.set_index("zone")[columns].rename(columns={
        MODEL_SCORE: "Xác suất căng (model)",
        "is_tight": "Thật sự căng?",
        "tight_hours_last_7d": "Số giờ căng 7 ngày qua",
        "capacity": "Số trụ",
    })
    table["Thật sự căng?"] = table["Thật sự căng?"].map({1: "Có", 0: "Không"})
    st.dataframe(table.style.format({"Xác suất căng (model)": "{:.0%}", "Số giờ căng 7 ngày qua": "{:.0f}"}),
                 width="stretch")

    locations = load_zone_locations()
    if locations is not None:
        points = locations.join(warned.set_index("zone")[["capacity"]], how="inner").reset_index()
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

    rate = week["busy"] / capacity
    inside = ((rate >= week["q10_cqr_hour"]) & (rate <= week["q90_cqr_hour"])).mean()
    error = (week["busy"] - week["q50"] * capacity).abs().mean()
    st.write(f"Tuần này: sai trung bình **{error:.1f} trụ**, "
             f"giá trị thật nằm trong khoảng **{inside:.0%}** số giờ.")
    if week["stuck"].any():
        st.warning(f"Có {int(week['stuck'].sum())} giờ khu này đầy 100% liên tục, nghi trạm ngừng hoạt động.")


def tab_placement(predictions: pd.DataFrame) -> None:
    st.subheader("Có thêm trụ sạc, nên đặt ở đâu?")
    st.caption("Quyết định bằng 4 tuần trước tháng, chấm điểm bằng cả tháng đó. Không tính giờ trạm hỏng.")
    st.markdown(
        "- **Trụ đặt đúng chỗ**: % trụ mới nằm ở khu thật sự có giờ căng tháng đó (không cần giả định).\n"
        "- **Giảm được (lạc quan)**: giả định nhu cầu không đổi khi thêm trụ; khi khu đầy, "
        "dữ liệu không ghi lại khách phải bỏ đi, nên con số này đẹp hơn thực tế.\n"
        "- Thử kéo về **10 trụ**: cách chưa lọc trạm hỏng phí nhiều trụ vào khu đang hỏng."
    )
    busy, capacity, stuck = load_busy()
    month = st.radio("Tháng", sorted(predictions["fold"].unique()), horizontal=True)
    n_new = st.slider("Số trụ mới", min_value=10, max_value=200, value=10, step=10)

    start = pd.Timestamp(f"{month}-01")
    history = slice(start - pd.Timedelta(days=28), start - pd.Timedelta(hours=1))
    future = slice(start, start + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1))
    table, plans = compare_plans(busy.loc[history], stuck.loc[history],
                                 busy.loc[future], stuck.loc[future], capacity, n_new)
    percent = {"Trụ đặt đúng chỗ": "{:.0%}", "Giảm được (lạc quan)": "{:.0%}"}
    st.dataframe(table.style.format(percent), width="stretch")

    st.write("Các khu nhận nhiều trụ nhất:")
    compare = pd.DataFrame({
        "Chưa lọc trạm hỏng": plans["Theo lịch sử 4 tuần (chưa lọc trạm hỏng)"],
        "Đã lọc trạm hỏng": plans["Theo lịch sử 4 tuần (đã lọc trạm hỏng)"],
    })
    compare = compare[(compare > 0).any(axis=1)].sort_values("Đã lọc trạm hỏng", ascending=False)
    st.bar_chart(compare.head(15), stack=False)   # hai cột cạnh nhau, không chồng lên nhau


def main() -> None:
    st.set_page_config(page_title="EV Charge", layout="wide")
    st.title("EV Charge: trạm sạc nào sắp quá tải?")
    st.write("Dữ liệu UrbanEV: 275 khu, 17.532 trụ sạc công cộng ở Thâm Quyến (Trung Quốc), 9/2022 – 2/2023. "
             "**Không phải dữ liệu Việt Nam.**")
    if not PREDICTIONS_PATH.exists():
        st.error("Chưa có kết quả. Chạy lần lượt: `python -m src.download` rồi `python -m src.run_backtest`.")
        st.stop()
    if USE_DEMO:
        st.caption("Đang dùng bộ demo trong thư mục `demo/` (kết quả backtest đã làm gọn). "
                   "Muốn chạy lại từ đầu: `python -m src.download` rồi `python -m src.run_backtest`.")

    predictions = load_predictions()
    tomorrow, zone, placement = st.tabs(["Ngày mai khu nào căng?", "Xem một khu", "Đặt thêm trụ"])
    with tomorrow:
        tab_tomorrow()
    with zone:
        tab_zone(predictions)
    with placement:
        tab_placement(predictions)


main()
