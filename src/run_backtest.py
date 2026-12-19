"""Chạy toàn bộ: backtest 3 tháng, đo sai số, khoảng dự báo, cảnh báo, đặt trụ, so với Chronos-2.

Chạy (từ thư mục ev-charge):
    python -m src.run_backtest               # dữ liệu thật (cần chạy python -m src.download trước), ~15 phút
    python -m src.run_backtest --synthetic   # dữ liệu giả, chạy thử nhanh (số liệu KHÔNG có ý nghĩa)
    python -m src.run_backtest --reuse       # dùng lại dự báo đã lưu, chỉ tính lại bảng và biểu đồ

Kết quả (tự sinh, đừng sửa tay):
    reports/results.md                        toàn bộ số liệu
    reports/*.png                             biểu đồ
    data/processed/predictions_h*.parquet     dự báo của 3 tháng test (cho app Streamlit và --reuse)
    data/processed/alerts_daily.parquet       điểm cảnh báo theo (ngày, khu) (cho app)
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # vẽ ra file, không mở cửa sổ
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.alerts import alert_scores, compare_alerts, daily_table  # noqa: E402
from src.backtest import monthly_folds, run_fold  # noqa: E402
from src.data import load_urbanev  # noqa: E402
from src.features import HOLIDAYS, build_features, feature_columns  # noqa: E402
from src.metrics import coverage, mae, mean_width, rmse, wape  # noqa: E402
from src.model import feature_importance  # noqa: E402
from src.placement import add_rates, compare_plans  # noqa: E402
from src.quality import (  # noqa: E402
    describe_stuck,
    frozen_mask,
    full_run_lengths,
    stuck_full_mask,
    stuck_long,
    threshold_sensitivity,
)
from src.synthetic import make_synthetic_urbanev  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

HORIZONS = (24, 1)
POINT_MODELS = ["Giữ nguyên lúc dự báo", "Cùng giờ tuần trước", "TB cùng giờ 7 ngày", "LightGBM (P50)"]
INTERVALS = {
    "LightGBM P10-P90 gốc": ("q10", "q90"),
    "+ conformal, 1 margin chung": ("q10_cqr", "q90_cqr"),
    "+ conformal, margin theo giờ": ("q10_cqr_hour", "q90_cqr_hour"),
}
N_NEW_PILES = (10, 25, 100)
STUCK_COLUMNS = {"capacity": "Số trụ", "full_hours": "Giờ đầy 100%",
                 "stuck_hours": "Giờ nghi ngừng hoạt động"}
HISTORY_DAYS = 28


# ---------------------------------------------------------------- chạy model


def run_all_folds(data, horizon: int, params=None):
    """Backtest mọi fold cho một horizon. Trả về (bảng dự báo, model của fold cuối)."""
    table = build_features(data, horizon)
    results, models = [], None
    for fold in monthly_folds(table["time"]):
        print(f"  horizon {horizon} giờ, tháng test {fold.name} ...")
        result, models = run_fold(table, fold, horizon, feature_columns(horizon), params)
        results.append(result)
    predictions = pd.concat(results, ignore_index=True)
    predictions["LightGBM (P50)"] = predictions["q50"]
    return predictions, models


# ---------------------------------------------------------------- bảng số liệu


def point_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE (trụ) và WAPE của từng cách dự báo, kèm % cải thiện so với "giữ nguyên"."""
    busy, capacity = predictions["busy"], predictions["capacity"]
    rows = {}
    for name in POINT_MODELS:
        predicted = predictions[name] * capacity
        rows[name] = {"MAE (trụ)": mae(busy, predicted), "RMSE (trụ)": rmse(busy, predicted),
                      "WAPE": wape(busy, predicted)}
    table = pd.DataFrame(rows).T
    reference = table.loc["Giữ nguyên lúc dự báo", "MAE (trụ)"]
    table["Giảm MAE so với giữ nguyên"] = 1 - table["MAE (trụ)"] / reference
    return table


def mae_by_fold(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for fold, part in predictions.groupby("fold"):
        rows[fold] = {name: mae(part["busy"], part[name] * part["capacity"]) for name in POINT_MODELS}
    return pd.DataFrame(rows).T


def interval_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Độ phủ (mục tiêu 80%), độ phủ ở giờ tệ nhất trong ngày, độ rộng trung bình (trụ)."""
    rows = {}
    hours = predictions["time"].dt.hour
    for name, (low, high) in INTERVALS.items():
        inside = (predictions["rate"] >= predictions[low]) & (predictions["rate"] <= predictions[high])
        by_hour = inside.groupby(hours).mean()
        rows[name] = {
            "Độ phủ": inside.mean(),
            "Độ phủ giờ tệ nhất": by_hour.min(),
            "Giờ tệ nhất": int(by_hour.idxmin()),
            "Độ rộng TB (trụ)": mean_width(predictions[low] * predictions["capacity"],
                                            predictions[high] * predictions["capacity"]),
        }
    return pd.DataFrame(rows).T


def coverage_by_fold(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for fold, part in predictions.groupby("fold"):
        rows[fold] = {name: coverage(part["rate"], part[low], part[high])
                      for name, (low, high) in INTERVALS.items()}
    return pd.DataFrame(rows).T


def special_days_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Sai số ngày lễ so với ngày thường, và giờ dữ liệu đứng yên / trạm hỏng so với giờ bình thường."""
    is_holiday = predictions["time"].dt.normalize().isin(HOLIDAYS)
    normal_data = ~predictions["frozen"]
    groups = {
        "Ngày thường (giờ dữ liệu bình thường)": ~is_holiday & normal_data,
        "Ngày lễ: Tết dương lịch, Tết Nguyên đán (giờ dữ liệu bình thường)": is_holiday & normal_data,
        "Giờ dữ liệu bình thường": ~predictions["frozen"],
        "Giờ dữ liệu đứng yên >= 24 giờ (nghi điền bù)": predictions["frozen"],
        "Trong đó: giờ nghi trạm ngừng hoạt động (đầy 100%)": predictions["stuck"],
    }
    rows = {}
    for name, mask in groups.items():
        part = predictions[mask]
        if part.empty:
            continue
        rows[name] = {
            "Số (khu, giờ)": len(part),
            "MAE giữ nguyên": mae(part["busy"], part["Giữ nguyên lúc dự báo"] * part["capacity"]),
            "MAE LightGBM": mae(part["busy"], part["q50"] * part["capacity"]),
            "Độ phủ conformal theo giờ": coverage(part["rate"], part["q10_cqr_hour"], part["q90_cqr_hour"]),
        }
    return pd.DataFrame(rows).T


def chronos_table(predictions: pd.DataFrame, horizon: int) -> pd.DataFrame | None:
    """So LightGBM với Chronos-2 trên cùng các (khu, giờ) của tháng đã chạy Chronos."""
    rows, found = {}, False
    for path in sorted(PROCESSED_DIR.glob("chronos_*.parquet")):
        chronos = pd.read_parquet(path)
        chronos = chronos[chronos["horizon"] == horizon].drop(columns=["horizon"])
        merged = predictions.merge(chronos, on=["time", "zone"], suffixes=("", "_chronos"))
        if merged.empty:
            continue
        found = True
        month = path.stem.replace("chronos_", "")
        capacity, busy = merged["capacity"], merged["busy"]
        candidates = {
            "Giữ nguyên lúc dự báo": (merged["Giữ nguyên lúc dự báo"], None, None),
            "LightGBM (P50, khoảng conformal theo giờ)": (merged["q50"], merged["q10_cqr_hour"],
                                                          merged["q90_cqr_hour"]),
            "Chronos-2 zero-shot (P50, khoảng P10-P90)": (merged["q50_chronos"], merged["q10_chronos"],
                                                          merged["q90_chronos"]),
            # hai model sai theo kiểu khác nhau, nên lấy trung bình thường tốt hơn từng model
            "Trung bình LightGBM và Chronos-2 (P50)": ((merged["q50"] + merged["q50_chronos"]) / 2,
                                                       None, None),
        }
        for name, (point, low, high) in candidates.items():
            row = {"MAE (trụ)": mae(busy, point * capacity), "RMSE (trụ)": rmse(busy, point * capacity)}
            if low is not None:
                row["Độ phủ P10-P90"] = coverage(merged["rate"], low, high)
                row["Độ rộng TB (trụ)"] = mean_width(low * capacity, high * capacity)
            rows[f"{name} [{month}]"] = row
    return pd.DataFrame(rows).T if found else None


def placement_summary(data, stuck_wide: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    """Với mỗi tháng test: quyết định đặt trụ bằng 4 tuần trước đó, chấm điểm bằng cả tháng.

    Cộng số đếm của các tháng lại rồi mới tính tỉ lệ, cho từng số trụ mới trong N_NEW_PILES.
    """
    rows = []
    for n_new in N_NEW_PILES:
        total = None
        for name in months:
            start = pd.Timestamp(f"{name}-01")
            end = start + pd.offsets.MonthBegin(1)
            history = slice(start - pd.Timedelta(days=HISTORY_DAYS), start - pd.Timedelta(hours=1))
            future = slice(start, end - pd.Timedelta(hours=1))
            table, _ = compare_plans(data.busy.loc[history], stuck_wide.loc[history],
                                     data.busy.loc[future], stuck_wide.loc[future], data.capacity, n_new)
            counts = table.drop(columns=["Trụ đặt đúng chỗ", "Giảm được (lạc quan)"])
            total = counts if total is None else total + counts
        total = add_rates(total)
        total.index = [f"{n_new} trụ mỗi tháng: {plan}" for plan in total.index]
        rows.append(total.drop(index=f"{n_new} trụ mỗi tháng: Không thêm trụ"))
    return pd.concat(rows)


# ---------------------------------------------------------------- biểu đồ


def plot_mae_by_hour(predictions: pd.DataFrame, path: Path) -> None:
    hours = predictions["time"].dt.hour
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in ["Giữ nguyên lúc dự báo", "TB cùng giờ 7 ngày", "LightGBM (P50)"]:
        error = (predictions["busy"] - predictions[name] * predictions["capacity"]).abs()
        ax.plot(error.groupby(hours).mean(), marker="o", label=name)
    ax.set_xlabel("Giờ trong ngày")
    ax.set_ylabel("MAE (số trụ)")
    ax.set_title("Sai số dự báo trước 24 giờ theo giờ trong ngày (giờ dữ liệu bình thường)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_coverage_by_hour(predictions: pd.DataFrame, path: Path) -> None:
    hours = predictions["time"].dt.hour
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, (low, high) in INTERVALS.items():
        inside = (predictions["rate"] >= predictions[low]) & (predictions["rate"] <= predictions[high])
        ax.plot(inside.groupby(hours).mean() * 100, marker="o", label=name)
    ax.axhline(80, color="black", linestyle="--", linewidth=1, label="Mục tiêu 80%")
    ax.set_xlabel("Giờ trong ngày")
    ax.set_ylabel("% giờ giá trị thật nằm trong khoảng")
    ax.set_title("Độ phủ của khoảng dự báo P10-P90, theo giờ trong ngày")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_example_zone(predictions: pd.DataFrame, path: Path) -> str:
    """Một khu lớn, một tuần trong tháng test cuối: giá trị thật, P50, khoảng conformal."""
    last = predictions[predictions["fold"] == predictions["fold"].max()]
    zone = last.groupby("zone")["capacity"].first().idxmax()
    part = last[last["zone"] == zone].sort_values("time")
    part = part[part["time"] < part["time"].min() + pd.Timedelta(days=7)]
    capacity = part["capacity"].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(part["time"], part["q10_cqr_hour"] * capacity, part["q90_cqr_hour"] * capacity,
                    alpha=0.25, label="Khoảng dự báo 80% (conformal)")
    ax.plot(part["time"], part["q50"] * capacity, label="Dự báo P50")
    ax.plot(part["time"], part["busy"], color="black", linewidth=1, label="Thực tế")
    ax.axhline(0.9 * capacity, color="red", linestyle="--", linewidth=1, label="Ngưỡng căng (90%)")
    ax.set_ylabel("Số trụ đang bận")
    ax.set_title(f"Khu {zone} ({capacity} trụ): dự báo trước 24 giờ, 1 tuần")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(zone)


# ---------------------------------------------------------------- báo cáo


PERCENT_COLUMNS = {"% giờ đầy", "WAPE", "Giảm MAE so với giữ nguyên", "Độ phủ", "Độ phủ giờ tệ nhất",
                   "Trụ đặt đúng chỗ", "Giảm được (lạc quan)", "Độ phủ P10-P90", "Độ phủ conformal theo giờ"}


def markdown(table: pd.DataFrame, digits: int = 2, percent: bool = False) -> str:
    """Bảng markdown dễ đọc: cột tỉ lệ in dạng %, cột số nguyên in không có phần thập phân."""
    shown = table.copy().astype(object)
    for column in table.columns:
        values = pd.to_numeric(table[column], errors="coerce")
        if percent or column in PERCENT_COLUMNS or column.startswith(("Precision", "Recall")):
            shown[column] = [f"{v:.1%}" if pd.notna(v) else "" for v in values]
        elif values.notna().all() and (values % 1 == 0).all():
            shown[column] = [f"{int(v):,}" for v in values]
        else:
            shown[column] = [f"{v:.{digits}f}" if pd.notna(v) else "" for v in values]
    return shown.to_markdown()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="dùng dữ liệu giả để chạy thử nhanh")
    parser.add_argument("--reuse", action="store_true", help="dùng lại dự báo đã lưu (bỏ qua bước train)")
    args = parser.parse_args()

    if args.synthetic:
        data = make_synthetic_urbanev(n_zones=20, n_days=181, seed=0)
        reports_dir = ROOT / "reports" / "synthetic"
        params = {"n_estimators": 100}
    else:
        data = load_urbanev()
        reports_dir = ROOT / "reports"
        params = None
    reports_dir.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    stuck_wide = stuck_full_mask(data.busy, data.capacity)
    stuck = stuck_long(data.busy, data.capacity)
    frozen_wide = frozen_mask(data.busy)
    frozen = frozen_wide.reset_index().melt(id_vars="time", var_name="zone", value_name="frozen")

    lines = ["# Kết quả EV Charge (tự sinh bởi `python -m src.run_backtest`, đừng sửa tay)", ""]
    if args.synthetic:
        lines += ["> **DỮ LIỆU GIẢ**: chỉ để kiểm tra code chạy được. Các con số dưới đây KHÔNG có ý nghĩa.",
                  ""]
    lines += [
        f"Dữ liệu: {len(data.zones)} khu, {int(data.capacity.sum()):,} trụ, "
        f"{data.busy.index[0]:%d/%m/%Y} – {data.busy.index[-1]:%d/%m/%Y}, theo giờ.",
        "Backtest: mỗi tháng test (12/2022, 1/2023, 2/2023) dùng model train trên dữ liệu trước đó, "
        "14 ngày ngay trước tháng test để hiệu chỉnh conformal.",
        "",
        "## 1. Chất lượng dữ liệu: giờ 'đầy' đáng ngờ",
        "",
    ]
    full_hours = int(data.busy.ge(data.capacity, axis=1).sum().sum())
    stuck_hours = int(stuck_wide.sum().sum())
    summary = describe_stuck(data.busy, data.capacity)
    lines += [
        f"- Tổng số (khu, giờ) đầy 100%: {full_hours:,}",
        f"- Trong đó thuộc chuỗi đầy liên tục >= 24 giờ (nghi trạm ngừng hoạt động): {stuck_hours:,} "
        f"({stuck_hours / max(full_hours, 1):.0%}), nằm ở {int((summary['stuck_hours'] > 0).sum())} khu.",
        "",
        markdown(summary.head(10).rename(columns=STUCK_COLUMNS)),
        "",
    ]
    runs = full_run_lengths(data.busy, data.capacity)
    labels = ["1 giờ", "2-3 giờ", "4-12 giờ", "13-23 giờ", "24-48 giờ", "49-168 giờ", "> 1 tuần"]
    buckets = pd.cut(runs, [0, 1, 3, 12, 23, 48, 168, np.inf], labels=labels)
    lines += [
        "Bằng chứng: các lần đầy hoặc rất ngắn (đông khách giờ cao điểm), hoặc kéo dài nhiều ngày (hỏng); "
        "rất ít lần nằm giữa, nên ngưỡng 12, 24 hay 48 giờ cho kết luận gần như nhau.",
        "",
        markdown(buckets.value_counts(sort=False).rename_axis("Độ dài").to_frame("Số lần đầy liên tục")),
        "",
        markdown(threshold_sensitivity(data.busy, data.capacity)),
        "",
        "### Dữ liệu 'đứng yên': số trụ bận không đổi suốt >= 24 giờ",
        "",
        f"{int(frozen_wide.sum().sum()):,} (khu, giờ) = {frozen_wide.to_numpy().mean():.1%} dữ liệu, "
        f"ở {int(frozen_wide.any().sum())} khu, ở mọi mức (kể cả 0). Ngoài đời gần như không thể; "
        "nhóm tác giả "
        "ghi rằng giá trị thiếu được điền bằng giá trị trước đó, nên đây nhiều khả năng là lúc mất dữ liệu. "
        "Trên các giờ này, 'giữ nguyên' đúng gần như tuyệt đối, nên bảng chính ở mục 2 chỉ chấm trên "
        "**giờ dữ liệu bình thường** (bảng 'mọi giờ' để đối chiếu).",
        "",
        markdown(frozen_wide.mean(axis=1).groupby(frozen_wide.index.to_period("M")).mean()
                 .rename_axis("Tháng").to_frame("% (khu, giờ) đứng yên"), percent=True),
        "",
    ]

    saved = {}
    for horizon in HORIZONS:
        cache = PROCESSED_DIR / f"predictions_h{horizon}.parquet"
        importance_path = PROCESSED_DIR / f"importance_h{horizon}.csv"
        if args.reuse and cache.exists() and not args.synthetic:
            predictions = pd.read_parquet(cache)
            importance = pd.read_csv(importance_path, index_col=0)
        else:
            predictions, models = run_all_folds(data, horizon, params)
            predictions = predictions.merge(stuck, on=["time", "zone"], how="left")
            predictions["stuck"] = predictions["stuck"].fillna(False).astype(bool)
            importance = feature_importance(models[0.5], feature_columns(horizon)).to_frame("% độ lợi (gain)")
            if not args.synthetic:
                predictions.to_parquet(cache, index=False)
                importance.to_csv(importance_path)
        predictions = predictions.drop(columns=["frozen"], errors="ignore").merge(
            frozen, on=["time", "zone"], how="left")
        predictions["frozen"] = predictions["frozen"].fillna(False).astype(bool)
        saved[horizon] = predictions
        clean = predictions[~predictions["frozen"]]

        lines += [f"## 2.{HORIZONS.index(horizon) + 1}. Dự báo trước {horizon} giờ", ""]
        lines += ["### Dự báo điểm, giờ dữ liệu bình thường (cả 3 tháng test)", "",
                  markdown(point_table(clean)), ""]
        lines += ["### Dự báo điểm, mọi giờ (kể cả dữ liệu đứng yên)", "",
                  markdown(point_table(predictions)), ""]
        lines += ["### MAE (trụ) theo tháng test, giờ bình thường", "", markdown(mae_by_fold(clean)), ""]
        lines += ["### Khoảng dự báo 80% (P10-P90), giờ bình thường", "", markdown(interval_table(clean)), ""]
        lines += ["### Độ phủ theo tháng test, giờ bình thường", "",
                  markdown(coverage_by_fold(clean), percent=True), ""]

        chronos = chronos_table(clean, horizon)
        if chronos is not None:
            lines += ["### So với model nền tảng Chronos-2 (không train)", "", markdown(chronos), ""]

        if horizon == 24:
            lines += ["### Ngày lễ, dữ liệu đứng yên, trạm hỏng", "",
                      markdown(special_days_table(predictions)), ""]
            lines += ["### Đặc trưng quan trọng (model P50, tháng test cuối)", "",
                      markdown(importance, 1), ""]

            plot_mae_by_hour(clean, reports_dir / "mae_by_hour.png")
            plot_coverage_by_hour(clean, reports_dir / "coverage_by_hour.png")
            zone = plot_example_zone(predictions, reports_dir / "example_zone.png")
            lines += ["![MAE theo giờ](mae_by_hour.png)", "", "![Độ phủ theo giờ](coverage_by_hour.png)", "",
                      f"![Ví dụ khu {zone}](example_zone.png)", ""]

    months = sorted(saved[24]["fold"].unique())
    scored = alert_scores(daily_table(data, stuck_wide, frozen_wide), months, hourly_predictions=saved[24])
    lines += ["## 3. Cảnh báo: tối nay dự báo khu nào ngày mai sẽ căng (>= 90% trụ bận ít nhất 1 giờ)", "",
              f"Mỗi tháng test train lại model phân loại trên các ngày trước đó. Trung bình "
              f"{scored.groupby('day')['is_tight'].sum().mean():.1f} khu căng mỗi ngày. "
              "k = số khu được cảnh báo mỗi ngày. Không tính các ngày khu nghi ngừng hoạt động hoặc "
              "dữ liệu đứng yên.", "",
              markdown(compare_alerts(scored)), ""]

    lines += ["## 4. Có thêm trụ, đặt ở đâu?", "",
              f"Quyết định dựa trên {HISTORY_DAYS} ngày trước mỗi tháng test, chấm điểm bằng cả tháng đó "
              "(các cột đếm là tổng của 3 tháng). Không tính giờ trạm hỏng. 'Trụ đặt đúng chỗ' = % trụ mới "
              "nằm ở khu thật sự có giờ căng tháng đó, không cần giả định; 'Giảm được' giả định nhu cầu "
              "không đổi khi thêm trụ và dữ liệu bị cắt ngọn khi đầy, nên lạc quan.", "",
              markdown(placement_summary(data, stuck_wide, months)), ""]

    (reports_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    if not args.synthetic:
        scored.to_parquet(PROCESSED_DIR / "alerts_daily.parquet", index=False)
    print(f"Xong. Xem {reports_dir / 'results.md'}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
