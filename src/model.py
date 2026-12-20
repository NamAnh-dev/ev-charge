"""Model dự báo: baseline đơn giản và LightGBM phân vị (quantile).

Vì sao train MỘT model chung cho cả 275 khu mà không train 275 model riêng?
    - mỗi khu chỉ có vài nghìn giờ dữ liệu, model chung học được quy luật chung từ mọi khu
    - dùng được cho khu mới mở (model không cần biết tên khu)
    Để các khu to nhỏ khác nhau so được với nhau, model dự báo TỈ LỆ trụ bận (0 đến 1),
    rồi nhân với số trụ để ra số trụ bận.

Vì sao dự báo phân vị P10 / P50 / P90 mà không chỉ một con số?
    Người vận hành cần biết "tệ nhất thì sao": P90 = mức mà 90% trường hợp không vượt quá.
    Khoảng [P10, P90] nên chứa giá trị thật khoảng 80% số giờ (kiểm tra ở src/conformal.py).
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)
QUANTILE_COLUMNS = {0.1: "q10", 0.5: "q50", 0.9: "q90"}

LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}


def baseline_predictions(table: pd.DataFrame, horizon: int) -> dict[str, pd.Series]:
    """Các cách dự báo không cần học, mọi model phải thắng được chúng mới đáng dùng.

    Tất cả dự báo TỈ LỆ trụ bận.
    """
    return {
        "Giữ nguyên lúc dự báo": table[f"rate_lag_{horizon}h"],
        "Cùng giờ tuần trước": table["rate_lag_168h"],
        "TB cùng giờ 7 ngày": table["rate_same_hour_mean_7d"],
    }


def train_quantile_models(
    train: pd.DataFrame, features: list[str], quantiles=QUANTILES, params: dict | None = None
) -> dict[float, lgb.LGBMRegressor]:
    """Train một LightGBM cho mỗi phân vị.

    Trọng số mỗi hàng = số trụ của khu: sai 10% ở khu 300 trụ quan trọng hơn ở khu 5 trụ.
    """
    params = {**LGBM_PARAMS, **(params or {})}
    models = {}
    for quantile in quantiles:
        model = lgb.LGBMRegressor(objective="quantile", alpha=quantile, **params)
        model.fit(train[features], train["rate"], sample_weight=train["capacity"])
        models[quantile] = model
    return models


def predict_quantiles(models: dict[float, lgb.LGBMRegressor], table: pd.DataFrame, features: list[str]):
    """Dự báo các phân vị (tỉ lệ), cắt về [0, 1] và sắp xếp để P10 <= P50 <= P90.

    Các model phân vị train riêng nên đôi khi "cắt nhau" (P10 > P50); sắp xếp lại là cách sửa đơn giản.
    """
    quantiles = sorted(models)
    raw = np.column_stack([models[q].predict(table[features]) for q in quantiles])
    ordered = np.sort(np.clip(raw, 0, 1), axis=1)
    return pd.DataFrame(ordered, columns=[QUANTILE_COLUMNS[q] for q in quantiles], index=table.index)


def feature_importance(model: lgb.LGBMRegressor, features: list[str]) -> pd.Series:
    """Mức độ quan trọng theo tổng "độ lợi" (gain) của mỗi đặc trưng, đổi ra %."""
    gain = pd.Series(model.booster_.feature_importance("gain"), index=features)
    return (100 * gain / gain.sum()).sort_values(ascending=False)
