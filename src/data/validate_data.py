"""Kiem toan du lieu: schema, thieu, trung lap, gia tri khong hop le, tuong quan."""
import numpy as np
from src.config import load_config
from src.data.load_data import load_raw, load_xy


def audit():
    cfg, raw = load_config("data"), load_raw()
    X, y = load_xy()
    assert X.shape == (cfg["expected_samples"], cfg["expected_features"]), X.shape
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    return {
        "raw_shape": list(raw.shape),
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "malignant": int((y == 1).sum()),
        "benign": int((y == -1).sum()),
        "missing_in_features": int(X.isna().sum().sum()),
        "empty_columns_dropped": [c for c in raw.columns if raw[c].isna().all()],
        "duplicate_ids": int(raw[cfg["id_column"]].duplicated().sum()),
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "negative_values": int((X < 0).sum().sum()),
        "infinite_values": int(np.isinf(X.values).sum()),
        "zero_values": int((X == 0).sum().sum()),
        "rows_with_zero": int((X == 0).any(axis=1).sum()),
        "pairs_abs_corr_gt_0.9": int((upper > 0.9).sum()),
    }
