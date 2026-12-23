"""Nap bo du lieu WDBC (dinh dang Kaggle uciml/breast-cancer-wisconsin-data)."""
import pandas as pd
from src.config import ROOT, load_config


def load_raw():
    return pd.read_csv(ROOT / load_config("data")["raw_path"])


def load_xy():
    """Tra ve X (30 dac trung) va y (+1 = ac tinh, -1 = lanh tinh)."""
    cfg, df = load_config("data"), load_raw()
    y = df[cfg["target_column"]].map(cfg["label_map"])
    if y.isna().any():
        raise ValueError("Nhan khong hop le trong cot diagnosis")
    drop = [cfg["id_column"], cfg["target_column"]]
    drop += [c for c in df.columns if c.startswith("Unnamed")]
    return df.drop(columns=drop), y.astype(int)
