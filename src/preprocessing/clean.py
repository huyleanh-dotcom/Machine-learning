"""Chia train/validation/test co phan tang."""
from sklearn.model_selection import train_test_split
from src.config import load_config


def stratified_split(X, y):
    cfg = load_config("preprocessing")
    s, seed = cfg["split"], cfg["random_state"]
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, train_size=s["train"], stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, test_size=s["test"] / (s["validation"] + s["test"]),
        stratify=y_rest, random_state=seed)
    return {"train": (X_tr, y_tr), "validation": (X_va, y_va), "test": (X_te, y_te)}
