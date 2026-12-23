"""Demo dong lenh. Chay: python -m src.demo.app --help"""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from src.config import FIGURES, KERNELS, MODELS, RESULTS
from src.data.load_data import load_xy
from src.preprocessing.clean import stratified_split

LABEL = {1: "Malignant", -1: "Benign"}


def models(prefix=""):
    return {n: joblib.load(MODELS / f"{prefix}{n}.joblib") for n in KERNELS}


def predict(x):
    """x: DataFrame 1 dong, 30 cot dung ten. Diem la decision function, KHONG phai xac suat."""
    for n, m in models().items():
        print(f"  {n:<11} {LABEL[int(m.predict(x)[0])]:<9} score={m.decision_function(x)[0]:+.3f}")


def validate_sample(path, columns):
    d = json.loads(open(path, encoding="utf-8").read())
    missing, extra = set(columns) - set(d), set(d) - set(columns)
    if missing or extra:
        raise ValueError(f"Thieu {sorted(missing)}; thua {sorted(extra)}")
    x = pd.DataFrame([d])[columns].astype(float)
    if not np.isfinite(x.values).all() or (x.values < 0).any():
        raise ValueError("Gia tri phai huu han va khong am")
    return x


def main():
    ap = argparse.ArgumentParser(description="Demo SVM WDBC (chi phuc vu hoc tap, khong chan doan)")
    ap.add_argument("mode", choices=["explore", "compare", "evaluate", "pca", "predict", "inspect", "scenarios"])
    ap.add_argument("--input", help="file JSON 30 dac trung (mode predict)")
    ap.add_argument("--row", type=int, help="chi so dong trong tap test (mode predict)")
    a = ap.parse_args()
    X, y = load_xy()
    Xte, yte = stratified_split(X, y)["test"]

    if a.mode == "explore":
        print(y.map(LABEL).value_counts().to_string())
        print(X.describe().T[["mean", "std", "min", "max"]].round(4).to_string())
        print("Figures:", FIGURES)
    elif a.mode == "compare":
        print(pd.read_csv(RESULTS / "training_summary.csv")[
            ["model", "cv_f1_mean", "cv_f1_std", "val_f1", "val_recall"]].to_string(index=False))
    elif a.mode == "evaluate":
        print(pd.read_csv(RESULTS / "test_metrics.csv").round(4).to_string(index=False))
    elif a.mode == "pca":
        print(pd.read_csv(RESULTS / "e5_pca2d_test.csv").round(4).to_string(index=False))
        print("Plot:", FIGURES / "e5_pca2d_boundaries.png")
    elif a.mode == "inspect":
        print((RESULTS / "selected_model.json").read_text())
        for n, m in models().items():
            print(n, m[-1].get_params()["C"], "SV =", len(m[-1].support_))
    elif a.mode == "predict":
        if a.input:
            x = validate_sample(a.input, list(X.columns))
        elif a.row in Xte.index:
            x = Xte.loc[[a.row]]
            print("True:", LABEL[int(yte[a.row])])
        else:
            ap.error(f"Can --input hoac --row thuoc: {sorted(Xte.index)}")
        predict(x)
    else:
        sel = json.loads((RESULTS / "selected_model.json").read_text())["model"]
        p = pd.Series(models()[sel].predict(Xte), index=Xte.index)
        cases = [("A: ac tinh dung", (yte == 1) & (p == 1)), ("B: lanh tinh dung", (yte == -1) & (p == -1)),
                 ("C: du doan sai", yte != p)]
        for title, mask in cases:
            if not mask.any():
                print(title, "- khong co trong ket qua test"); continue
            i = yte[mask].index[0]
            print(f"Case {title} | row={i} true={LABEL[int(yte[i])]}  (D: so sanh 3 kernel)")
            predict(Xte.loc[[i]])
        print("Case E: xem", FIGURES / "e5_pca2d_boundaries.png")


if __name__ == "__main__":
    main()
