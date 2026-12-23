"""Danh gia cuoi tren tap test (mo hinh da co dinh): E1, E5, E6, E7."""
import _bootstrap  # noqa: F401
import json
import platform
import joblib
import numpy, pandas as pd, sklearn, matplotlib
from sklearn.model_selection import train_test_split
from sklearn.base import clone
from src.config import KERNELS, MODELS, RESULTS
from src.data.load_data import load_raw, load_xy
from src.evaluation.confusion_matrix import plot_confusion, plot_roc
from src.evaluation.metrics import evaluate, scores
from src.evaluation.model_comparison import save_table
from src.preprocessing.clean import stratified_split

X, y = load_xy()
sp = stratified_split(X, y)
Xte, yte = sp["test"]
names = list(KERNELS) + ["logistic_regression", "knn", "random_forest"]
models = {n: joblib.load(MODELS / f"{n}.joblib") for n in names}
df = save_table([{"model": n, **evaluate(m, Xte, yte)} for n, m in models.items()], "test_metrics.csv")
save_table([{"model": n, **evaluate(joblib.load(MODELS / f"pca2d_{n}.joblib"), Xte, yte)}
            for n in KERNELS], "e5_pca2d_test.csv")
plot_confusion({n: models[n] for n in KERNELS}, Xte, yte, "confusion_svm.png")
plot_confusion({n: models[n] for n in names[3:]}, Xte, yte, "confusion_baselines.png")
plot_roc(models, Xte, yte, "roc_curves.png")

# E7: cac mau bi du doan sai
ids = load_raw()["id"]
errors = []
for n, m in models.items():
    p, s = m.predict(Xte), scores(m, Xte)
    for idx, t, pr, sc in zip(Xte.index, yte, p, s):
        if t != pr:
            errors.append({"model": n, "row": idx, "id": ids[idx], "type": "FN" if t == 1 else "FP",
                           "score": sc, "radius_mean": X.loc[idx, "radius_mean"],
                           "concave_points_worst": X.loc[idx, "concave points_worst"]})
save_table(errors, "e7_errors.csv")

# Bo sung: do on dinh theo 30 seed chia du lieu (tham so da chon giu nguyen; khong dung de chon mo hinh)
rows = []
for seed in range(30):
    a, b, c, d = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    a, _, c, _ = train_test_split(a, c, test_size=0.15 / 0.85, stratify=c, random_state=seed)
    for n, m in models.items():
        r = evaluate(clone(m).fit(a, c), b, d)
        rows.append({"seed": seed, "model": n, "f1": r["f1"], "recall": r["recall"]})
stab = pd.DataFrame(rows).groupby("model")[["f1", "recall"]].agg(["mean", "std"])
stab.columns = ["_".join(c) for c in stab.columns]
stab.reset_index().to_csv(RESULTS / "stability_30_seeds.csv", index=False)

(RESULTS / "environment.json").write_text(json.dumps({
    "python": platform.python_version(), "numpy": numpy.__version__, "pandas": pd.__version__,
    "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__}, indent=2))
print(df.round(4).to_string()); print(pd.DataFrame(errors).to_string()); print(stab.round(4))
