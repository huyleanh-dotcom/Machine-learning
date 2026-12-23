"""E2 (anh huong C), E3 (gamma, degree), E5 (PCA-2D). Chi dung train/validation."""
import _bootstrap  # noqa: F401
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_validate
from src.config import FIGURES, KERNELS, MODELS, RESULTS
from src.data.load_data import load_xy
from src.evaluation.metrics import evaluate
from src.evaluation.model_comparison import save_table
from src.models.hyperparameter_tuning import cv_splitter, tune
from src.models.svm_models import build_svm
from src.preprocessing.clean import stratified_split
from src.preprocessing.transform import make_pipeline
from src.visualization.decision_boundary import plot_boundaries
from src.visualization.pca_visualization import pca_plots

sp = stratified_split(*load_xy())
(Xtr, ytr), (Xva, yva) = sp["train"], sp["validation"]
best = {n: joblib.load(MODELS / f"{n}.joblib") for n in KERNELS}


def point(pipe):
    cv = cross_validate(pipe, Xtr, ytr, cv=cv_splitter(), scoring="f1", return_train_score=True)
    pipe.fit(Xtr, ytr)
    return {"cv_train_f1": cv["train_score"].mean(), "cv_f1": cv["test_score"].mean(),
            "gap": cv["train_score"].mean() - cv["test_score"].mean(),
            "val_f1": f1_score(yva, pipe.predict(Xva)), "n_support": int(len(pipe[-1].support_)),
            "margin_width": float(2 / ((pipe[-1].coef_ ** 2).sum() ** 0.5))
            if pipe[-1].kernel == "linear" else None}


# E2: thay doi C, giu nguyen cac tham so khac
rows = []
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, name in zip(axes, KERNELS):
    Cs = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
    pts = [point(clone(best[name]).set_params(model__C=C)) for C in Cs]
    rows += [{"model": name, "C": C, **p} for C, p in zip(Cs, pts)]
    for key, lab in [("cv_train_f1", "CV train"), ("cv_f1", "CV valid"), ("val_f1", "Hold-out val")]:
        ax.semilogx(Cs, [p[key] for p in pts], marker="o", ms=3, label=lab)
    ax.set(title=name, xlabel="C")
axes[0].set_ylabel("F1 (malignant)"); axes[0].legend()
fig.tight_layout(); fig.savefig(FIGURES / "e2_regularization.png", dpi=170); plt.close(fig)
save_table(rows, "e2_regularization.csv")

# E3: heatmap CV F1
import pandas as pd
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, name, col in [(axes[0], "rbf", "param_model__gamma"), (axes[1], "polynomial", "param_model__degree")]:
    cv = pd.read_csv(RESULTS / f"cv_results_{name}.csv")
    cv["g"] = cv[col].astype(str)
    piv = cv.pivot_table(index="g", columns="param_model__C", values="mean_test_score", aggfunc="max")
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="viridis", ax=ax)
    ax.set(title=name, xlabel="C", ylabel=col.split("__")[1])
fig.tight_layout(); fig.savefig(FIGURES / "e3_sensitivity.png", dpi=170); plt.close(fig)

# E3: ranh gioi 2D khi doi gamma / degree (C = 1)
demo, titles = {}, {}
for g in [0.01, 0.5, 10]:
    k = f"g{g}"
    demo[k] = make_pipeline(build_svm("rbf")[0].set_params(C=1, gamma=g), 2).fit(Xtr, ytr)
    titles[k] = f"RBF, gamma={g}"
plot_boundaries(demo, Xtr, ytr, "e3_gamma_boundaries.png", titles)
demo, titles = {}, {}
for d in [2, 3, 4]:
    k = f"d{d}"
    demo[k] = make_pipeline(build_svm("polynomial")[0].set_params(C=1, degree=d, coef0=1), 2).fit(Xtr, ytr)
    titles[k] = f"Polynomial, degree={d}"
plot_boundaries(demo, Xtr, ytr, "e3_degree_boundaries.png", titles)

# E5: mo hinh rieng trong PCA-2D, tinh chinh cung giao thuc
rows, pca_models = [], {}
for name in KERNELS:
    est, grid = build_svm(name)
    gs = tune(make_pipeline(est, 2), grid, Xtr, ytr)
    pca_models[name] = gs.best_estimator_
    joblib.dump(gs.best_estimator_, MODELS / f"pca2d_{name}.joblib")
    rows.append({"model": name, "params": json.dumps({k.split("__")[1]: v for k, v in gs.best_params_.items()}),
                 "cv_f1": gs.best_score_, "val_f1": evaluate(gs.best_estimator_, Xva, yva)["f1"],
                 "n_support": int(len(gs.best_estimator_[-1].support_))})
save_table(rows, "e5_pca2d_training.csv")
plot_boundaries(pca_models, Xtr, ytr, "e5_pca2d_boundaries.png")
(RESULTS / "pca_info.json").write_text(json.dumps(pca_plots(Xtr, ytr), indent=2))
print(pd.DataFrame(rows).to_string())
print(pd.read_csv(RESULTS / "e2_regularization.csv").round(3).to_string())
