"""Tinh chinh va huan luyen 3 SVM + 3 baseline tren tap train. KHONG dung tap test."""
import _bootstrap  # noqa: F401
import json
import joblib
from src.config import KERNELS, MODELS, RESULTS
from src.data.load_data import load_xy
from src.evaluation.metrics import cost, evaluate
from src.evaluation.model_comparison import save_table
from src.models.baselines import build_baselines
from src.models.hyperparameter_tuning import tune
from src.models.svm_models import build_svm, inspect_svm
from src.preprocessing.clean import stratified_split
from src.preprocessing.transform import make_pipeline

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
sp = stratified_split(*load_xy())
(Xtr, ytr), (Xva, yva) = sp["train"], sp["validation"]

specs = {n: build_svm(n) for n in KERNELS}
specs.update(build_baselines())
rows, info = [], {}
for name, (est, grid) in specs.items():
    gs = tune(make_pipeline(est), grid, Xtr, ytr)
    best, i = gs.best_estimator_, gs.best_index_
    joblib.dump(best, MODELS / f"{name}.joblib")
    cv = gs.cv_results_
    save_table(cv, f"cv_results_{name}.csv")
    row = {"model": name,
           "params": json.dumps({k.split("__")[1]: v for k, v in gs.best_params_.items()}),
           "cv_f1_mean": float(cv["mean_test_score"][i]), "cv_f1_std": float(cv["std_test_score"][i])}
    row.update({f"fold{k+1}": float(cv[f"split{k}_test_score"][i]) for k in range(5)})
    for split, (X, y) in (("train", (Xtr, ytr)), ("val", (Xva, yva))):
        row.update({f"{split}_{k}": v for k, v in evaluate(best, X, y).items()})
    row.update(cost(best, Xtr, ytr, Xva))
    if name in KERNELS:
        svc = best[-1]
        info[name] = inspect_svm(svc, best[:-1].transform(Xtr), ytr)
        row["n_support"] = info[name]["n_support"]
    rows.append(row)

# Quy tac chon (co dinh truoc khi mo test): F1 validation -> F1 CV -> it vector ho tro
svm_rows = [r for r in rows if r["model"] in KERNELS]
final = max(svm_rows, key=lambda r: (round(r["val_f1"], 6), round(r["cv_f1_mean"], 6), -r["n_support"]))
(RESULTS / "selected_model.json").write_text(json.dumps({"model": final["model"], "params": final["params"]}))
(RESULTS / "svm_inspection.json").write_text(json.dumps(info, indent=2))
df = save_table(rows, "training_summary.csv")
print(df[["model", "params", "cv_f1_mean", "cv_f1_std", "train_f1", "val_f1", "val_recall", "n_support"]].to_string())
print("Selected:", final["model"])
