"""Sinh bang LaTeX va sao chep hinh tu artifacts/ -> reports/."""
import _bootstrap  # noqa: F401
import json
import shutil
import pandas as pd
from src.config import FIGURES, RESULTS, ROOT

T = ROOT / "reports" / "latex" / "tables"
T.mkdir(parents=True, exist_ok=True)
NAME = {"linear": "SVM Linear", "polynomial": "SVM Polynomial", "rbf": "SVM RBF",
        "logistic_regression": "Logistic Regression", "knn": "KNN", "random_forest": "Random Forest"}
read = lambda n: pd.read_csv(RESULTS / n)


def write(name, header, rows, caption):
    spec = "l" + "c" * (len(header) - 1)
    body = "\n".join(" & ".join(r) + r" \\ \hline" for r in rows)
    head = " & ".join(rf"\textbf{{{h}}}" for h in header)
    (T / f"{name}.tex").write_text(
        "\\begin{table}[H]\\centering\\small\n\\caption{" + caption + "}\\label{tab:" + name + "}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        f"\\begin{{tabular}}{{|{'|'.join(spec)}|}}\\hline\n\\rowcolor{{headbg}} {head} \\\\ \\hline\n{body}\n"
        "\\end{tabular}}\n\\end{table}\n", encoding="utf-8")


tr, te = read("training_summary.csv"), read("test_metrics.csv")


def pstr(s):
    return ", ".join(f"{k}={v}" for k, v in json.loads(s).items()).replace("_", r"\_").replace("n\\_", "n\\_")


write("params", ["Mô hình", "Tham số được chọn", "F1 CV (TB $\\pm$ std)"],
      [[NAME[r.model], pstr(r.params), f"{r.cv_f1_mean:.4f} $\\pm$ {r.cv_f1_std:.4f}"] for r in tr.itertuples()],
      "Tham số tốt nhất theo GridSearchCV (5-fold, chỉ trên tập train)")
write("folds", ["Mô hình"] + [f"Fold {i}" for i in range(1, 6)],
      [[NAME[r.model]] + [f"{getattr(r, f'fold{i}'):.4f}" for i in range(1, 6)] for r in tr.itertuples()],
      "E4: F1 (ác tính) trên từng fold")
write("trainval", ["Mô hình", "F1 train", "Precision val", "Recall val", "F1 val", "AUC val"],
      [[NAME[r.model], f"{r.train_f1:.4f}", f"{r.val_precision:.4f}", f"{r.val_recall:.4f}",
        f"{r.val_f1:.4f}", f"{r.val_roc_auc:.4f}"] for r in tr.itertuples()],
      "Kết quả trên tập train và validation")
write("cost", ["Mô hình", "Train (ms)", "Suy luận ($\\mu$s/mẫu)", "Kích thước (KB)", "Số SV"],
      [[NAME[r.model], f"{r.train_ms:.1f}", f"{r.infer_us_per_sample:.1f}", f"{r.size_kb:.1f}",
        "--" if pd.isna(r.n_support) else str(int(r.n_support))] for r in tr.itertuples()],
      "Chi phí tính toán (trung vị 30 lần đo)")
write("test", ["Mô hình", "Accuracy", "Precision", "Recall", "F1", "AUC", "TP", "TN", "FP", "FN"],
      [[NAME[r.model], f"{r.accuracy:.4f}", f"{r.precision:.4f}", f"{r.recall:.4f}", f"{r.f1:.4f}",
        f"{r.roc_auc:.4f}", str(r.tp), str(r.tn), str(r.fp), str(r.fn)] for r in te.itertuples()],
      "E6: Kết quả trên tập test (86 mẫu, lớp dương là Malignant)")
a, b, c = read("e5_pca2d_training.csv"), read("e5_pca2d_test.csv"), te.set_index("model")
write("pca", ["Kernel", "F1 test (30 đặc trưng)", "F1 test (PCA-2D)", "AUC (30)", "AUC (PCA-2D)", "SV (PCA-2D)"],
      [[NAME[r.model], f"{c.f1[r.model]:.4f}", f"{r.f1:.4f}", f"{c.roc_auc[r.model]:.4f}",
        f"{r.roc_auc:.4f}", str(a.set_index('model').n_support[r.model])] for r in b.itertuples()],
      "E5: So sánh không gian gốc và PCA-2D")
e = read("e7_errors.csv")
write("errors", ["ID mẫu", "Loại", "radius\\_mean", "concave points\\_worst", "Số mô hình sai"],
      [[str(i), "/".join(sorted(set(g["type"]))), f"{g.radius_mean.iloc[0]:.2f}",
        f"{g.concave_points_worst.iloc[0]:.4f}", f"{len(g)}/6"] for i, g in e.groupby("id")],
      "E7: Các mẫu test bị dự đoán sai")
write("stability", ["Mô hình", "F1 (TB $\\pm$ std)", "Recall (TB $\\pm$ std)"],
      [[NAME[r.model], f"{r.f1_mean:.4f} $\\pm$ {r.f1_std:.4f}", f"{r.recall_mean:.4f} $\\pm$ {r.recall_std:.4f}"]
       for r in read("stability_30_seeds.csv").sort_values("f1_mean", ascending=False).itertuples()],
      "Độ ổn định qua 30 cách chia dữ liệu khác nhau")
for f in FIGURES.glob("*.png"):
    shutil.copy(f, ROOT / "reports" / "figures" / f.name)
for f in RESULTS.glob("*.csv"):
    if not f.name.startswith("cv_results"):
        shutil.copy(f, ROOT / "reports" / "tables" / f.name)
