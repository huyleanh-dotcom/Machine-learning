"""Sinh va chay 6 notebook (goi lai code trong src/ va ket qua da luu)."""
import _bootstrap  # noqa: F401
import nbformat as nbf
from nbclient import NotebookClient
from src.config import ROOT

HEAD = ("import sys, json; from pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
        "import pandas as pd\nfrom IPython.display import Image, display\n"
        "from src.config import FIGURES, RESULTS\n"
        "def show(n): display(Image(filename=str(FIGURES / n)))\n"
        "def table(n): return pd.read_csv(RESULTS / n).round(4)")
NB = {
 "01_dataset_audit": ("Kiểm toán dữ liệu", [
    "from src.data.load_data import load_raw, load_xy\nload_raw().head()",
    "from src.data.validate_data import audit\naudit()", "X, y = load_xy(); X.dtypes.value_counts()"]),
 "02_exploratory_analysis": ("EDA (chỉ trên tập train)", [
    "show('class_distribution.png')", "show('feature_distributions.png')", "show('correlation.png')"]),
 "03_svm_mathematics": ("Toán SVM: dựng lại f(x) từ nghiệm đối ngẫu", [
    "from src.data.load_data import load_xy\nfrom src.preprocessing.clean import stratified_split\n"
    "from src.preprocessing.transform import make_pipeline\nfrom src.models.svm_models import *\n"
    "Xtr, ytr = stratified_split(*load_xy())['train']\n"
    "p = make_pipeline(build_svm('linear')[0].set_params(C=0.01)).fit(Xtr, ytr)",
    "Z = p[:-1].transform(Xtr)\ninspect_svm(p[-1], Z, ytr)",
    "pd.DataFrame({'sklearn': p[-1].decision_function(Z[:5]), 'manual': manual_decision_function(p[-1], Z[:5])})"]),
 "04_kernel_experiments": ("So sánh kernel, C, gamma, degree", [
    "table('training_summary.csv')[['model','params','cv_f1_mean','cv_f1_std','val_f1','n_support']]",
    "show('e2_regularization.png')", "show('e3_sensitivity.png')",
    "show('e3_gamma_boundaries.png')", "show('e3_degree_boundaries.png')"]),
 "05_pca_visualization": ("PCA 2D", [
    "json.loads((RESULTS / 'pca_info.json').read_text())", "show('pca_projection.png')",
    "show('e5_pca2d_boundaries.png')", "table('e5_pca2d_test.csv')"]),
 "06_results_analysis": ("Kết quả test và phân tích lỗi", [
    "table('test_metrics.csv')", "show('confusion_svm.png')", "show('confusion_baselines.png')",
    "show('roc_curves.png')", "table('e7_errors.csv')", "table('stability_30_seeds.csv')"]),
}
for name, (title, cells) in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell("# " + title), nbf.v4.new_code_cell(HEAD)]
    nb.cells += [nbf.v4.new_code_cell(c) for c in cells]
    NotebookClient(nb, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, ROOT / "notebooks" / f"{name}.ipynb")
    print("ok", name)
