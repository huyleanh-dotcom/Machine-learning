"""Kiem toan du lieu, chia tap, luu split manifest va bieu do EDA."""
import _bootstrap  # noqa: F401
import json
import pandas as pd
from src.config import FIGURES, PROCESSED, RESULTS
from src.data.load_data import load_raw, load_xy
from src.data.validate_data import audit
from src.preprocessing.clean import stratified_split
from src.visualization.pca_visualization import eda_plots

for d in (FIGURES, RESULTS, PROCESSED):
    d.mkdir(parents=True, exist_ok=True)
X, y = load_xy()
splits = stratified_split(X, y)
report = audit()
report["splits"] = {k: {"n": len(v[1]), "malignant": int((v[1] == 1).sum()),
                        "benign": int((v[1] == -1).sum())} for k, v in splits.items()}
(RESULTS / "dataset_audit.json").write_text(json.dumps(report, indent=2))
ids = load_raw()["id"]
pd.concat([pd.DataFrame({"row": v[1].index, "id": ids.loc[v[1].index].values, "split": k})
           for k, v in splits.items()]).to_csv(PROCESSED / "split_manifest.csv", index=False)
X.describe().T.to_csv(RESULTS / "feature_statistics.csv")
eda_plots(*splits["train"])
print(json.dumps(report, indent=2))
