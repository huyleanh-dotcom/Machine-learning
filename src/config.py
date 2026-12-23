"""Duong dan va nap cau hinh YAML."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "artifacts" / "figures"
RESULTS = ROOT / "artifacts" / "results"
MODELS = ROOT / "artifacts" / "models"
PROCESSED = ROOT / "data" / "processed"
KERNELS = {"linear": "SVM-01", "polynomial": "SVM-02", "rbf": "SVM-03"}


def load_config(name):
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


SEED = load_config("preprocessing")["random_state"]
