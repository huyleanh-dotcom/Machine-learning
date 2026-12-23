"""Logistic Regression, KNN, Random Forest."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from src.config import SEED, load_config


def build_baselines():
    grids = load_config("experiments")["baselines"]
    models = {
        "logistic_regression": LogisticRegression(max_iter=10000),
        "knn": KNeighborsClassifier(),
        "random_forest": RandomForestClassifier(random_state=SEED),
    }
    return {n: (m, {f"model__{k}": v for k, v in grids[n].items()}) for n, m in models.items()}
