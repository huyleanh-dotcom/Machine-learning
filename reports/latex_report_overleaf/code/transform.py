"""Pipeline chong ro ri: scaler (va PCA) chi fit tren du lieu train cua tung fold."""
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_pipeline(estimator, pca_components=None):
    steps = [("scaler", StandardScaler())]
    if pca_components:
        steps.append(("pca", PCA(n_components=pca_components)))
    steps.append(("model", estimator))
    return Pipeline(steps)
