import numpy as np
from sklearn.svm import SVC
from src.preprocessing.transform import make_pipeline


def test_split_stratified(data, splits):
    _, y = data
    for _, ys in splits.values():
        assert abs((ys == 1).mean() - (y == 1).mean()) < 0.02


def test_scaler_fit_on_train_only(splits):
    Xtr, ytr = splits["train"]
    p = make_pipeline(SVC()).fit(Xtr, ytr)
    assert np.allclose(p["scaler"].mean_, Xtr.mean().values)
