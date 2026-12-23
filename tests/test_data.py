from src.data.validate_data import audit


def test_shape_and_labels(data):
    X, y = data
    assert X.shape == (569, 30) and set(y) == {-1, 1}
    assert (y == 1).sum() == 212


def test_audit_clean():
    r = audit()
    assert r["missing_in_features"] == 0 and r["duplicate_ids"] == 0 and r["negative_values"] == 0


def test_matches_sklearn_copy(data):
    import numpy as np
    from sklearn.datasets import load_breast_cancer
    d, (X, y) = load_breast_cancer(), data
    assert np.allclose(X.values, d.data)
    assert ((y == 1).values == (d.target == 0)).all()  # sklearn: 0 = malignant
