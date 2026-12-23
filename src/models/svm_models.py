"""Ba cau hinh SVM bat buoc va kiem chung cong thuc doi ngau."""
import numpy as np
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel
from sklearn.svm import SVC
from src.config import load_config


def build_svm(name):
    """name: linear | polynomial | rbf -> (SVC, luoi tham so)."""
    cfg = load_config(f"svm_{name}")
    return SVC(kernel=cfg["kernel"]), {f"model__{k}": v for k, v in cfg["grid"].items()}


def manual_decision_function(svc, Z):
    """f(x) = sum_{i in SV} alpha_i y_i K(x_i, x) + b, tren du lieu da chuan hoa Z."""
    sv = svc.support_vectors_
    if svc.kernel == "linear":
        K = linear_kernel(Z, sv)
    elif svc.kernel == "poly":
        K = polynomial_kernel(Z, sv, degree=svc.degree, gamma=svc._gamma, coef0=svc.coef0)
    else:
        K = rbf_kernel(Z, sv, gamma=svc._gamma)
    return K @ svc.dual_coef_.ravel() + svc.intercept_[0]


def inspect_svm(svc, Z, y):
    """Vector ho tro, rang buoc doi ngau, slack va do rong le (kernel tuyen tinh)."""
    y = np.asarray(y)
    f = svc.decision_function(Z)
    slack = np.maximum(0, 1 - y * f)
    a = np.abs(svc.dual_coef_.ravel())
    info = {
        "n_support": int(len(svc.support_)),
        "n_support_benign": int(svc.n_support_[0]),
        "n_support_malignant": int(svc.n_support_[1]),
        "n_alpha_at_C": int(np.isclose(a, svc.C).sum()),
        "sum_alpha_y": float(svc.dual_coef_.sum()),
        "max_alpha": float(a.max()),
        "sum_slack": float(slack.sum()),
        "margin_violations": int((slack > 1e-3).sum()),
        "max_reconstruction_error": float(np.abs(manual_decision_function(svc, Z) - f).max()),
    }
    if svc.kernel == "linear":
        info["margin_width"] = float(2 / np.linalg.norm(svc.coef_))
    return info
