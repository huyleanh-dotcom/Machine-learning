"""Chi so phan loai (lop duong = ac tinh) va chi so tinh toan."""
import pickle
import time
import numpy as np
from sklearn import metrics as M


def scores(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def evaluate(model, X, y):
    p = model.predict(X)
    tn, fp, fn, tp = M.confusion_matrix(y, p, labels=[-1, 1]).ravel()
    return {
        "accuracy": float(M.accuracy_score(y, p)),
        "precision": float(M.precision_score(y, p, zero_division=0)),
        "recall": float(M.recall_score(y, p)),
        "f1": float(M.f1_score(y, p)),
        "roc_auc": float(M.roc_auc_score(y, scores(model, X))),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def cost(pipeline, X_train, y_train, X_eval, repeats=30):
    """Trung vi thoi gian train (ms), suy luan (us/mau) va kich thuoc mo hinh (KB)."""
    from sklearn.base import clone
    fit, inf = [], []
    for _ in range(repeats):
        m = clone(pipeline)
        t = time.perf_counter(); m.fit(X_train, y_train); fit.append(time.perf_counter() - t)
        t = time.perf_counter(); m.predict(X_eval); inf.append(time.perf_counter() - t)
    return {"train_ms": float(np.median(fit) * 1e3),
            "infer_us_per_sample": float(np.median(inf) / len(X_eval) * 1e6),
            "size_kb": len(pickle.dumps(m)) / 1024}
