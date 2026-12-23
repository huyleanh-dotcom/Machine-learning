"""Ranh gioi quyet dinh cho mo hinh duoc huan luyen TRONG khong gian PCA-2D."""
import matplotlib.pyplot as plt
import numpy as np
from src.config import FIGURES


def plot_boundaries(pipelines, X, y, filename, titles=None):
    n = len(pipelines)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4), squeeze=False)
    for ax, (name, pipe) in zip(axes[0], pipelines.items()):
        P = pipe[:-1].transform(X)
        svc = pipe[-1]
        xx, yy = np.meshgrid(np.linspace(P[:, 0].min() - 1, P[:, 0].max() + 1, 300),
                             np.linspace(P[:, 1].min() - 1, P[:, 1].max() + 1, 300))
        F = svc.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, F > 0, alpha=0.18, levels=[-0.5, 0.5, 1.5], colors=["tab:blue", "tab:red"])
        ax.contour(xx, yy, F, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1)
        for lab, color in [(-1, "tab:blue"), (1, "tab:red")]:
            m = y.values == lab
            ax.scatter(P[m, 0], P[m, 1], s=9, c=color)
        sv = svc.support_vectors_
        ax.scatter(sv[:, 0], sv[:, 1], s=34, facecolors="none", edgecolors="k", linewidths=0.5)
        ax.set_title(titles[name] if titles else f"{name} ({len(sv)} SV)", fontsize=10)
        ax.set(xlabel="PC1", ylabel="PC2")
    fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=170); plt.close(fig)
