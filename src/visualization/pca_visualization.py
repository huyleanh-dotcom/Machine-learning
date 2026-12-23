"""EDA va PCA 2D (scaler + PCA chi fit tren train)."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.config import FIGURES


def eda_plots(X, y):
    """X, y: chi nen truyen tap train de khong nhin vao test."""
    names = y.map({1: "Malignant", -1: "Benign"})
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    counts = names.value_counts()
    ax.bar(counts.index, counts.values, color=["tab:blue", "tab:red"])
    ax.bar_label(ax.containers[0]); ax.set_title("Class distribution (train)")
    fig.tight_layout(); fig.savefig(FIGURES / "class_distribution.png", dpi=180); plt.close(fig)

    cols = [c for c in X.columns if c.endswith("_mean")]
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.4))
    for ax, c in zip(axes.ravel(), cols):
        for lab, color in [(-1, "tab:blue"), (1, "tab:red")]:
            ax.hist(X.loc[y == lab, c], bins=25, alpha=0.6, color=color,
                    label="Benign" if lab == -1 else "Malignant")
        ax.set_title(c, fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "feature_distributions.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(X.corr(), cmap="coolwarm", vmin=-1, vmax=1, ax=ax, square=True,
                xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "correlation.png", dpi=160); plt.close(fig)


def pca_plots(X_train, y_train):
    Z = StandardScaler().fit_transform(X_train)
    pca = PCA().fit(Z)
    P = pca.transform(Z)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for lab, color, n in [(-1, "tab:blue", "Benign"), (1, "tab:red", "Malignant")]:
        m = y_train.values == lab
        a.scatter(P[m, 0], P[m, 1], s=14, alpha=0.7, c=color, label=n)
    a.set(xlabel="PC1", ylabel="PC2"); a.legend()
    cum = np.cumsum(pca.explained_variance_ratio_)
    b.plot(range(1, len(cum) + 1), cum, marker="o", ms=3)
    b.axhline(0.95, ls="--", c="gray"); b.set(xlabel="Components", ylabel="Cumulative variance")
    fig.tight_layout(); fig.savefig(FIGURES / "pca_projection.png", dpi=180); plt.close(fig)
    return {"pc1": float(pca.explained_variance_ratio_[0]),
            "pc2": float(pca.explained_variance_ratio_[1]),
            "cum2": float(cum[1]), "n_for_95": int(np.searchsorted(cum, 0.95) + 1)}
