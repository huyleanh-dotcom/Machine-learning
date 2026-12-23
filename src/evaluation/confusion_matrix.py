import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from src.config import FIGURES
from src.evaluation.metrics import scores


def plot_confusion(models, X, y, filename):
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.2), squeeze=False)
    for ax, (name, m) in zip(axes[0], models.items()):
        ConfusionMatrixDisplay.from_predictions(
            y, m.predict(X), labels=[-1, 1], display_labels=["Benign", "Malignant"],
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=180); plt.close(fig)


def plot_roc(models, X, y, filename):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for name, m in models.items():
        fpr, tpr, _ = roc_curve(y, scores(m, X), pos_label=1)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           xlim=(-0.02, 0.6), ylim=(0.6, 1.01))
    ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=180); plt.close(fig)
