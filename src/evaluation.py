"""
Pix Fraud Challenge — Model Evaluation Module
===============================================
Reusable functions for model metrics, visualizations,
threshold analysis, and cross-version comparison.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(y_true, y_prob, y_pred=None, model_name: str = "Model") -> dict:
    """
    Evaluates a model and prints a formatted report.
    Returns a dict with key metrics for comparison.
    """
    metrics = {
        "model": model_name,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }

    print("=" * 50)
    print(f"{model_name.upper()}")
    print("=" * 50)
    print(f"\nROC-AUC:  {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:   {metrics['pr_auc']:.4f}")

    if y_pred is not None:
        print(f"\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=["Legitimate", "Fraud"]))

    return metrics


def plot_model_comparison(y_test, model_results: dict, save_path: str = None):
    """
    Plots ROC curve, PR curve, and confusion matrix for multiple models.

    Parameters
    ----------
    y_test : true labels
    model_results : dict of {name: {"y_prob": array, "y_pred": array}}
    save_path : optional path to save the figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC curves
    for name, res in model_results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        auc = roc_auc_score(y_test, res["y_prob"])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    # PR curves
    for name, res in model_results.items():
        prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
        ap = average_precision_score(y_test, res["y_prob"])
        axes[1].plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    baseline = y_test.mean()
    axes[1].axhline(y=baseline, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline:.3f})")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    # Confusion matrix (last model in dict)
    last_name = list(model_results.keys())[-1]
    last_pred = model_results[last_name]["y_pred"]
    cm = confusion_matrix(y_test, last_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Fraud"])
    disp.plot(ax=axes[2], cmap="Reds")
    axes[2].set_title(f"Confusion Matrix ({last_name})")

    plt.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(model, feature_names, top_n: int = 20, save_path: str = None):
    """Plots horizontal bar chart of feature importance."""
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    importance.plot(kind="barh", ax=ax, color="#3498db")
    ax.set_title("Feature Importance", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance (gain)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def threshold_analysis(y_true, y_prob, save_path: str = None) -> pd.DataFrame:
    """
    Analyzes model performance across different probability thresholds.
    Returns a DataFrame with metrics at each threshold.
    """
    thresholds = np.arange(0.01, 0.50, 0.01)
    results = []

    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        results.append({
            "threshold": t,
            "precision": precision_score(y_true, y_pred_t, zero_division=0),
            "recall": recall_score(y_true, y_pred_t),
            "f1": f1_score(y_true, y_pred_t),
            "n_flagged": int(y_pred_t.sum()),
            "n_fraud_caught": int(((y_pred_t == 1) & (y_true == 1)).sum()),
            "n_false_positives": int(((y_pred_t == 1) & (y_true == 0)).sum()),
        })

    thresh_df = pd.DataFrame(results)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(thresh_df["threshold"], thresh_df["precision"], label="Precision", linewidth=2)
    axes[0].plot(thresh_df["threshold"], thresh_df["recall"], label="Recall", linewidth=2)
    axes[0].plot(thresh_df["threshold"], thresh_df["f1"], label="F1", linewidth=2)
    axes[0].set_title("Metrics vs Threshold")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(thresh_df["threshold"], thresh_df["n_fraud_caught"],
                 label="Fraud Caught", linewidth=2, color="#e74c3c")
    axes[1].plot(thresh_df["threshold"], thresh_df["n_false_positives"],
                 label="False Positives", linewidth=2, color="#3498db")
    axes[1].set_title("Business Tradeoff: Fraud Caught vs False Positives")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Threshold Optimization", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    # Print best F1
    best = thresh_df.loc[thresh_df["f1"].idxmax()]
    print(f"\nOptimal threshold (max F1): {best['threshold']:.2f}")
    print(f"  Precision: {best['precision']:.2%}")
    print(f"  Recall:    {best['recall']:.2%}")
    print(f"  F1:        {best['f1']:.2%}")
    print(f"  Fraud caught: {int(best['n_fraud_caught'])} / {y_true.sum()}")
    print(f"  False positives: {int(best['n_false_positives'])}")

    return thresh_df


def compare_versions(
    y_v1, y_prob_v1, y_v2, y_prob_v2, model_name: str = "Model", save_path: str = None
) -> dict:
    """
    Compares model performance between V1 and V2 datasets.
    Returns dict with AUC scores and deltas.
    """
    v1_roc = roc_auc_score(y_v1, y_prob_v1)
    v2_roc = roc_auc_score(y_v2, y_prob_v2)
    v1_pr = average_precision_score(y_v1, y_prob_v1)
    v2_pr = average_precision_score(y_v2, y_prob_v2)

    result = {
        "model": model_name,
        "v1_roc_auc": v1_roc,
        "v2_roc_auc": v2_roc,
        "roc_delta": v2_roc - v1_roc,
        "v1_pr_auc": v1_pr,
        "v2_pr_auc": v2_pr,
        "pr_delta": v2_pr - v1_pr,
    }

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fpr_v1, tpr_v1, _ = roc_curve(y_v1, y_prob_v1)
    fpr_v2, tpr_v2, _ = roc_curve(y_v2, y_prob_v2)
    axes[0].plot(fpr_v1, tpr_v1, label=f"V1 (AUC={v1_roc:.3f})", linewidth=2)
    axes[0].plot(fpr_v2, tpr_v2, label=f"V2 (AUC={v2_roc:.3f})", linewidth=2, linestyle="--")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_title(f"ROC Curve: V1 vs V2 ({model_name})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    prec_v1, rec_v1, _ = precision_recall_curve(y_v1, y_prob_v1)
    prec_v2, rec_v2, _ = precision_recall_curve(y_v2, y_prob_v2)
    axes[1].plot(rec_v1, prec_v1, label=f"V1 (AP={v1_pr:.3f})", linewidth=2)
    axes[1].plot(rec_v2, prec_v2, label=f"V2 (AP={v2_pr:.3f})", linewidth=2, linestyle="--")
    axes[1].set_title(f"PR Curve: V1 vs V2 ({model_name})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.suptitle(f"Pipeline Integrity: V1 vs V2 ({model_name})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    return result
