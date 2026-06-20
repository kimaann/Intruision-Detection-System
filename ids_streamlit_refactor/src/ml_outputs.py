from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def ensure_output_dir(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# -----------------------------
# 11. Confusion Matrix
# -----------------------------
def create_confusion_matrix_outputs(y_test, y_pred, output_dir):
    output_dir = ensure_output_dir(output_dir)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual BENIGN", "Actual ATTACK"],
        columns=["Predicted BENIGN", "Predicted ATTACK"]
    )

    cm_csv_path = output_dir / "confusion_matrix.csv"
    cm_png_path = output_dir / "confusion_matrix.png"

    cm_df.to_csv(cm_csv_path)

    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["BENIGN", "ATTACK"]
    )
    disp.plot(cmap="Blues", values_format="d", ax=ax_cm)
    ax_cm.set_title("Confusion Matrix - Random Forest")
    fig_cm.tight_layout()
    fig_cm.savefig(cm_png_path, dpi=300, bbox_inches="tight")

    return {
        "cm": cm,
        "cm_df": cm_df,
        "fig": fig_cm,
        "csv_path": cm_csv_path,
        "png_path": cm_png_path
    }


# -----------------------------
# 14. Feature importance
# -----------------------------
def create_feature_importance_outputs(model, output_dir, top_n=20):
    output_dir = ensure_output_dir(output_dir)

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_

    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    top_fi = fi.head(top_n).sort_values("importance")

    fi_csv_path = output_dir / "feature_importance.csv"
    fi_top_csv_path = output_dir / "top_20_feature_importance.csv"
    fi_png_path = output_dir / "feature_importance.png"

    fi.to_csv(fi_csv_path, index=False)
    fi.head(top_n).to_csv(fi_top_csv_path, index=False)

    fig_fi, ax_fi = plt.subplots(figsize=(10, 6))
    ax_fi.barh(top_fi["feature"], top_fi["importance"])
    ax_fi.set_title("Top 20 Feature Importances - Random Forest")
    ax_fi.set_xlabel("Importance")
    fig_fi.tight_layout()
    fig_fi.savefig(fi_png_path, dpi=300, bbox_inches="tight")

    return {
        "feature_importance": fi,
        "top_feature_importance": fi.head(top_n),
        "fig": fig_fi,
        "csv_path": fi_csv_path,
        "top_csv_path": fi_top_csv_path,
        "png_path": fi_png_path
    }


def save_metrics_outputs(result, output_dir):
    output_dir = ensure_output_dir(output_dir)

    metrics_path = output_dir / "metrics.csv"
    classification_report_path = output_dir / "classification_report.txt"
    latency_path = output_dir / "latency_metrics.csv"
    sanity_path = output_dir / "label_shuffling_sanity_check.csv"

    metrics_df = pd.DataFrame([result["metrics"]])
    latency_df = pd.DataFrame([result["latency_metrics"]])
    sanity_df = pd.DataFrame([result["sanity_metrics"]])

    metrics_df.to_csv(metrics_path, index=False)
    latency_df.to_csv(latency_path, index=False)
    sanity_df.to_csv(sanity_path, index=False)

    classification_report_path.write_text(result["classification_report"], encoding="utf-8")

    return {
        "metrics_df": metrics_df,
        "latency_df": latency_df,
        "sanity_df": sanity_df,
        "metrics_path": metrics_path,
        "classification_report_path": classification_report_path,
        "latency_path": latency_path,
        "sanity_path": sanity_path
    }


def read_file_bytes(path):
    path = Path(path)
    return path.read_bytes()


def close_figures(*figures):
    for fig in figures:
        if fig is not None:
            plt.close(fig)
