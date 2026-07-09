import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    RocCurveDisplay,
    classification_report,
    PrecisionRecallDisplay
)


from credit_risk_lab.config import METRICS_DIR

def evaluate_binary_classifier(model_name, y_true, y_proba, threshold = 0.5):
    y_pred = np.where(y_proba >= threshold, 1, 0)

    metrics = {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true,y_pred),
        "Precision_1": precision_score(y_true,y_pred),
        "Recall_1": recall_score(y_true, y_pred),
        "F1_score_1": f1_score(y_true,y_pred),
        "roc_auc": roc_auc_score(y_true,y_proba),
    }
    metrics_df = pd.DataFrame([metrics])

    numeric_cols = [
        "Threshold",
        "Accuracy",
        "Precision_1",
        "Recall_1",
        "F1_score_1",
        "roc_auc"
    ]
    metrics_df[numeric_cols] = metrics_df[numeric_cols].round(3)

    return metrics_df

def evaluate_thresholds(y_true,y_proba, thresholds):
    results = []

    for i in thresholds:
        y_pred = np.where(y_proba >= i, 1, 0)

        results.append({
        "Threshold": i,
        "Accuracy": accuracy_score(y_true,y_pred),
        "Precision_1": precision_score(y_true,y_pred),
        "Recall_1": recall_score(y_true, y_pred),
        "F1_score_1": f1_score(y_true,y_pred),
        })

    return pd.DataFrame(results)

def select_threshold_by_recall(threshold_results, min_recall = 0.80):
    candidates = threshold_results[threshold_results["Recall_1"] >= min_recall]

    candidates = candidates.sort_values(["F1_score_1","Precision_1"],ascending = False) 
    print("\nThe best candidate is:")
    print(candidates.iloc[0]) 
    best = candidates["Threshold"].iloc[0]
    return candidates, best

    
    
def save_metrics(metrics, output_path = METRICS_DIR):
    output_path.parent.mkdir(parents= True, exist_ok=True)

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(output_path, index = False)
    
    return metrics_df

def save_graph(graph, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    graph.savefig(output_path, format="pdf", bbox_inches="tight")

    return output_path


def classification_rep(y_true,y_proba,threshold):
    y_pred = np.where(y_proba >= threshold, 1, 0 )

    cr = classification_report(
        y_true,
        y_pred,
        labels= [0,1],
        target_names= ["Non-bankrupt","Bankrupt"]
    )
    print(cr)
    return cr

def confusion_matrix_plot(model_name,y_true,y_proba,threshold):
    y_pred = np.where(y_proba >= threshold, 1, 0)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-bankrupt", "Bankrupt"]
    )

    disp.plot(
        values_format="d",
        ax=ax
    )

    ax.set_title(
        f"{model_name} - Confusion Matrix | Threshold = {threshold:.2f}"
    )

    return fig


def roc_curve(model_name, y_true,y_proba):

    fig, ax = plt.subplots(figsize=(8, 6))

    RocCurveDisplay.from_predictions(
        y_true,
        y_proba,
        name=model_name,
        ax=ax
    )

    ax.set_title(f"ROC Curve - {model_name}")

    return fig

def precision_recall(model_name, y_true,y_proba):

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_predictions(
        y_true,
        y_proba,
        name=model_name,
        ax=ax
    )

    ax.set_title(f"Precision-Recall Curve - {model_name}")

    return fig


def top_coeff(model_name, X, regression,top):
    coefficients_values = regression.coef_.ravel()

    coefficients_df = pd.DataFrame({
        "feature": X.columns,
        "coefficient": coefficients_values,
        "abs_coefficient": np.abs(coefficients_values)
    })

    top_coefficients = (
        coefficients_df
        .sort_values(by="abs_coefficient", ascending=False)
        .head(top)
        .sort_values(by="coefficient")
    )

    fig, ax = plt.subplots(figsize=(8, max(5, top * 0.35)))

    ax.barh(
        top_coefficients["feature"],
        top_coefficients["coefficient"]
    )

    ax.axvline(0, linestyle="--", linewidth=1)

    ax.set_title(f"Top {top} {model_name} coefficients")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    return fig, top_coefficients