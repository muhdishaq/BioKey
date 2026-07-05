from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import config


BASE_DIR = Path(__file__).resolve().parent
FEATURE_FILE = BASE_DIR / "vault" / "signatures" / "biometric_features_final.csv"
MODEL_FILE = BASE_DIR / "vault" / "models" / "model_bundle.pkl"
REPORT_FILE = BASE_DIR / "ai_results_report.txt"
IMAGE_FILE = BASE_DIR / "ai_results_report.png"
GRAPH_FILE = BASE_DIR / "ai_results_graphs.png"


def label_to_target(value):
    value = str(value).strip().lower()
    if value in {"legitimate", "genuine", "real", "owner", "1"}:
        return 1
    return 0


def percent(value):
    return f"{value * 100:.2f}%"


def save_results_image(output):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 14), facecolor="white")
    fig.text(
        0.05,
        0.97,
        "BioKey AI Results Report",
        fontsize=22,
        fontweight="bold",
        color="#111827",
        va="top",
    )
    fig.text(
        0.05,
        0.935,
        "Mouse-behavior biometric model evaluation summary",
        fontsize=12,
        color="#4b5563",
        va="top",
    )
    fig.text(
        0.05,
        0.90,
        output.strip(),
        fontsize=9.2,
        family="monospace",
        color="#111827",
        va="top",
        linespacing=1.25,
    )
    plt.axis("off")
    plt.savefig(IMAGE_FILE, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_results_graphs(
    y_test,
    predictions,
    probabilities,
    threshold,
    feature_cols,
    bundle,
):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve, auc

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="white")
    fig.suptitle("BioKey AI Model Results", fontsize=18, fontweight="bold")

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Imposter", "Legitimate"],
    ).plot(ax=axes[0, 0], cmap="Blues", colorbar=False)
    axes[0, 0].set_title("Confusion Matrix")

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(fpr, tpr)
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc).plot(ax=axes[0, 1])
    axes[0, 1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0, 1].set_title("ROC Curve")

    axes[1, 0].hist(
        probabilities[y_test == 0],
        bins=25,
        alpha=0.70,
        label="Imposter",
        color="#ef4444",
    )
    axes[1, 0].hist(
        probabilities[y_test == 1],
        bins=25,
        alpha=0.70,
        label="Legitimate",
        color="#10b981",
    )
    axes[1, 0].axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Threshold {threshold:.3f}",
    )
    axes[1, 0].set_title("AI Probability Distribution")
    axes[1, 0].set_xlabel("Probability of Legitimate User")
    axes[1, 0].set_ylabel("Number of Samples")
    axes[1, 0].legend()

    importances = None
    model = bundle.get("model")
    try:
        estimators = dict(model.named_estimators_)
        if "xgb" in estimators and hasattr(estimators["xgb"], "feature_importances_"):
            importances = estimators["xgb"].feature_importances_
        elif "rf" in estimators and hasattr(estimators["rf"], "feature_importances_"):
            importances = estimators["rf"].feature_importances_
    except Exception:
        pass

    if importances is None and hasattr(model, "feature_importances_"):
        importances = model.feature_importances_

    if importances is not None:
        top_count = min(10, len(feature_cols))
        top_idx = np.argsort(importances)[-top_count:]
        top_names = [feature_cols[i] for i in top_idx]
        top_values = importances[top_idx]

        axes[1, 1].barh(top_names, top_values, color="#2563eb")
        axes[1, 1].set_title("Top AI Feature Importance")
        axes[1, 1].set_xlabel("Importance Score")
    else:
        axes[1, 1].axis("off")
        axes[1, 1].text(
            0.5,
            0.5,
            "Feature importance is not available\nfor this saved model.",
            ha="center",
            va="center",
            fontsize=12,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(GRAPH_FILE, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Feature file not found: {FEATURE_FILE}")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    df = pd.read_csv(FEATURE_FILE)
    bundle = joblib.load(MODEL_FILE)

    if "target" not in df.columns:
        if "user_type" not in df.columns:
            raise ValueError("CSV must contain either 'target' or 'user_type'.")
        df["target"] = df["user_type"].apply(label_to_target)

    feature_cols = [col for col in bundle.get("features", []) if col in df.columns]
    if not feature_cols:
        feature_cols = [
            col
            for col in getattr(config, "FEATURE_COLUMNS", [])
            if col in df.columns
        ]

    if not feature_cols:
        raise ValueError("No usable AI feature columns were found.")

    X = df[feature_cols]
    y = df["target"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))

    X_test_scaled = scaler.transform(X_test)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    far = fp / (fp + tn) if (fp + tn) else 0.0
    frr = fn / (fn + tp) if (fn + tp) else 0.0
    eer = float(bundle.get("eer_value", (far + frr) / 2))

    try:
        roc_auc = roc_auc_score(y_test, probabilities)
    except ValueError:
        roc_auc = float("nan")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Imposter", "Legitimate"],
        zero_division=0,
    )

    output = f"""
BIOKEY AI RESULTS REPORT
========================

Model Used:
- Hybrid machine learning model saved in: {MODEL_FILE}
- The model uses an ensemble classifier with behavioral biometric features.
- The AI compares mouse behavior patterns against genuine and imposter samples.

Dataset Used:
- Feature file: {FEATURE_FILE}
- Total samples: {len(df)}
- Legitimate samples: {int((y == 1).sum())}
- Imposter samples: {int((y == 0).sum())}
- Features used: {len(feature_cols)}

AI Result Summary:
- Accuracy: {percent(accuracy)}
- EER Threshold: {threshold:.4f}
- EER: {percent(eer)}
- FAR: {percent(far)}
- FRR: {percent(frr)}
- ROC-AUC: {roc_auc:.4f}

Confusion Matrix:
                Predicted Imposter   Predicted Legitimate
Actual Imposter        {tn:<8}             {fp:<8}
Actual Legitimate      {fn:<8}             {tp:<8}

Classification Report:
{report}

Result Explanation:
The AI model analyzes mouse movement behavior and produces a probability score.
If the score is greater than or equal to the EER threshold, the user is classified
as Legitimate. If the score is below the threshold, the user is classified as an
Imposter or suspicious user.

A high accuracy and ROC-AUC value show that the model can separate legitimate
and imposter behavior effectively. FAR shows how often imposters are wrongly
accepted, while FRR shows how often legitimate users are wrongly rejected.
"""

    print(output)
    REPORT_FILE.write_text(output, encoding="utf-8")
    save_results_image(output)
    save_results_graphs(
        y_test,
        predictions,
        probabilities,
        threshold,
        feature_cols,
        bundle,
    )
    print(f"\nReport saved to: {REPORT_FILE}")
    print(f"Image saved to: {IMAGE_FILE}")
    print(f"Graphs saved to: {GRAPH_FILE}")


if __name__ == "__main__":
    main()
