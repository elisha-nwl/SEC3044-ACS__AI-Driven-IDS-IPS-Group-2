import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

DATASETS = {
    "CIC-IDS2017": r"D:\Advanced Topics in Computer Security\Assignment\Member 2\CICIDS2017_output\CICIDS2017_output",
    "UNSW-NB15": r"D:\Advanced Topics in Computer Security\Assignment\Member 2\UNSW_output\UNSW_output",
}

os.makedirs("eval_results", exist_ok=True)
summary_rows = []

for name, folder in DATASETS.items():
    print(f"\n=== Processing {name} ===")
    train_df = pd.read_parquet(os.path.join(folder, "train.parquet"))
    test_df = pd.read_parquet(os.path.join(folder, "test.parquet"))

    with open(os.path.join(folder, "features.json"), "r") as f:
        feat_meta = json.load(f)
    with open(os.path.join(folder, "class_weights.json"), "r") as f:
        cw_raw = json.load(f)

    # Handle features.json whether it is a list of feature names or a dict
    if isinstance(feat_meta, list):
        feature_cols = feat_meta
    else:
        feature_cols = feat_meta.get("features") or feat_meta.get("selected_features")

    # Auto-detect label column if not in features
    label_candidates = [c for c in train_df.columns if c not in feature_cols]
    label_col = "label" if "label" in label_candidates else label_candidates[-1]

    X_train, y_train = train_df[feature_cols], train_df[label_col]
    X_test, y_test = test_df[feature_cols], test_df[label_col]

    # Use balanced weights directly when class_weights.json keys are string names (e.g. 'BENIGN')
    # and y_train is integer-encoded
    if pd.api.types.is_integer_dtype(y_train) and not all(k.isdigit() for k in cw_raw.keys()):
        cw_param = "balanced"
    elif pd.api.types.is_integer_dtype(y_train):
        cw_param = {int(k): float(v) for k, v in cw_raw.items()}
    else:
        cw_param = {k: float(v) for k, v in cw_raw.items()}

    # --- TEMPORARY MEMBER 3 BASELINE (Swap with Aleesa's .joblib/.pkl models later) ---
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight=cw_param,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    joblib.dump(model, f"eval_results/{name}_rf_baseline.joblib")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # --- MEMBER 5 METRICS ---
    is_binary = len(np.unique(y_test)) == 2
    avg = "binary" if is_binary else "weighted"

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec = recall_score(y_test, y_pred, average=avg, zero_division=0)  # Detection Rate (TPR)
    f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    if is_binary:
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        auc = roc_auc_score(y_test, y_proba[:, 1])
    else:
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
        fpr = np.mean(fp / (fp + tn))
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")

    summary_rows.append({
        "Dataset": name,
        "Model": "Random Forest (Baseline)",
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall (DR)": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4),
        "FPR": round(fpr, 4),
    })

    # --- CONFUSION MATRIX PLOT ---
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} - Confusion Matrix (RF Baseline)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"eval_results/{name}_cm.png", dpi=300)
    plt.close()

    # --- ROC CURVE (Binary) ---
    if is_binary:
        fpr_curve, tpr_curve, _ = roc_curve(y_test, y_proba[:, 1])
        plt.figure(figsize=(6, 5))
        plt.plot(fpr_curve, tpr_curve, label=f"RF (AUC = {auc:.4f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.title(f"{name} - ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f"eval_results/{name}_roc.png", dpi=300)
        plt.close()

results_df = pd.DataFrame(summary_rows)
results_df.to_csv("eval_results/metrics_summary.csv", index=False)
print("\nSummary Metrics:")
print(results_df.to_string(index=False))