import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    roc_auc_score,
    recall_score,
    precision_score,
)
from sklearn.model_selection import train_test_split

DATA = os.path.expanduser("~/data")
OUT = os.path.expanduser("~/lab_model.joblib")
SESSIONS = {"benign": 0, "portscan": 1, "synflood": 1, "bruteforce": 1}
DROP = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
USE_STRATIFIED_SPLIT = True  # Set False for chronological 70/30 per session

frames = []
for name, y in SESSIONS.items():
    path = os.path.join(DATA, name + ".csv")
    if not os.path.exists(path):
        print("skipping (no file):", name)
        continue
    d = pd.read_csv(path)
    d = d.drop(columns=[c for c in DROP if c in d.columns])
    d = d.select_dtypes("number").copy()
    d = d.replace([np.inf, -np.inf], np.nan)
    d["y"] = y
    d["session"] = name
    d["order_idx"] = np.arange(len(d))
    frames.append(d)
    print(f"{name:<11} flows={len(d)}")

if not frames:
    raise RuntimeError(f"No session CSV files found in {DATA}")

full = pd.concat(frames, ignore_index=True)
feats = [c for c in full.columns if c not in ("y", "session", "order_idx")]

if USE_STRATIFIED_SPLIT:
    tr, te = train_test_split(
        full, test_size=0.30, random_state=42, stratify=full["session"]
    )
else:
    tr_list, te_list = [], []
    for _, grp in full.groupby("session", sort=False):
        cut = int(len(grp) * 0.70)
        tr_list.append(grp.iloc[:cut])
        te_list.append(grp.iloc[cut:])
    tr, te = pd.concat(tr_list), pd.concat(te_list)

medians = tr[feats].median().fillna(0.0)
Xtr = tr[feats].fillna(medians)
Xte = te[feats].fillna(medians)
ytr, yte = tr["y"], te["y"]

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    eval_metric="logloss",
    n_jobs=2,
    random_state=42,
)
model.fit(Xtr, ytr)

p = model.predict_proba(Xte)[:, 1]
pred = (p >= 0.5).astype(int)

print(f"\n=== Held-out test (30% split): {len(te)} flows ===")
print(
    confusion_matrix(yte, pred, labels=[0, 1]),
    "(rows: true benign/attack, cols: predicted)",
)
print(f"accuracy  {(pred == yte).mean():.4f}")
print(
    f"precision {precision_score(yte, pred, zero_division=0):.4f}  "
    f"recall {recall_score(yte, pred, zero_division=0):.4f}  "
    f"F1 {f1_score(yte, pred, zero_division=0):.4f}"
)
if yte.nunique() > 1:
    print(f"ROC-AUC   {roc_auc_score(yte, p):.4f}")
fpr = ((pred == 1) & (yte == 0)).sum() / max(1, (yte == 0).sum())
print(f"false positive rate {fpr:.4f}")

print("\nFlows flagged as attack, per session:")
for name in SESSIONS:
    m = (te["session"] == name).values
    if m.any():
        print(f"  {name:<11} {pred[m].sum()}/{m.sum()}")

imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
print("\nTop 10 features:\n", imp.head(10).round(3).to_string())

joblib.dump(
    {"model": model, "features": feats, "medians": medians.to_dict(), "threshold": 0.5},
    OUT,
)
print("\nSaved model to", OUT)
