"""
baselines.py - baseline models, cross-validation and a calibration check.

Run from the same folder as train.py and attrition_common.py:
    python3 baselines.py

It uses the same cleaning, feature engineering, stratified 80/20 split and random seed (42) as
train.py, so every model is scored on exactly the same test employees.

Outputs:
    model_comparison.csv   one row per model (test AUC, accuracy, precision, recall, F1, 5-fold CV AUC)
    Console: majority-class baseline and a calibration check of the XGBoost risk scores.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attrition_common import BEST_PARAMS, DATA_FILE, engineer_features

RANDOM_STATE = 42

# ---- same preparation as train.py -------------------------------------------------------------
df = pd.read_csv(DATA_FILE)
df['AttritionFlag'] = (df['LeftCompany'] == 'Yes').astype(int)
df = df[(df['Age'] - df['YearsWithCompany']) >= 18].copy()

y = df['AttritionFlag']
X = engineer_features(df.drop(columns=['EmployeeID', 'FullName', 'LeftCompany', 'AttritionFlag']))
text_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
X = pd.get_dummies(X, columns=text_cols, drop_first=True).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}")

# ---- models -----------------------------------------------------------------------------------
models = {
    'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    'Random forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            random_state=RANDOM_STATE, n_jobs=-1),
}
try:
    import xgboost as xgb
    models['XGBoost (tuned)'] = xgb.XGBClassifier(**BEST_PARAMS, eval_metric='logloss',
                                                  random_state=RANDOM_STATE)
except ImportError:
    print("xgboost not installed: XGBoost row skipped.")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, fitted = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    fitted[name] = model
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    rows.append({
        'Model': name,
        'Test AUC': round(roc_auc_score(y_test, proba), 3),
        'Accuracy': round(accuracy_score(y_test, pred), 3),
        'Precision': round(precision_score(y_test, pred), 3),
        'Recall': round(recall_score(y_test, pred), 3),
        'F1': round(f1_score(y_test, pred), 3),
        'CV AUC (mean)': round(cv_auc.mean(), 3),
        'CV AUC (sd)': round(cv_auc.std(), 3),
    })

table = pd.DataFrame(rows)
print("\n" + table.to_string(index=False))
table.to_csv('model_comparison.csv', index=False)
print("\nSaved model_comparison.csv")

majority = max(y_test.mean(), 1 - y_test.mean())
print(f"Majority-class accuracy on the test set: {majority:.3f}")

# ---- calibration check ------------------------------------------------------------------------
# The tuned XGBoost uses scale_pos_weight, which pushes predicted probabilities upward. If the mean
# predicted risk is well above the observed attrition rate, the scores should be recalibrated before
# they are summed into expected leaver headcounts (Section 5.3 of the paper).
print("\nCalibration check (test set): observed attrition rate vs mean predicted risk")
print(f"  Observed attrition rate: {y_test.mean():.3f}")
for name, model in fitted.items():
    p = model.predict_proba(X_test)[:, 1]
    print(f"  {name:<22} mean risk = {p.mean():.3f}   Brier score = {brier_score_loss(y_test, p):.3f}")
