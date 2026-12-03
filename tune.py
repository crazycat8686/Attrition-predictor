"""
tune.py - cross-validated hyperparameter search for the XGBoost model.

Run from the same folder as train.py and attrition_common.py:
    python3 tune.py

What it does
    1. Uses the same cleaning, feature engineering and stratified 80/20 split (seed 42) as train.py.
    2. Runs a randomised search with 5-fold stratified cross-validation on the TRAINING set only,
       scored by ROC-AUC. The test set is never touched during the search.
    3. Scores the best model on the test set once, and compares it with the current BEST_PARAMS.

Outputs
    best_params.json       the parameters found by the search
    Console                best CV AUC, test metrics of the new model and of the current BEST_PARAMS

Paper wording if you adopt the result (update BEST_PARAMS in attrition_common.py, re-run train.py,
baselines.py and predict.py, then refresh Table 1 and the numbers quoted in Section 4):
    "Hyperparameters were selected by randomised search (60 candidates, 5-fold stratified
     cross-validation on the training set, ROC-AUC as the criterion)."
"""
import json
import warnings

import pandas as pd
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from attrition_common import BEST_PARAMS, DATA_FILE, engineer_features

warnings.filterwarnings('ignore', category=RuntimeWarning)
RANDOM_STATE = 42
N_ITER = 60

# ---- same preparation as train.py ------------------------------------------------------------
df = pd.read_csv(DATA_FILE)
df['AttritionFlag'] = (df['LeftCompany'] == 'Yes').astype(int)
df = df[(df['Age'] - df['YearsWithCompany']) >= 18].copy()
y = df['AttritionFlag']
X = engineer_features(df.drop(columns=['EmployeeID', 'FullName', 'LeftCompany', 'AttritionFlag']))
text_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
X = pd.get_dummies(X, columns=text_cols, drop_first=True).astype(float)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# Class weight fixed at the training-set negative/positive ratio (standard guidance); AUC cannot choose it.
spw = float(round((y_train == 0).sum() / (y_train == 1).sum(), 2))
print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}, scale_pos_weight fixed at {spw}")

# ---- randomised search on the training set only ----------------------------------------------
space = {
    'n_estimators': randint(100, 600),
    'max_depth': randint(2, 7),
    'learning_rate': loguniform(0.005, 0.2),
    'subsample': uniform(0.5, 0.5),          # 0.5 - 1.0
    'colsample_bytree': uniform(0.5, 0.5),   # 0.5 - 1.0
    'min_child_weight': randint(1, 8),
    'gamma': uniform(0, 1),
    'reg_alpha': uniform(0, 1),
    'reg_lambda': uniform(0.5, 2.5),
}
base = xgb.XGBClassifier(scale_pos_weight=spw, eval_metric='logloss', random_state=RANDOM_STATE)
search = RandomizedSearchCV(
    base, space, n_iter=N_ITER, scoring='roc_auc',
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    random_state=RANDOM_STATE, n_jobs=-1, refit=True, verbose=1)
search.fit(X_train, y_train)

best = {k: (round(float(v), 4) if isinstance(v, float) else int(v)) for k, v in search.best_params_.items()}
best['scale_pos_weight'] = spw
print(f"\nBest 5-fold CV AUC (training set): {search.best_score_:.3f}")
print("Best parameters:", best)
with open('best_params.json', 'w') as f:
    json.dump(best, f, indent=2)
print("Saved best_params.json")


# ---- one look at the test set ----------------------------------------------------------------
def report(name, model):
    p = model.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)
    print(f"  {name:<22} AUC {roc_auc_score(y_test, p):.3f}  acc {accuracy_score(y_test, pred):.3f}  "
          f"prec {precision_score(y_test, pred):.3f}  recall {recall_score(y_test, pred):.3f}  "
          f"mean risk {p.mean():.3f}")


print("\nTest-set results (observed attrition rate: %.3f)" % y_test.mean())
final = xgb.XGBClassifier(**best, eval_metric='logloss', random_state=RANDOM_STATE).fit(X_train, y_train)
report('Newly tuned', final)
current = xgb.XGBClassifier(**BEST_PARAMS, eval_metric='logloss', random_state=RANDOM_STATE).fit(X_train, y_train)
report('Current BEST_PARAMS', current)
