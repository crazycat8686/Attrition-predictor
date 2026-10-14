import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import xgboost as xgb

from attrition_common import (DATA_FILE, MODEL_FILE, METADATA_FILE, RAW_INPUT_COLUMNS,
                              BEST_PARAMS, engineer_features, generate_correlation_graphs,
                              generate_feature_importance_graphs)

RANDOM_STATE = 42

df = pd.read_csv(DATA_FILE)
df['AttritionFlag'] = (df['LeftCompany'] == 'Yes').astype(int)

before = len(df)
df = df[(df['Age'] - df['YearsWithCompany']) >= 18].copy()
print(f"Data cleaning: removed {before - len(df)} rows with impossible implied joining age (<18)")

y = df['AttritionFlag']
X_raw = df.drop(columns=['EmployeeID', 'FullName', 'LeftCompany', 'AttritionFlag'])

X = engineer_features(X_raw)
text_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
X = pd.get_dummies(X, columns=text_cols, drop_first=True)
TRAINING_COLUMNS = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

model = xgb.XGBClassifier(**BEST_PARAMS, eval_metric='logloss', random_state=RANDOM_STATE)
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
pred = model.predict(X_test)
test_auc = roc_auc_score(y_test, proba)
test_acc = accuracy_score(y_test, pred)
test_prec = precision_score(y_test, pred)
test_rec = recall_score(y_test, pred)
print(f"Model trained. Test AUC = {test_auc:.3f}, Accuracy = {test_acc:.3f}, "
      f"Precision = {test_prec:.3f}, Recall = {test_rec:.3f}")

generate_correlation_graphs(df, target_col='AttritionFlag')
generate_feature_importance_graphs(model, X_test)

model.save_model(MODEL_FILE)
print(f"Printed: {MODEL_FILE}")

metadata = {
    'training_columns': TRAINING_COLUMNS,
    'raw_input_columns': RAW_INPUT_COLUMNS,
    'metrics': {'test_auc': round(test_auc, 4), 'test_accuracy': round(test_acc, 4),
                'test_precision': round(test_prec, 4), 'test_recall': round(test_rec, 4)},
    'fields': {}
}

for col in RAW_INPUT_COLUMNS:
    if col == 'DateOfJoining':
        metadata['fields'][col] = {'type': 'date', 'example': '2022-03-15'}
    elif not pd.api.types.is_numeric_dtype(df[col]):
        metadata['fields'][col] = {'type': 'category',
                                   'options': sorted(df[col].dropna().unique().tolist())}
    else:
        metadata['fields'][col] = {'type': 'number',
                                   'min': float(df[col].min()), 'max': float(df[col].max()),
                                   'median': float(df[col].median())}

with open(METADATA_FILE, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"Printed: {METADATA_FILE}")
