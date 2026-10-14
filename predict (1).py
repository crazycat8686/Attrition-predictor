import json
import sys
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import shap
import xgboost as xgb

from attrition_common import (MODEL_FILE, METADATA_FILE, prepare_row,
                              explain_in_words, suggest_improvements)

DEMO_EMPLOYEE = {
    'Age': 29, 'Gender': 'Male', 'Department': 'Sales', 'Designation': 'Executive',
    'EducationQualification': 'Graduate', 'MonthlySalary': 42000,
    'DateOfJoining': '2022-03-15', 'YearsWithCompany': 3, 'YearsInRole': 3,
    'AppraisalRating': 2, 'TrainingHours': 8, 'DoesOvertime': 'Yes',
    'JobSatisfaction': 2, 'WorkLifeBalance': 2, 'MaritalStatus': 'Single',
    'PreviousCompanies': 2, 'DistanceFromHome': 28, 'LeavesTaken': 15, 'City': 'Mumbai',
}


def load_artifacts():
    for f in (MODEL_FILE, METADATA_FILE):
        if not os.path.exists(f):
            sys.exit(f"'{f}' not found. Run 'python train.py' first.")
    with open(METADATA_FILE) as fh:
        meta = json.load(fh)
    model = xgb.XGBClassifier()
    model.load_model(MODEL_FILE)
    return model, meta


def ask_number(field, spec):
    lo, hi, med = spec['min'], spec['max'], spec.get('median', '')
    while True:
        raw = input(f"  {field} (range {lo:g} to {hi:g}, typical {med:g}): ").strip()
        if raw == "":
            print(f"    -> blank, using typical value {med:g}")
            return med
        try:
            val = float(raw)
        except ValueError:
            print("    Please enter a number.")
            continue
        if not (lo <= val <= hi):
            confirm = input(f"    {val:g} is outside the range seen in training data. Use anyway? (y/n): ")
            if confirm.strip().lower() != 'y':
                continue
            print("    -> note: predictions outside the training range are less reliable.")
        return val


def ask_category(field, spec):
    options = spec['options']
    print(f"  {field}:")
    for i, opt in enumerate(options, 1):
        print(f"     {i}. {opt}")
    while True:
        raw = input(f"    Pick 1-{len(options)} (or type the value): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        print("    Not a valid option.")


def ask_date(field, spec):
    while True:
        raw = input(f"  {field} (YYYY-MM-DD, e.g. {spec['example']}): ").strip()
        if raw == "":
            return spec['example']
        try:
            pd.to_datetime(raw)
            return raw
        except (ValueError, TypeError):
            print("    Could not read that date. Use YYYY-MM-DD.")


def collect_employee(meta):
    print("\nEnter the employee's details. Press Enter to accept the typical value.\n")
    employee = {}
    for field in meta['raw_input_columns']:
        spec = meta['fields'][field]
        if spec['type'] == 'number':
            employee[field] = ask_number(field, spec)
        elif spec['type'] == 'category':
            employee[field] = ask_category(field, spec)
        else:
            employee[field] = ask_date(field, spec)
    return employee


def main():
    model, meta = load_artifacts()
    m = meta['metrics']
    print(f"Loaded model (test AUC {m['test_auc']}, accuracy {m['test_accuracy']}, "
          f"recall {m['test_recall']}).")

    if '--demo' in sys.argv:
        employee = DEMO_EMPLOYEE
        print("Using the built-in demo employee.")
    else:
        employee = collect_employee(meta)

    row = prepare_row(employee, meta['training_columns'])

    risk = model.predict_proba(row)[0, 1]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(row)
    explanation = pd.Series(shap_values[0], index=meta['training_columns']).sort_values(
        key=abs, ascending=False)

    exp_obj = shap.Explanation(values=shap_values[0], base_values=explainer.expected_value,
                               data=row.iloc[0].values, feature_names=meta['training_columns'])
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(exp_obj, max_display=8, show=False)
    plt.tight_layout()
    plt.savefig('3_employee_waterfall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nPrinted: 3_employee_waterfall.png")

    print("\n--- PREDICTION ---")
    print(explain_in_words(row.iloc[0], explanation, risk))

    print("\n--- WHAT THE MODEL WEIGHED ---")
    for feat, val in explanation.head(6).items():
        arrow = "UP  " if val > 0 else "DOWN"
        print(f"  {feat:<28} risk {arrow}  (impact {val:+.3f})")

    print("\n--- SUGGESTED ACTIONS ---")
    print(suggest_improvements(explanation))

    print(f"\nNote: this model catches roughly {m['test_recall']*100:.0f}% of people who "
          f"actually leave, so treat a low score as 'no flag raised', not 'definitely safe'.")


if __name__ == '__main__':
    main()
