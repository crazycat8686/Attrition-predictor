import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shap

DATA_FILE = 'HR_Attrition_Indian_Dataset.csv'
MODEL_FILE = 'model.json'
METADATA_FILE = 'model_metadata.json'

RAW_INPUT_COLUMNS = ['Age', 'Gender', 'Department', 'Designation', 'EducationQualification',
                     'MonthlySalary', 'DateOfJoining', 'YearsWithCompany', 'YearsInRole',
                     'AppraisalRating', 'TrainingHours', 'DoesOvertime', 'JobSatisfaction',
                     'WorkLifeBalance', 'MaritalStatus', 'PreviousCompanies',
                     'DistanceFromHome', 'LeavesTaken', 'City']

BEST_PARAMS = {
    'n_estimators': 376, 'max_depth': 2, 'learning_rate': 0.0692,
    'subsample': 0.8721, 'colsample_bytree': 0.826, 'min_child_weight': 6,
    'gamma': 0.2243, 'reg_alpha': 0.1788, 'reg_lambda': 1.4162, 'scale_pos_weight': 1.68
}

FEATURE_INFO = {
    'JobSatisfaction':   {'name': 'job satisfaction', 'scale': (1, 5)},
    'AppraisalRating':   {'name': 'appraisal rating', 'scale': (1, 5)},
    'WorkLifeBalance':   {'name': 'work-life balance', 'scale': (1, 4)},
    'DoesOvertime_Yes':  {'name': 'working overtime', 'binary': True},
    'LowSatHighOT':      {'name': 'being unhappy while also working overtime', 'binary': True},
    'DistanceFromHome':  {'name': 'commute distance', 'unit': 'km'},
    'MonthlySalary':     {'name': 'salary', 'unit': 'INR'},
    'YearsWithCompany':  {'name': 'tenure at the company', 'unit': 'years'},
    'YearsInRole':       {'name': 'time in current role', 'unit': 'years'},
    'PreviousCompanies': {'name': 'number of previous companies worked at', 'unit': ''},
    'TrainingHours':     {'name': 'training hours', 'unit': 'hours'},
    'LeavesTaken':       {'name': 'leave days taken', 'unit': 'days'},
    'LeavesPerYear':     {'name': 'leave days taken per year', 'unit': 'days/year'},
    'RoleTenureRatio':   {'name': 'share of their tenure spent in the current role', 'unit': ''},
    'SalaryPerYearExp':  {'name': 'salary relative to years of tenure', 'unit': 'INR/year'},
    'SatisfactionAppraisalGap': {'name': 'the gap between how well they are rated and how satisfied they feel', 'gap': True},
    'Age':               {'name': 'age', 'unit': 'years'},
}

SUGGESTIONS = {
    'JobSatisfaction':          "Have a direct 1:1 to find the specific sources of dissatisfaction, rather than assuming it is pay-related.",
    'AppraisalRating':          "Check whether the low rating reflects a real performance gap or a mismatch in expectations and support; consider a coaching plan.",
    'WorkLifeBalance':          "Review current workload and deadlines; consider flexible hours or redistributing tasks.",
    'DoesOvertime_Yes':         "Investigate whether the overtime comes from understaffing, poor task estimation, or an unsustainable individual workload.",
    'LowSatHighOT':             "This is a burnout-risk combination - prioritise an immediate check-in before it compounds.",
    'SatisfactionAppraisalGap': "Compare their rating against how satisfied they say they are - a mismatch in either direction is worth a direct conversation.",
    'DistanceFromHome':         "Explore remote or hybrid flexibility if the role allows it.",
    'YearsWithCompany':         "Long-tenured people leaving often signals stagnation - check when they were last promoted or given new responsibility.",
    'YearsInRole':              "A long stretch in the same role without change is a stagnation signal - discuss next steps or a lateral move.",
    'PreviousCompanies':        "A history of frequent job changes may need stronger early engagement and onboarding investment.",
    'LeavesPerYear':            "Unusual leave patterns can precede an exit - worth a supportive check-in on workload and wellbeing.",
}


def engineer_features(X_raw):
    X = X_raw.copy()
    X = X.drop(columns=['DateOfJoining'])
    X['RoleTenureRatio'] = X['YearsInRole'] / (X['YearsWithCompany'] + 1)
    X['LeavesPerYear'] = X['LeavesTaken'] / (X['YearsWithCompany'] + 1)
    X['SalaryPerYearExp'] = X['MonthlySalary'] / (X['YearsWithCompany'] + 1)
    X['SatisfactionAppraisalGap'] = X['AppraisalRating'] - X['JobSatisfaction']
    X['LowSatHighOT'] = ((X['JobSatisfaction'] <= 2) & (X['DoesOvertime'] == 'Yes')).astype(int)
    return X


def prepare_row(raw_dict, training_columns):
    row = engineer_features(pd.DataFrame([raw_dict]))
    text_cols = [c for c in row.columns if not pd.api.types.is_numeric_dtype(row[c])]
    row = pd.get_dummies(row, columns=text_cols)
    return row.reindex(columns=training_columns, fill_value=0)


def describe_value(feat, value):
    info = FEATURE_INFO.get(feat, {'name': feat})
    name = info['name']
    if info.get('binary'):
        return name if value else f"not {name}"
    if 'scale' in info:
        lo, hi = info['scale']
        level = "low" if value <= lo + 1 else "high" if value >= hi - 1 else "moderate"
        return f"{name} is {level} ({int(value)}/{hi})"
    if info.get('gap'):
        if value > 0:
            return f"{name} is notable - rated better than they feel"
        if value < 0:
            return f"{name} is notable - they feel better than their rating reflects"
        return f"{name} is balanced"
    unit = info.get('unit', '')
    return f"{name} is {value:.0f}{(' ' + unit) if unit else ''}"


def explain_in_words(engineered_row, explanation_series, risk_score, top_n=4):
    verdict = "predicted to LEAVE" if risk_score >= 0.5 else "predicted to STAY"
    top_features = explanation_series.head(top_n)
    up = [f for f in top_features.index if top_features[f] > 0]
    down = [f for f in top_features.index if top_features[f] < 0]

    parts = [f"This employee is {verdict} (risk score: {risk_score*100:.0f}%)."]
    if up:
        parts.append("The main factors pushing risk UP: "
                     + "; ".join(describe_value(f, engineered_row[f]) for f in up) + ".")
    if down:
        parts.append("The main factors pulling risk DOWN: "
                     + "; ".join(describe_value(f, engineered_row[f]) for f in down) + ".")
    return " ".join(parts)


def suggest_improvements(explanation_series, top_n=4):
    up = [f for f in explanation_series.head(top_n).index if explanation_series[f] > 0]
    lines = [f"- {SUGGESTIONS[f]}" for f in up if f in SUGGESTIONS]
    if not lines:
        return "- No single risk factor is dominant enough here to act on specifically."
    return "\n".join(lines)


def generate_correlation_graphs(df, target_col=None, save_prefix='1_correlation', max_cols=20):
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.shape[1] > max_cols:
        numeric_df = numeric_df[numeric_df.var().sort_values(ascending=False).head(max_cols).index]
    corr = numeric_df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={'label': 'Correlation'})
    plt.title('Correlation Matrix')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_heatmap.png', dpi=150)
    plt.close()
    print(f"Printed: {save_prefix}_heatmap.png")

    if target_col and target_col in corr.columns:
        tc = corr[target_col].drop(target_col).sort_values()
        plt.figure(figsize=(9, max(4, len(tc) * 0.4)))
        plt.barh(tc.index, tc.values, color=['#d62728' if v < 0 else '#2ca02c' for v in tc.values])
        plt.axvline(0, color='black', linewidth=0.8)
        plt.xlabel(f'Correlation with {target_col}')
        plt.title(f'What Correlates With "{target_col}"?')
        plt.tight_layout()
        plt.savefig(f'{save_prefix}_ranked.png', dpi=150)
        plt.close()
        print(f"Printed: {save_prefix}_ranked.png")


def generate_feature_importance_graphs(model, X_test, save_prefix='2'):
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(X_test)
    top10 = pd.Series(np.abs(vals).mean(axis=0), index=X_test.columns).sort_values(ascending=False).head(10)

    plt.figure(figsize=(9, 6))
    plt.barh(top10.index[::-1], top10.values[::-1], color='#1f77b4')
    plt.xlabel('Average impact on prediction (mean |SHAP value|)')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_feature_importance.png', dpi=150)
    plt.close()
    print(f"Printed: {save_prefix}_feature_importance.png")

    plt.figure(figsize=(9, 7))
    shap.summary_plot(vals, X_test, show=False, max_display=10)
    plt.tight_layout()
    plt.savefig(f'{save_prefix}b_shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Printed: {save_prefix}b_shap_summary.png")
