"""
eda.py - reproduces Figure 1 and Figure 2 of the attrition paper.

Usage (from the same folder as the CSV):
    python eda.py                                  # uses HR_Attrition_Indian_Dataset.csv
    python eda.py path/to/your_file.csv            # or point to another file

Outputs (300 dpi):
    fig1_demographics.png   - (a) department, (b) city, (c) gender, (d) department x city heatmap
    fig2_behavioural.png    - (a) age KDE + t-test, (b) overtime, (c) sentiment ratings, (d) correlations

Uses the same cleaning rule as train.py so every figure is based on the same rows.
Figures 3 and 4 (correlation matrix and ranked correlations) are produced by train.py.
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats

DATA_FILE = sys.argv[1] if len(sys.argv) > 1 else 'HR_Attrition_Indian_Dataset.csv'
DPI = 300

# ---------------------------------------------------------------- load + clean (same as train.py)
df = pd.read_csv(DATA_FILE)
df['AttritionFlag'] = (df['LeftCompany'] == 'Yes').astype(int)
before = len(df)
df = df[(df['Age'] - df['YearsWithCompany']) >= 18].copy()
print(f"Rows: {before} -> {len(df)} after cleaning (removed {before - len(df)}). "
      f"Overall attrition: {df['AttritionFlag'].mean() * 100:.1f}%")

plt.rcParams.update({'font.size': 10, 'axes.titleweight': 'bold'})


def rate_bar(ax, col, palette, title, rotation=0):
    """Bar chart of attrition rate (%) by a categorical column, highest first."""
    rates = (df.groupby(col)['AttritionFlag'].mean() * 100).sort_values(ascending=False)
    ax.bar(rates.index, rates.values, color=sns.color_palette(palette, len(rates)))
    for i, v in enumerate(rates.values):
        ax.text(i, v + 0.6, f'{v:.1f}%', ha='center', fontsize=9)
    ax.set_ylim(0, 48)
    ax.set_ylabel('Attrition Rate (%)')
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=rotation)
    if rotation:
        plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')


# ---------------------------------------------------------------- FIGURE 1
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
rate_bar(axes[0, 0], 'Department', 'Blues_r', '(a) Attrition Rate by Department')
rate_bar(axes[0, 1], 'City', 'Greens_r', '(b) Attrition Rate by City', rotation=25)
rate_bar(axes[1, 0], 'Gender', 'Purples_r', '(c) Attrition Rate by Gender')

pivot = df.pivot_table(values='AttritionFlag', index='Department', columns='City', aggfunc='mean') * 100
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', linewidths=0.5,
            cbar_kws={'label': 'Attrition Rate (%)'}, ax=axes[1, 1])
axes[1, 1].set_title('(d) Department × City Interaction Heatmap')
axes[1, 1].set_xlabel('')
axes[1, 1].set_ylabel('')

plt.tight_layout()
plt.savefig('fig1_demographics.png', dpi=DPI, bbox_inches='tight')
plt.close()
print('Saved fig1_demographics.png')

# Cell sizes behind the heatmap - useful for the "interpret cautiously" caveat in the paper
cell_n = df.pivot_table(values='AttritionFlag', index='Department', columns='City', aggfunc='count')
print('\nDepartment x City cell sizes (n):\n', cell_n.to_string())

# ---------------------------------------------------------------- FIGURE 2
fig, axes = plt.subplots(2, 2, figsize=(16, 12.5))

# (a) Age KDE by attrition status + independent-samples t-test
ax = axes[0, 0]
retained = df.loc[df['AttritionFlag'] == 0, 'Age']
attrited = df.loc[df['AttritionFlag'] == 1, 'Age']
sns.kdeplot(retained, fill=True, alpha=0.25, color='#1f4e79', label='Retained (No)', ax=ax)
sns.kdeplot(attrited, fill=True, alpha=0.25, color='#d95f02', label='Attrited (Yes)', ax=ax)
t_stat, p_val = stats.ttest_ind(retained, attrited)
sig = 'Not sig.' if p_val >= 0.05 else 'Sig.'
ax.text(0.04, 0.88, f't-stat = {t_stat:.2f}\np-value = {p_val:.3f} ({sig})', transform=ax.transAxes,
        va='top', bbox=dict(boxstyle='round', facecolor='white', edgecolor='black'))
ax.set_title('(a) Age Distribution by Attrition Status (KDE)')
ax.set_xlabel('Age (Years)')
ax.set_ylabel('Density')
ax.legend()
print(f'\nAge t-test: t = {t_stat:.3f}, p = {p_val:.4f}')

# (b) Overtime
ax = axes[0, 1]
ot = (df.groupby('DoesOvertime')['AttritionFlag'].mean() * 100).reindex(['No', 'Yes'])
ax.bar(ot.index, ot.values, color=['#74a9cf', '#e6735c'])
for i, v in enumerate(ot.values):
    ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=11)
ax.set_ylim(0, 55)
ax.set_title('(b) Impact of Overtime on Attrition Rate (%)')
ax.set_xlabel('DoesOvertime')
ax.set_ylabel('Attrition Rate (%)')

# Chi-square test for overtime (H4) - printed so it can go into the paper
chi2, p_ot, _, _ = stats.chi2_contingency(pd.crosstab(df['DoesOvertime'], df['AttritionFlag']))
print(f'Overtime chi-square: chi2 = {chi2:.2f}, p = {p_ot:.3g}')

# (c) Attrition by sentiment ratings
ax = axes[1, 0]
rows = []
for feat, label in [('JobSatisfaction', 'Job Satisfaction'),
                    ('WorkLifeBalance', 'Work-Life Balance'),
                    ('AppraisalRating', 'Appraisal Rating')]:
    r = df.groupby(feat)['AttritionFlag'].mean() * 100
    rows += [{'Rating Score': int(k), 'Attrition Rate (%)': v, 'Feature': label} for k, v in r.items()]
long = pd.DataFrame(rows)
sns.barplot(data=long, x='Rating Score', y='Attrition Rate (%)', hue='Feature',
            palette=['#66c2a5', '#fc8d62', '#8da0cb'], ax=ax)
ax.set_title('(c) Attrition by Workplace Sentiment Ratings (1-5)')
ax.set_xlabel('Rating Score')
ax.set_ylabel('Attrition Rate (%)')
ax.set_ylim(0, 65)
ax.legend(title=None)

# (d) Point-biserial correlation with attrition
ax = axes[1, 1]
numeric = df.select_dtypes('number').drop(columns=['AttritionFlag'])
corr = numeric.corrwith(df['AttritionFlag']).sort_values()  # most negative first
ax.barh(corr.index, corr.values, color=['#c0621f' if v < 0 else '#2f5a8a' for v in corr.values])
ax.invert_yaxis()  # most negative at the top
ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_title('(d) Point-Biserial Correlation with Attrition')
ax.set_xlabel('Correlation Coefficient (r)')
ax.set_ylabel('Feature')

plt.tight_layout()
plt.savefig('fig2_behavioural.png', dpi=DPI, bbox_inches='tight')
plt.close()
print('Saved fig2_behavioural.png')
