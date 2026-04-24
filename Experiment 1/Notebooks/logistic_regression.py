"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""

from google.colab import files

uploaded = files.upload()

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency


# Prepare data

# Load CSV
df = pd.read_csv(".csv") # Path to test dataset with predictions
# Ensure evaluation is binary or categorical
df['is_correct'] = df['is_correct'] #.astype(str)

# Contingency table: subreddit x evaluation
ct = pd.crosstab(df['subreddit'], df['is_correct'])

print("Contingency Table:")
print(ct)


# Global chi-square test + Cramer's V


chi2, p, dof, expected = chi2_contingency(ct)

# Compute Cramer's V manually
n = ct.sum().sum()
phi2 = chi2 / n
r, k = ct.shape
cramers_v = np.sqrt(phi2 / min((r - 1), (k - 1)))

print("\nChi-square test:")
print(f"χ² = {chi2:.4f},  p = {p:.6f},  dof = {dof}")

print("\nCramer's V:")
print(f"Cramer's V = {cramers_v:.4f}")


# Odds Ratios for each subreddit x reference


# Check binary requirement
if ct.shape[1] != 2:
    print("\nError: Odds ratios require binary evaluation (2 categories).")
else:
    eval_cats = ct.columns.tolist()
    E0, E1 = eval_cats[0], eval_cats[1]

    # Choose reference subreddit (largest N)
    ref = df['subreddit'].value_counts().idxmax()

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# Load CSV if needed
df = pd.read_csv(".csv") # Path to test dataset with predictions

# Check if file has correct columns
df = df.dropna(subset=['subreddit'])
df['is_correct'] = pd.to_numeric(df['is_correct'], errors='coerce').fillna(0).astype(int)

# Ensure values are categorical with stable order
df['subreddit'] = pd.Categorical(df['subreddit'], categories=sorted(df['subreddit'].unique()), ordered=False)

# Choose reference category
ref_cat = df['subreddit'].value_counts().idxmax()

# Fit logistic regression
model = smf.logit('is_correct ~ C(subreddit, Treatment(reference="%s"))' % ref_cat, data=df).fit()
print(model.summary())

# Odds ratios
odds_ratios = pd.DataFrame({
    'coef': model.params,
    'odds_ratio': model.params.apply(lambda x: round(np.exp(x), 3))
})
print("\nOdds Ratios:")
print(odds_ratios)

# Stability check
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
model2 = smf.logit('is_correct ~ C(subreddit, Treatment(reference="%s"))' % ref_cat, data=df_shuffled).fit()

print("\nModel parameters approximately equal after shuffle:", np.allclose(model.params, model2.params))

"""THE BELOW CODE WAS USED TO CHECK IF SHRINKING COEFFICIENTS WITH LASSO WOULD YIELD
RESULTS THAT ARE EASIER TO INTERPRET. HOWEVER, RESULTS ARE IDENTICAL."""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# Load CSV if needed
df = pd.read_csv(".csv") # Path to test dataset with predictions

# L1 / LASSO logistic regression with sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Select features and target
cats = ['AskReddit'] + [c for c in sorted(df['subreddit'].unique()) if c != 'AskReddit']
df['subreddit'] = pd.Categorical(df['subreddit'], categories=cats, ordered=True)
X = df[['subreddit']]
y = df['is_correct']

# One-hot encode with drop='first' to keep the baseline (r/AskReddit)
ohe = OneHotEncoder(drop='first', sparse_output=False)

# Build a pipeline: OneHotEncoder + LogisticRegression (L1)
lasso_model = Pipeline(steps=[
    ('encoder', ColumnTransformer(
        transformers=[
            ('sub_ohe', ohe, ['subreddit'])
        ],
        remainder='drop'
    )),
    ('clf', LogisticRegression(
        penalty='l1',
        solver='saga',   # SAGA supports L1
        max_iter=20000,
        C=1.0            # lower C = stronger regularization
    ))
])

# Fit model
lasso_model.fit(X, y)

# Extract coefficients
encoded_subs = lasso_model.named_steps['encoder'].named_transformers_['sub_ohe'].get_feature_names_out(['subreddit'])
coefs = lasso_model.named_steps['clf'].coef_[0]

lasso_results = pd.DataFrame({
    'subreddit': encoded_subs,
    'coef': coefs,
    'odds_ratio': np.exp(coefs)
}).sort_values('coef')

lasso_results

# Load CSV if needed
df = pd.read_csv(".csv") # Path to test dataset with predictions
cats = ['AskReddit'] + [c for c in sorted(df['subreddit'].unique()) if c != 'AskReddit']
df['subreddit'] = pd.Categorical(df['subreddit'], categories=cats, ordered=True)
df[['subreddit']].head(10)

df['subreddit'].cat.categories