"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf


import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# Load data
df = pd.read_csv("csv") # Choose subset from the POS ratios file in /Datasets

# Select predictors
pos_cols = ["NOUN", "DET_INDEF", "PRO_1P"]

# Drop rows with missing values
df = df.dropna(subset=pos_cols + ["TP"]) # Requires the dataset to have a TP column filled with 0's and 1's

# Logistic regression
formula = "TP ~ DET_INDEF + PRO_1P + NOUN"
model = smf.logit(formula, data=df).fit()

print("RESULTS OF TP FOR THE MODEL FITTING THE ENTIRE DATASET:")

print(model.summary())

# Odds ratios
odds_ratios = pd.DataFrame({
    "coef": model.params,
    "odds_ratio": np.exp(model.params),
    "p_value": model.pvalues
})

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# Load data
df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets

# Select predictors
pos_cols = ["WH", "PRO_1P"]

# Drop rows with missing values
df = df.dropna(subset=pos_cols + ["TP"]) # Requires the dataset to have a TP column filled with 0's and 1's

# Logistic regression
formula = "TP ~ WH + PRO_1P"
model = smf.logit(formula, data=df).fit()

print("RESULTS OF TP FOR THE MODEL FITTING TOP-PERFORMING DATASET:")

print(model.summary())

# Odds ratios
odds_ratios = pd.DataFrame({
    "coef": model.params,
    "odds_ratio": np.exp(model.params),
    "p_value": model.pvalues
})