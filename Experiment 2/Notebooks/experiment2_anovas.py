"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import numpy as np
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from google.colab import files

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(".csv")

# Ensure categorical factors
df["label"] = df["label"].astype("category")
df["is_correct"] = df["is_correct"].astype("category")

# Create interaction group column for post-hoc tests
df["interaction_group"] = df["label"].astype(str) + "_" + df["is_correct"].astype(str)


# Identify dependent variables

start_col = "num_sentences"
end_col = "POSS_S"

col_list = list(df.columns)
start_idx = col_list.index(start_col)
end_idx = col_list.index(end_col)
dependent_vars = col_list[start_idx:end_idx+1]


# Containers

significant_results = []
nonsignificant_results = []
posthoc_results = []   # NEW container


# Loop through dependent vars

for dv in dependent_vars:
    try:
        # Full model with interaction
        formula = f"{dv} ~ C(label) * C(is_correct)"
        model = smf.ols(formula, data=df).fit()

        # Type II ANOVA
        anova_table = sm.stats.anova_lm(model, typ=2)

        interaction_row = "C(label):C(is_correct)"

        if interaction_row in anova_table.index:

            row = anova_table.loc[interaction_row]
            raw_p = row["PR(>F)"]
            raw_F = row["F"]

            # Format p-value
            if raw_p < 0.001:
                p_value = "< 0.001"
            else:
                p_value = round(raw_p, 3)

            # Format F-value
            F_value = round(raw_F, 3)

            # Compute omega squared
            SS_effect = row["sum_sq"]
            df_effect = row["df"]
            SS_error = anova_table.loc["Residual", "sum_sq"]
            df_error = anova_table.loc["Residual", "df"]
            MS_error = SS_error / df_error
            SS_total = np.sum((df[dv] - df[dv].mean())**2)

            omega_sq = (SS_effect - df_effect * MS_error) / (SS_total + MS_error)
            omega_sq = max(0, omega_sq)
            omega_sq = round(omega_sq, 3)

            # Save ANOVA result
            result = {
                "Dependent Variable": dv,
                "SumSq": SS_effect,
                "df": df_effect,
                "F": F_value,
                "p": p_value
            }


            # Significant: save omega squared and run post hocs

            if raw_p < 0.05:
                result["omega_sq"] = omega_sq
                significant_results.append(result)

                # Tukey HSD for interaction groups
                tukey = pairwise_tukeyhsd(
                    endog=df[dv],
                    groups=df["interaction_group"],
                    alpha=0.05
                )

                tukey_df = pd.DataFrame(data=tukey._results_table.data[1:],
                                        columns=tukey._results_table.data[0])

                # Add DV column to identify which dependent variable the post hoc refers to
                tukey_df["Dependent Variable"] = dv

                posthoc_results.append(tukey_df)

            else:
                nonsignificant_results.append(result)

    except Exception as e:
        print(f"Error processing {dv}: {e}")


# Convert to DataFrames

significant_df = pd.DataFrame(significant_results)
nonsignificant_df = pd.DataFrame(nonsignificant_results)

# Merge all post-hoc tables
if posthoc_results:
    posthoc_df = pd.concat(posthoc_results, ignore_index=True)
else:
    posthoc_df = pd.DataFrame()

# Sorting by p-value properly
def sort_key(val):
    if val == "< 0.001":
        return 0.0009
    return float(val)

if not significant_df.empty:
    significant_df = significant_df.sort_values(by="p", key=lambda col: col.map(sort_key))

if not nonsignificant_df.empty:
    nonsignificant_df = nonsignificant_df.sort_values(by="p", key=lambda col: col.map(sort_key))


# Output results

print("\n=== SIGNIFICANT INTERACTIONS (p < 0.05) ===")
print(significant_df)

print("\n=== NON-SIGNIFICANT INTERACTIONS (p ≥ 0.05) ===")
print(nonsignificant_df)

print("\n=== POST HOC RESULTS (Tukey HSD) ===")
print(posthoc_df)


# Save CSV files

significant_df.to_csv("intergroup_anova_typeII_interaction_significant.csv", index=False)
nonsignificant_df.to_csv("intergroup_anova_typeII_interaction_nonsignificant.csv", index=False)
posthoc_df.to_csv("intergroup_anova_typeII_interaction_posthoc.csv", index=False)
files.download("intergroup_anova_typeII_interaction_significant.csv")
files.download("intergroup_anova_typeII_interaction_nonsignificant.csv")
files.download("intergroup_anova_typeII_interaction_posthoc.csv")


# Bar plots for significant 2-way ANOVAs
# label x is_correct


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import math


# Load data

df = pd.read_csv(".csv") # POS_Tags_Ratios.csv


# Ensure categorical variables

df["label"] = df["label"].astype("category")
df["is_correct"] = df["is_correct"].astype("category")


# Identify dependent variables

start_col = "num_sentences"
end_col = "POSS_S"

cols = list(df.columns)
dependent_vars = cols[cols.index(start_col): cols.index(end_col) + 1]


# Run ANOVAs and keep significant interactions

significant_dvs = []

for dv in dependent_vars:
    try:
        model = smf.ols(
            f"{dv} ~ C(label) * C(is_correct)",
            data=df
        ).fit()

        anova = sm.stats.anova_lm(model, typ=2)
        interaction = "C(label):C(is_correct)"

        if interaction in anova.index and anova.loc[interaction, "PR(>F)"] < 0.05:
            significant_dvs.append(dv)

    except Exception as e:
        print(f"Skipping {dv}: {e}")

print(f"Significant interactions (n = {len(significant_dvs)}):")
print(significant_dvs)


# Label mapping

label_map = {0: "NSZ", 1: "SZ"}
df["label_name"] = df["label"].map(label_map)


# Colors

colors = {
    ("SZ", 1): "#1f77b4",
    ("SZ", 0): "#aec7e8",
    ("NSZ", 1): "#7f7f7f",
    ("NSZ", 0): "#d9d9d9"
}


# Plot settings (NO vertical grid)

sns.set(
    style="whitegrid",
    context="paper",
    font_scale=1.1,
    rc={"axes.grid.axis": "y"}
)

n_cols = 2
n_rows = math.ceil(len(significant_dvs) / n_cols)

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(5 * n_cols, 3 * n_rows),
    squeeze=False
)



# Plot each significant DV

for idx, dv in enumerate(significant_dvs):
    ax = axes[idx // n_cols][idx % n_cols]

    # Mean DV per label x correctness
    plot_df = (
        df
        .groupby(["label_name", "is_correct"], as_index=False)
        .agg(mean_value=(dv, "mean"))
    )

    # Order and x positions
    x_labels = [
        ("NSZ", 1), ("NSZ", 0),
        ("SZ", 1), ("SZ", 0)
    ]
    x_pos = range(len(x_labels))

    # Plot bars
    for i, (label, is_corr) in enumerate(x_labels):
        row = plot_df[
            (plot_df["label_name"] == label) &
            (plot_df["is_correct"] == is_corr)
        ]

        if row.empty:
            continue

        ax.bar(
            i,
            row["mean_value"].values[0],
            width=0.6,
            color=colors[(label, is_corr)],
            edgecolor=None,
            linewidth=0
        )

    # Axis formatting
    ax.set_xticks(list(x_pos))
    ax.set_xticklabels(
        ["NSZ–Correct", "NSZ–Incorrect", "SZ–Correct", "SZ–Incorrect"],
        rotation=30,
        ha="right"
    )

    ax.set_title(dv, fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean")
    ax.set_xlabel("Group")


# Remove empty subplots

for j in range(idx + 1, n_rows * n_cols):
    fig.delaxes(axes[j // n_cols][j % n_cols])


# Legend

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=colors[("SZ", 1)]),
    plt.Rectangle((0, 0), 1, 1, color=colors[("SZ", 0)]),
    plt.Rectangle((0, 0), 1, 1, color=colors[("NSZ", 1)]),
    plt.Rectangle((0, 0), 1, 1, color=colors[("NSZ", 0)])
]




# Global title and layout

fig.suptitle(
    "POS Tags Interactions\n"
    "Mean POS Measures with Prediction Accuracy Composition",
    fontsize=12,
    fontweight="bold",
    y=0.95
)

plt.tight_layout(rect=[0, 0, 0.88, 0.95])
plt.show()