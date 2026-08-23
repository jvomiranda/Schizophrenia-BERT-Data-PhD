# -*- coding: utf-8 -*-
# Entire dataset
import pandas as pd
from PyImpetus import PPIMBC
from xgboost import XGBClassifier
from collections import Counter

df = pd.read_csv(r"POS_Tags_Ratios.csv") # Choose subset from the POS ratios file in /Datasets
df["TP"] = ((df.label == 1) & (df.preds == 1)).astype(int)
df["FP"] = ((df.label == 0) & (df.preds == 1)).astype(int)
df["TN"] = ((df.label == 0) & (df.preds == 0)).astype(int)
df["FN"] = ((df.label == 1) & (df.preds == 0)).astype(int)
df = df[df["subreddit"].isin(["CasualConversation","PublicFreakout","RoastMe","mildlyinfuriating","pics"])]

X = df.drop(columns=df.columns[0:15])
X = X.drop(columns=["TP", "FP", "TN", "FN"])

X_copy = X.copy()


print(X.head())
print(len(X.index))

# Entire dataset / All 23 variables



def get_MB_for_seed(X, y, seed):
    clf = PPIMBC(
        XGBClassifier(n_jobs=5, pre_dispatch=2, verbosity=0),
        cv=0,
        num_simul=10,
        simul_type=0,
        simul_size=0.2,
        sig_test_type="parametric",
        random_state=seed,
        p_val_thresh=0.05
    )
    clf.fit_transform(X, y)
    return set(clf.MB)

seeds = range(10)
error_types = ["TP", "FP", "TN", "FN"]

MB_results = {et: [] for et in error_types}

for error_type in error_types:
    print(f"\n=== {error_type} ===")
    y = df[error_type]

    for seed in seeds:
        print(f"  Seed {seed}")
        mb = get_MB_for_seed(X, y, seed)
        MB_results[error_type].append(mb)



robust_MB_all = {}

for error_type, MBs in MB_results.items():
    feature_counts = Counter()

    for mb in MBs:
        feature_counts.update(mb)

    stability_df = (
        pd.DataFrame.from_dict(feature_counts, orient="index", columns=["count"])
        .sort_values("count", ascending=False)
    )

    stability_df["frequency"] = stability_df["count"] / len(MBs)

    robust_features = stability_df[
        stability_df["frequency"] >= 0.7
    ].index.tolist()

    robust_MB_all[error_type] = stability_df

for error_type, stability_df in robust_MB_all.items():
    print(f"\n Robust features for {error_type} (≥70% seeds):")
    print(
        stability_df[stability_df["frequency"] >= 0.7]
        .sort_values("frequency", ascending=False)
    )

for error_type, stability_df in robust_MB_all.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)



# Entire dataset / All nominal variables
X = X.drop(columns=X.columns[0:5])

print(X.head())

def get_MB_for_seed(X, y, seed):
    clf = PPIMBC(
        XGBClassifier(n_jobs=5, pre_dispatch=2, verbosity=0),
        cv=0,
        num_simul=10,
        simul_type=0,
        simul_size=0.2,
        sig_test_type="parametric",
        random_state=seed,
        p_val_thresh=0.05
    )
    clf.fit_transform(X, y)
    return set(clf.MB)

seeds = range(10)
error_types = ["TP", "FP", "TN", "FN"]

MB_results = {et: [] for et in error_types}

for error_type in error_types:
    print(f"\n=== {error_type} ===")
    y = df[error_type]

    for seed in seeds:
        print(f"  Seed {seed}")
        mb = get_MB_for_seed(X, y, seed)
        MB_results[error_type].append(mb)



robust_MB_nom = {}

for error_type, MBs in MB_results.items():
    feature_counts = Counter()

    for mb in MBs:
        feature_counts.update(mb)

    stability_df = (
        pd.DataFrame.from_dict(feature_counts, orient="index", columns=["count"])
        .sort_values("count", ascending=False)
    )

    stability_df["frequency"] = stability_df["count"] / len(MBs)

    robust_features = stability_df[
        stability_df["frequency"] >= 0.7
    ].index.tolist()

    robust_MB_nom[error_type] = stability_df

for error_type, stability_df in robust_MB_nom.items():
    print(f"\n Robust features for {error_type} (≥70% seeds):")
    print(
        stability_df[stability_df["frequency"] >= 0.7]
        .sort_values("frequency", ascending=False)
    )

for error_type, stability_df in robust_MB_nom.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)


# Entire dataset / All sentential variables
X = X_copy.drop(columns=X_copy.columns[5:])

print(X.head())


def get_MB_for_seed(X, y, seed):
    clf = PPIMBC(
        XGBClassifier(n_jobs=5, pre_dispatch=2, verbosity=0),
        cv=0,
        num_simul=10,
        simul_type=0,
        simul_size=0.2,
        sig_test_type="parametric",
        random_state=seed,
        p_val_thresh=0.05
    )
    clf.fit_transform(X, y)
    return set(clf.MB)

seeds = range(10)
error_types = ["TP", "FP", "TN", "FN"]

MB_results = {et: [] for et in error_types}

for error_type in error_types:
    print(f"\n=== {error_type} ===")
    y = df[error_type]

    for seed in seeds:
        print(f"  Seed {seed}")
        mb = get_MB_for_seed(X, y, seed)
        MB_results[error_type].append(mb)



robust_MB_sent = {}

for error_type, MBs in MB_results.items():
    feature_counts = Counter()

    for mb in MBs:
        feature_counts.update(mb)

    stability_df = (
        pd.DataFrame.from_dict(feature_counts, orient="index", columns=["count"])
        .sort_values("count", ascending=False)
    )

    stability_df["frequency"] = stability_df["count"] / len(MBs)

    robust_features = stability_df[
        stability_df["frequency"] >= 0.7
    ].index.tolist()

    robust_MB_sent[error_type] = stability_df

for error_type, stability_df in robust_MB_sent.items():
    print(f"\n Robust features for {error_type} (≥70% seeds):")
    print(
        stability_df[stability_df["frequency"] >= 0.7]
        .sort_values("frequency", ascending=False)
    )

for error_type, stability_df in robust_MB_sent.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)


print("ALL DATASET RESULTS:")
for error_type, stability_df in robust_MB_all.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)


print("NOMINAL VARIABLES RESULTS:")
for error_type, stability_df in robust_MB_nom.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)

print("SENTENTIAL VARIABLES RESULTS:")
for error_type, stability_df in robust_MB_sent.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)

"""END"""