"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""

# Entire dataset
import pandas as pd
from PyImpetus import PPIMBC
from xgboost import XGBClassifier
from collections import Counter

df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets
df["TP"] = ((df.label == 1) & (df.preds == 1)).astype(int)
df["FP"] = ((df.label == 0) & (df.preds == 1)).astype(int)
df["TN"] = ((df.label == 0) & (df.preds == 0)).astype(int)
df["FN"] = ((df.label == 1) & (df.preds == 0)).astype(int)

X = df.drop(columns=["label", "preds", "TP", "FP", "TN", "FN"])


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



robust_MB = {}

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

    robust_MB[error_type] = stability_df

for error_type, stability_df in robust_MB.items():
    print(f"\n Robust features for {error_type} (≥70% seeds):")
    print(
        stability_df[stability_df["frequency"] >= 0.7]
        .sort_values("frequency", ascending=False)
    )

for error_type, stability_df in robust_MB.items():
    print(f"\n===== {error_type} =====") # Keep ===== to help visibility, outputs are usually quite dense
    print(stability_df)

from PyImpetus import PPIMBC
from xgboost import XGBClassifier
import pandas as pd
from collections import Counter
# Entire dataset
df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets

X = df.drop(columns=["label", "preds"])
y = (df["label"] == df["preds"]).astype(int)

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
MBs = []

for seed in seeds:
    print(f"Running seed {seed}")
    mb = get_MB_for_seed(X, y, seed)
    MBs.append(mb)



feature_counts = Counter()

for mb in MBs:
    feature_counts.update(mb)

stability_df = (
    pd.DataFrame.from_dict(feature_counts, orient="index", columns=["count"])
    .sort_values("count", ascending=False)
)

stability_df["frequency"] = stability_df["count"] / len(MBs)

robust_MB = stability_df[stability_df["frequency"] >= 0.7]

print("\nRobust Markov Blanket features (≥70% of seeds):")
print(robust_MB.sort_values("frequency", ascending=False))

"""Top-performing subset:"""

# Top-performing subset
from PyImpetus import PPIMBC
import pandas as pd
from PyImpetus import PPIMBC
from xgboost import XGBClassifier
from collections import Counter

df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets
df["TP"] = ((df.label == 1) & (df.preds == 1)).astype(int)
df["FP"] = ((df.label == 0) & (df.preds == 1)).astype(int)
df["TN"] = ((df.label == 0) & (df.preds == 0)).astype(int)
df["FN"] = ((df.label == 1) & (df.preds == 0)).astype(int)

X = df.drop(columns=["label", "preds", "TP", "FP", "TN", "FN"])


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



robust_MB = {}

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

    robust_MB[error_type] = stability_df

for error_type, stability_df in robust_MB.items():
    print(f"\n Robust features for {error_type} (≥70% seeds):")
    print(
        stability_df[stability_df["frequency"] >= 0.7]
        .sort_values("frequency", ascending=False)
    )

for error_type, stability_df in robust_MB.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)

from PyImpetus import PPIMBC
from xgboost import XGBClassifier
import pandas as pd
from collections import Counter

df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets

X = df.drop(columns=["label", "preds"])
y = (df["label"] == df["preds"]).astype(int)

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
MBs = []

for seed in seeds:
    print(f"Running seed {seed}")
    mb = get_MB_for_seed(X, y, seed)
    MBs.append(mb)



feature_counts = Counter()

for mb in MBs:
    feature_counts.update(mb)

stability_df = (
    pd.DataFrame.from_dict(feature_counts, orient="index", columns=["count"])
    .sort_values("count", ascending=False)
)

stability_df["frequency"] = stability_df["count"] / len(MBs)

robust_MB = stability_df[stability_df["frequency"] >= 0.7]

print("\nRobust Markov Blanket features (≥70% of seeds):")
print(robust_MB.sort_values("frequency", ascending=False))

"""Worst-performing subset:"""

from PyImpetus import PPIMBC
import pandas as pd
from PyImpetus import PPIMBC
from xgboost import XGBClassifier
from collections import Counter

df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets
df["TP"] = ((df.label == 1) & (df.preds == 1)).astype(int)
df["FP"] = ((df.label == 0) & (df.preds == 1)).astype(int)
df["TN"] = ((df.label == 0) & (df.preds == 0)).astype(int)
df["FN"] = ((df.label == 1) & (df.preds == 0)).astype(int)

X = df.drop(columns=["label", "preds", "TP", "FP", "TN", "FN"])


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



robust_MB = {}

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

    robust_MB[error_type] = stability_df

for error_type, stability_df in robust_MB.items():
    print(f"\n Robust features for {error_type} (≥70% seeds):")
    print(
        stability_df[stability_df["frequency"] >= 0.7]
        .sort_values("frequency", ascending=False)
    )

for error_type, stability_df in robust_MB.items():
    print(f"\n===== {error_type} =====")
    print(stability_df)

from PyImpetus import PPIMBC
from xgboost import XGBClassifier
import pandas as pd
from collections import Counter

df = pd.read_csv(".csv") # Choose subset from the POS ratios file in /Datasets

X = df.drop(columns=["label", "preds"])
y = (df["label"] == df["preds"]).astype(int)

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
MBs = []

for seed in seeds:
    print(f"Running seed {seed}")
    mb = get_MB_for_seed(X, y, seed)
    MBs.append(mb)



feature_counts = Counter()

for mb in MBs:
    feature_counts.update(mb)

stability_df = (
    pd.DataFrame.from_dict(feature_counts, orient="index", columns=["count"])
    .sort_values("count", ascending=False)
)

stability_df["frequency"] = stability_df["count"] / len(MBs)

robust_MB = stability_df[stability_df["frequency"] >= 0.7]

print("\nRobust Markov Blanket features (≥70% of seeds):")
print(robust_MB.sort_values("frequency", ascending=False))