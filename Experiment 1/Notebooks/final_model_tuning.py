"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""

import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
!pip install optuna
!pip install datasets
import optuna
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from datetime import datetime
import os

# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load the BERT tokenizer
model_name = 'bert-base-cased'
tokenizer = BertTokenizer.from_pretrained(model_name)

# Load dataset
df = pd.read_csv('training_all_columns.csv')  # Replace with the path to your merged CSV file
def combine_columns(row):
    title = row['title'] if pd.notna(row['title']) else ''
    body = row['body'] if pd.notna(row['body']) else ''
    return title + ' ' + body

df['text'] = df.apply(combine_columns, axis=1)

df = df[['username', 'type', 'post_id', 'title', 'body', 'subreddit', 'label', 'created_utc', 'text']]

# Split into train and test datasets
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Tokenization function
def tokenize_data(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=512)

# Convert pandas dataframes to Hugging Face datasets
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# Tokenize datasets
train_dataset = train_dataset.map(tokenize_data, batched=True)
test_dataset = test_dataset.map(tokenize_data, batched=True)

# Remove unnecessary columns

train_dataset = train_dataset.remove_columns(['text', 'username', 'type', 'post_id', 'title', 'body', 'subreddit', 'created_utc']).rename_column("label", "labels")
test_dataset_for_eval = test_dataset.remove_columns(['text', 'username', 'type', 'post_id', 'title', 'body', 'subreddit', 'created_utc']).rename_column("label", "labels")
train_dataset.set_format("torch")
test_dataset_for_eval.set_format("torch")

# Define the compute_metrics function
def compute_metrics(pred):
    labels = pred.label_ids
    preds = torch.argmax(torch.tensor(pred.predictions), dim=1).numpy()

    # Standard metrics
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

    # Add predictions to the test dataframe for evaluation
    test_df['preds'] = preds
    test_df['evaluation'] = [
        'TP' if p == 1 and l == 1 else
        'FP' if p == 1 and l == 0 else
        'TN' if p == 0 and l == 0 else
        'FN'
        for p, l in zip(preds, labels)
    ]
    test_df.to_csv('test_with_predictions.csv', index=False)  # Save the updated test dataset

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': tp,
        'false_positives': fp,
        'true_negatives': tn,
        'false_negatives': fn
    }

# Use best parameters from Optuna
best_params = {
    'learning_rate': 1.4145760631193807e-05,
    'batch_size': 32,
    'num_train_epochs': 3,
    'weight_decay': 0.01
}

# Set up training arguments
training_args = TrainingArguments(
    output_dir='./results',
    evaluation_strategy='no',  # Do not evaluate during training
    save_strategy='epoch',        # Only save the final model
    per_device_train_batch_size=best_params['batch_size'],
    per_device_eval_batch_size=best_params['batch_size'],
    num_train_epochs=best_params['num_train_epochs'],
    weight_decay=best_params['weight_decay'],
    learning_rate=best_params['learning_rate'],
    logging_dir='./logs',
    report_to=[],  # Disable reporting
)

# Initialize and train the model
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset_for_eval,
    compute_metrics=compute_metrics
)

trainer.train()

# Evaluate the model
eval_results = trainer.evaluate()
print("Evaluation Results:", eval_results)

!zip -r results.zip ./results/

from google.colab import files
files.download('results.zip')
files.download('test_with_predictions.csv')

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the CSV file
file_path = 'test_with_predictions.csv'
data = pd.read_csv(file_path)

# Ensure 'evaluation' and 'text' columns are present
if 'evaluation' not in data.columns or 'text' not in data.columns:
    raise ValueError("The CSV file must contain 'evaluation' and 'text' columns.")

# Calculate word count for each row
data['word_count'] = data['text'].apply(lambda x: len(str(x).split()))

# Exclude the 99th percentile of word counts
threshold = np.percentile(data['word_count'], 99)
data_filtered = data[data['word_count'] <= threshold]

# Group by evaluation category and calculate the mean and standard error of the word count
mean_word_counts = data_filtered.groupby('evaluation')['word_count'].mean()
std_error = data_filtered.groupby('evaluation')['word_count'].sem()

# Plot the mean word count with error bars for each confusion matrix category
plt.figure(figsize=(10, 6))
bar_plot = plt.bar(mean_word_counts.index, mean_word_counts, yerr=std_error, color='skyblue', edgecolor='black', capsize=5)
plt.title('Mean Word Count by Confusion Matrix Category (Excluding 99th Percentile)', fontsize=14, fontweight='bold')
plt.ylabel('Mean Word Count', fontsize=12)
plt.xlabel('Confusion Matrix Category', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add the mean values above each bar
for index, value in enumerate(mean_word_counts):
    plt.text(index, value + std_error[index] + 0.5, f'{value:.2f}', ha='center', fontsize=10)

plt.tight_layout()

# Show the plot
plt.show()

"""BELOW CELLS GENERATE A BAR GRAPH WITHOUT EXCLUSION OF THE 99TH PERCENTILE"""

from google.colab import files

uploaded = files.upload()

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the CSV file
file_path = 'TEST_FILE'
data = pd.read_csv(file_path)

# Ensure 'evaluation' and 'text' columns are present
if 'evaluation' not in data.columns or 'text' not in data.columns:
    raise ValueError("The CSV file must contain 'evaluation' and 'text' columns.")

# Calculate word count for each row
data['word_count'] = data['text'].apply(lambda x: len(str(x).split()))

# Group by evaluation category and calculate the mean and standard error of the word count
mean_word_counts = data.groupby('evaluation')['word_count'].mean()
std_error = data.groupby('evaluation')['word_count'].sem()

# Plot the mean word count with error bars for each confusion matrix category
plt.figure(figsize=(10, 6))
bar_plot = plt.bar(mean_word_counts.index, mean_word_counts, yerr=std_error, color='skyblue', edgecolor='black', capsize=5)
plt.title('Mean Word Count by Confusion Matrix Category', fontsize=14, fontweight='bold')
plt.ylabel('Mean Word Count', fontsize=12)
plt.xlabel('Confusion Matrix Category', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add the mean values above each bar
for index, value in enumerate(mean_word_counts):
    plt.text(index, value + std_error[index] + 0.5, f'{value:.2f}', ha='center', fontsize=10)

plt.tight_layout()

# Show the plot
plt.show()

import matplotlib.pyplot as plt
import numpy as np

# Data
labels = ['SZ-related words ↔ Correct (TP+TN)',
          'SZ-related words ↔ TP',
          'SZ-related words ↔ TN']

odds_ratios = np.array([21.0, 33.0, 0.333])
lower_ci = np.array([0.924, 1.432, 0.024])
upper_ci = np.array([477.229, 760.630, 4.548])

# Plot
plt.figure(figsize=(9, 4.5))  # increased width

y = np.arange(len(labels))

plt.errorbar(
    odds_ratios,
    y,
    xerr=[odds_ratios - lower_ci,
          upper_ci - odds_ratios],
    fmt='o',
    color='black',
    ecolor='gray',
    capsize=4
)

plt.yticks(y, labels, fontsize=12)
plt.xlabel('Odds Ratio (log scale)', fontsize=12)
plt.xticks(fontsize=12)
plt.axvline(1, color='red', linestyle='--')
plt.xscale('log')
plt.rcParams['axes.linewidth'] = 2

plt.xlabel('Odds Ratio (log scale)', fontsize=12)
plt.title('Odds Ratios between SZ-related words and outcomes (r/AskDocs)',
          fontsize=14,
          fontweight='bold')

plt.tight_layout()

# Save properly (this fixes clipping)
plt.savefig(
    "odds_ratios_sz_related_words.jpg",
    dpi=300,
    format='jpg',
    bbox_inches='tight',   # critical fix
    facecolor='white'
)

plt.show()

import matplotlib.pyplot as plt
import numpy as np

# Data
labels = ['SZ-related words ↔ Correct (TP+TN)',
          'SZ-related words ↔ TP',
          'SZ-related words ↔ TN']

odds_ratios = [21.0, 33.0, 0.333]
lower_ci = [0.924, 1.432, 0.024]
upper_ci = [477.229, 760.630, 4.548]

# Convert to arrays
odds_ratios = np.array(odds_ratios)
lower_ci = np.array(lower_ci)
upper_ci = np.array(upper_ci)

# Plot
plt.figure(figsize=(7, 4))

y = np.arange(len(labels))

plt.errorbar(
    odds_ratios,
    y,
    xerr=[odds_ratios - lower_ci,
          upper_ci - odds_ratios],
    fmt='o',
    color='black',
    ecolor='gray',
    capsize=4
)

plt.yticks(y, labels)
plt.axvline(1, color='red', linestyle='--')
plt.xscale('log')

plt.xlabel('Odds Ratio (log scale)')
plt.title('Odds Ratios between SZ-related words and outcomes (r/AskDocs)',
          fontsize=14,
          fontweight='bold')

plt.tight_layout()

# Save high-resolution JPG (300 dpi)
plt.savefig("odds_ratios_sz_related_words.jpg", dpi=300, format='jpg')

plt.show()

import matplotlib.pyplot as plt

odds = [21.0, 33.0, 0.333]
ci_low = [0.924, 1.432, 0.024]
ci_high = [477.229, 760.630, 4.548]
labels = ['Correct', 'TP', 'TN']

plt.bar(labels, odds, yerr=[ci_low, ci_high], capsize=5, color=['#4c72b0','#55a868','#c44e52'])
plt.yscale('log')
plt.ylabel('Odds Ratio (log scale)')
plt.title('Association between SZ-related words and outcomes')
plt.axhline(1, color='black', linestyle='--')
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- Data ---
data = {
    "Subreddit": [
        "r/Advice", "r/AskWomen", "r/CasualConversation", "r/Christianity",
        "r/PublicFreakout", "r/RoastMe", "r/ftm", "r/mildlyinfuriating",
        "r/pics", "r/suggestmeabook"
    ],
    "Estimate": [0.908, 0.464, -1.095, 1.401, -0.501, -1.292, 0.820, -0.538, -0.388, 1.652],
    "SE": [0.347, 0.198, 0.424, 0.433, 0.254, 0.373, 0.368, 0.230, 0.150, 0.738],
    "p": [0.009, 0.019, 0.010, 0.001, 0.048, 0.001, 0.026, 0.019, 0.010, 0.025]
}

df = pd.DataFrame(data)

# --- Compute 95% Confidence Intervals ---
df["CI_lower"] = df["Estimate"] - 1.96 * df["SE"]
df["CI_upper"] = df["Estimate"] + 1.96 * df["SE"]

# --- Sort for nicer plotting ---
df = df.sort_values("Estimate")

# --- Plot ---
plt.figure(figsize=(8, 5))
y_pos = np.arange(len(df))

plt.errorbar(
    df["Estimate"], y_pos,
    xerr=[df["Estimate"] - df["CI_lower"], df["CI_upper"] - df["Estimate"]],
    fmt='o', color='black', ecolor='gray', elinewidth=1.5, capsize=4
)

plt.axvline(0, color='red', linestyle='--', linewidth=1)  # no-effect line

# --- Formatting ---
plt.yticks(y_pos, df["Subreddit"])
plt.xlabel("Log-odds Estimate (±95% CI)")
plt.title("Effect of Subreddit on Correct Model Outcomes (TP + TN)")
plt.grid(axis='x', linestyle='--', alpha=0.4)
plt.tight_layout()

plt.show()