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

# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load the BERT tokenizer
model_name = 'bert-base-cased'
tokenizer = BertTokenizer.from_pretrained(model_name)

# Load dataset
df = pd.read_csv('.csv')  # Replace with the path to training CSV file
def combine_columns(row):
    title = row['title'] if pd.notna(row['title']) else ''
    body = row['body'] if pd.notna(row['body']) else ''
    return title + ' ' + body

df['text'] = df.apply(combine_columns, axis=1)
df = df[['label', 'text']]  # Ensure the dataframe only contains the required columns

df.head()

# Split dataset into training and testing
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
train_dataset = train_dataset.remove_columns(["text"]).rename_column("label", "labels")
test_dataset = test_dataset.remove_columns(["text"]).rename_column("label", "labels")
train_dataset.set_format("torch")
test_dataset.set_format("torch")

# Define the compute_metrics function
def compute_metrics(pred):
    labels = pred.label_ids
    preds = torch.argmax(torch.tensor(pred.predictions), dim=1).numpy()

    # Standard metrics
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')

    # Confusion matrix for additional metrics
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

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

# Define the objective function for Optuna
def objective(trial):
    # Suggest values for the hyperparameters
    learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 5e-5)
    num_train_epochs = trial.suggest_int('num_train_epochs', 2, 5)

    # Load a fresh model for each trial
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    # Set up training arguments
    training_args = TrainingArguments(
        output_dir='./results',
        evaluation_strategy="no",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        learning_rate=learning_rate,
        save_strategy="no",  # Disable checkpoint saving
        report_to=[],  # Disable reporting/logging
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    # Fine-tune the model
    trainer.train()

    # Evaluate the model
    eval_results = trainer.evaluate()
    accuracy = eval_results["eval_accuracy"]

    # Return the accuracy for Optuna to optimize
    return accuracy

# Run the Optuna study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=15)  # Adjust n_trials as needed

# Get the best hyperparameters
print("Best hyperparameters: ", study.best_params)