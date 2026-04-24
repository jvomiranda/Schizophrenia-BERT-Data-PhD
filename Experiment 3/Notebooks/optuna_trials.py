import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

import pandas as pd
import torch
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainerCallback,
    TrainingArguments
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from datasets import Dataset
import optuna


# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load the BERT tokenizer
model_name = 'distilbert-base-uncased'
tokenizer = DistilBertTokenizer.from_pretrained(model_name)

# Load dataset
df = pd.read_csv("m.csv")  # Train dataset

df = df[['label', 'text']]  # Ensure the dataframe only contains the required columns

# Split dataset into training and testing
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Tokenization function
def tokenize_data(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)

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

class LossHistoryCallback(TrainerCallback):
    def __init__(self):
        self.train_losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            self.train_losses.append(logs["loss"])

trial_results = []

# Define the objective function for Optuna
def objective(trial):
    # Suggest values for the hyperparameters
    learning_rate = trial.suggest_loguniform('learning_rate', 2e-5, 1e-4)
    num_train_epochs = trial.suggest_int('num_train_epochs', 2, 10)
    weight_decay = trial.suggest_loguniform('weight_decay', 1e-4, 1e-2)

    # Load a fresh model for each trial

    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    # Set up training arguments
    training_args = TrainingArguments(
        output_dir='./results',
        evaluation_strategy="epoch",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        learning_rate=learning_rate,
        save_strategy="no",  # Disable checkpoint saving if not relevant
        logging_strategy="epoch",
        report_to=[],
    )

    loss_callback = LossHistoryCallback()

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[loss_callback]
    )

    # Fine-tune the model
    trainer.train()

    # Evaluate the model
    eval_results = trainer.evaluate()
    f1 = eval_results["eval_f1"]

    # Return the accuracy for Optuna to optimize, but also returns several other metrics
    trial_results.append({
        "trial": trial.number,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "weight_decay": weight_decay,
        "mean_train_loss": sum(loss_callback.train_losses) / len(loss_callback.train_losses),
        "final_train_loss": loss_callback.train_losses[-1],
        "eval_accuracy": eval_results["eval_accuracy"],
        "eval_precision": eval_results["eval_precision"],
        "eval_recall": eval_results["eval_recall"],
        "eval_f1": eval_results["eval_f1"],
        "true_positives": eval_results["eval_true_positives"],
        "false_positives": eval_results["eval_false_positives"],
        "true_negatives": eval_results["eval_true_negatives"],
        "false_negatives": eval_results["eval_false_negatives"],
    })

    return f1

# Run the Optuna study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)  # Adjust n_trials as needed

# Get the best hyperparameters
print("Best hyperparameters: ", study.best_params)

results_df = pd.DataFrame(trial_results)
results_df.to_csv("results/optuna_distilbert_trials.csv", index=False)

print("\nSaved Optuna trial results to optuna_distilbert_trials.csv")
print("\nBest hyperparameters:")
print(study.best_params)
