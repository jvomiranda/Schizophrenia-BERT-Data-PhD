import pandas as pd
import torch
from transformers import (
    DistilBertTokenizer,
    BertTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


# DEVICE


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# MODEL AND TOKENIZER
"""From here, variables relevant to models are split between models 1 and 2 (check model_nameX variables)"""

model_name1 = "distilbert-base-uncased"
tokenizer1 = DistilBertTokenizer.from_pretrained(model_name1)
model_name2 = "bert-base-cased"
tokenizer2 = BertTokenizer.from_pretrained(model_name2)
checkpoint_path1 = "" # Checkpoint model_best_optuna
checkpoint_path2 = "" # Checkpoint model from Experiment 1


# LOAD DATA


df = pd.read_csv(".csv") # Comparison dataset


# TOKENIZATION


def tokenize_data1(examples):
    return tokenizer1(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )

def tokenize_data2(examples):
    return tokenizer2(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )



dataset = Dataset.from_pandas(df)

dataset1 = dataset.map(tokenize_data1, batched=True)
dataset2 = dataset.map(tokenize_data2, batched=True)

cols_to_remove = [
    "text", "username", "type", "id", "link_id", "url",
    "title", "body", "subreddit",
    "created_utc", "word_count"
]

dataset1 = (
    dataset1
    .remove_columns(cols_to_remove)
    .rename_column("label", "labels")
)
dataset2 = (
    dataset2
    .remove_columns(cols_to_remove)
    .rename_column("label", "labels")
)

dataset1.set_format("torch")

dataset2.set_format("torch")



# METRICS


def compute_metrics(pred):
    labels = pred.label_ids
    preds = torch.argmax(
        torch.tensor(pred.predictions),
        dim=1
    ).numpy()

    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )

    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn
    }


# TRAINING ARGUMENTS


training_args = TrainingArguments(
    output_dir="./results",
    save_strategy="no",
    report_to=[]
)




# MODELS



model1 = AutoModelForSequenceClassification.from_pretrained(
    checkpoint_path1,
    num_labels=2
).to(device)

model2 = AutoModelForSequenceClassification.from_pretrained(
    checkpoint_path2,
    num_labels=2
).to(device)




# EVALUATE


trainer1 = Trainer(
    model=model1,
    args=training_args,
    eval_dataset=dataset1,
    compute_metrics=compute_metrics
)

trainer2 = Trainer(
    model=model2,
    args=training_args,
    eval_dataset=dataset2,
    compute_metrics=compute_metrics
)

metrics1 = trainer1.evaluate()
metrics2 = trainer2.evaluate()

print("\nDistilBERT results:")
print(metrics1)

print("\nBERT-base-cased results:")
print(metrics2)
