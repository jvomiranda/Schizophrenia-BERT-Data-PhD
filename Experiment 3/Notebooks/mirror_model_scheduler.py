import pandas as pd
import torch
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    SchedulerType,
    TrainingArguments,
    DistilBertConfig
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


# DEVICE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# MODEL & TOKENIZER


model_name = "distilbert-base-uncased"
tokenizer = DistilBertTokenizer.from_pretrained(model_name)


# LOAD DATA

df = pd.read_csv(".csv") # Train dataset

df = df[
    [
        "username", "type", "post_id", "title", "body",
        "subreddit", "label", "created_utc", "text", "word_count"
    ]
]

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


# TOKENIZATION

def tokenize_data(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

train_dataset = train_dataset.map(tokenize_data, batched=True)
test_dataset = test_dataset.map(tokenize_data, batched=True)

cols_to_remove = [
    "text", "username", "type", "post_id",
    "title", "body", "subreddit",
    "created_utc", "word_count"
]

train_dataset = (
    train_dataset
    .remove_columns(cols_to_remove)
    .rename_column("label", "labels")
)
test_dataset = (
    test_dataset
    .remove_columns(cols_to_remove)
    .rename_column("label", "labels")
)

train_dataset.set_format("torch")
test_dataset.set_format("torch")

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
"""Guerra (2023) provides no clear information on threshold, so it was et to .01. Check doctoral thesis for
justification"""
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=4,
    learning_rate=0.001,
    lr_scheduler_type=SchedulerType.REDUCE_ON_PLATEAU,
    lr_scheduler_kwargs={
        "mode": "min",
        "factor": 0.95,
        "patience": 2,
        "threshold": 0.01,
        "threshold_mode": "rel",
        "cooldown": 0,
        "min_lr": 0,
        "eps": 1e-8,
        "verbose": True
    },
    logging_strategy="epoch",
    load_best_model_at_end=False,
    metric_for_best_model=None,
    logging_dir="./logs",
    report_to=[]
)

# MODEL

config = DistilBertConfig.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
    classifier_dropout=0.2
)
model = DistilBertForSequenceClassification.from_pretrained(
    model_name,
    config=config
).to(device)

def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,}")
    print(f"Total params:     {total:,}")
    print(f"Trainable %:      {100 * trainable / total:.2f}%")
count_trainable_params(model)

# TRAINER

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

# TRAIN AND EVALUATE


trainer.train()
