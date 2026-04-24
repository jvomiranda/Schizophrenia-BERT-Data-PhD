"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""


# IMPORTS

import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BertTokenizer
from tqdm import tqdm


# CONFIG

MODEL_PATH = r"" # Model is available on huggingface, check the README for link
INPUT_CSV = ".csv" # Samples masked files on Dataset
OUTPUT_CSV = "output_masked_tops_output.csv"

CUSTOM_TAGS = [
    "relativizer", "complementizer", "adjunctizer", "coordinator",
    "PRO_1P", "PRO_2P", "PRO_3P", "EXPL_PRON",
    "DET", "DET_INDEF", "WH", "NOUN", "BARE_NOUN",
    "ADJECTIVE", "ADVERB", "PREP", "NUMERAL",
    "QUANT", "INTENSITY_MOD", "TO_INF", "POSS_S"
]
BATCH_SIZE = 32


# DEVICE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# LOAD MODEL AND TOKENIZER


# Load the BERT tokenizer
model_name = 'bert-base-cased'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

num_labels = model.config.num_labels
print(f"Model has {num_labels} labels")  # Should output 2


# PROBABILITY FUNCTION (BATCHED)

@torch.no_grad()
def get_probs_batch(texts):
    """
    texts: list[str]
    returns: np.ndarray of shape (len(texts), num_labels)
    """
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        return_tensors="pt"
    ).to(device)

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)

    return probs.cpu().numpy()


# LOAD DATA

df = pd.read_csv(INPUT_CSV)


# BASELINE PROBABILITIES

print("Computing baseline probabilities...")

baseline_probs = []

texts = df["text"].tolist()
for i in tqdm(range(0, len(texts), BATCH_SIZE)):
    batch_texts = texts[i:i + BATCH_SIZE]
    batch_probs = get_probs_batch(batch_texts)
    baseline_probs.append(batch_probs)

baseline_probs = np.vstack(baseline_probs)

# Store baseline probs
for c in range(num_labels):
    df[f"prob_base_class_{c}"] = baseline_probs[:, c]


# MASKED PROBABILITIES

for custom_tag in tqdm(CUSTOM_TAGS, desc="Evaluating masked POS tags"):

    masked_col = f"masked_{custom_tag}"
    assert masked_col in df.columns, f"Missing column: {masked_col}"

    print(f"\nProcessing {custom_tag}...")

    masked_probs_all = []

    masked_texts = df[masked_col].tolist()
    for i in tqdm(range(0, len(masked_texts), BATCH_SIZE), leave=False):
        batch_texts = masked_texts[i:i + BATCH_SIZE]
        batch_probs = get_probs_batch(batch_texts)
        masked_probs_all.append(batch_probs)

    masked_probs_all = np.vstack(masked_probs_all)

    for c in range(num_labels):
        df[f"prob_{custom_tag}_class_{c}"] = masked_probs_all[:, c]


# SAVE OUTPUT

df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved CSV with absolute probabilities to:\n{OUTPUT_CSV}")