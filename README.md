# Schizophrenia-BERT-Data-PhD
Dataset and codes developed as part of a doctoral thesis project by the present author under the supervision of Prof. Cilene Rodrigues (PUC-Rio / IMPA Tech) and co-supervision of Prof. Emilio Vital (PUC-Rio / IMPA Tech). The project investigates linguistic patterns in schizophrenia using a BERT-base-cased model for text classification and linguistic analysis.
Repository accompanying the study on linguistic characterization of schizophrenia through BERT-based natural language processing. Includes curated Reddit data, preprocessing scripts, fine-tuning notebooks, and statistical analyses conducted to explore language markers of SZ and evaluate model interpretability.

## What's New in This Release

Compared to the previous release, this version of the repository:

1. Adds the entire updated doctoral thesis file as a PDF ([`Doctoral Thesis Updated.pdf`](./Doctoral%20Thesis%20Updated.pdf)) to the repository root, so readers always have access to the most recently updated version.
2. Updates customized tagging explanations presented in the doctoral thesis (Experiment 2) to better reflect the currently implemented pipeline (see [Experiment 2: Customized Linguistic Tagging & Masking Pipeline](#experiment-2-customized-linguistic-tagging--masking-pipeline)).
3. Updates the Markov Blanket results presented in the doctoral thesis to handle reproducibility concerns identified in its first versino; the Experiment 2 results discussion in the thesis reflects these changes (see [Experiment 2: Markov Blanket Feature Selection](#experiment-2-markov-blanket-feature-selection)).
4. Adds a new Hassan et al. reference to better reflect the authors' work implemented here; the full reference is contained in the thesis file.
5. Updates, in the doctoral thesis (Experiment 2) the description of the libraries used in Experiment 2 (see [Environment & Libraries (Experiment 2)](#environment--libraries-experiment-2)).
6. Updates the Markov Blanket notebooks to make them more accessible across all case scenarios, and points readers to a new repository currently being hosted with updated notebooks and figures — [Schizophrenia-BERT-Lexico-grammatical](https://github.com/jvomiranda/Schizophrenia-BERT-Lexico-grammatical) — which will be used for a future publication of Experiment 2.

## Doctoral Thesis

The most recently updated version of the doctoral thesis is included in this repository as [`Doctoral Thesis Updated.pdf`](./Doctoral%20Thesis%20Updated.pdf), so that readers always have access to a copy that matches the data and code published here.

## Repository Structure

- **Experiment 1** — Reddit data collection, filtering, and BERT fine-tuning for schizophrenia-related text classification (`Datasets/`, `Notebooks/`, `Supplement/`).
- **Experiment 2** — Linguistic (lexico-grammatical) analysis of the fine-tuned model's predictions: custom tagging, token masking, BERT probability shifts, ANOVA/logistic-regression statistics, and Markov Blanket feature selection (`Datasets/`, `Notebooks/`, `Supplement/`).
- **Experiment 3** — Model comparison and hyperparameter optimization (Optuna) notebooks (`Datasets/`, `Notebooks/`).

## Model Fine-Tuning Files

The fine-tuning files and model checkpoints used in this project are available on [Hugging Face](https://huggingface.co/jvomiranda/Schizophrenia_Manually_Curated_31k).  
You can access them there to reproduce results, continue training, or use the model directly through the Hugging Face interface.

## Experiment 2: Customized Linguistic Tagging & Masking Pipeline

`Notebooks/pos_tagger.py` and `Notebooks/masker.py` implement a custom tagging scheme built on top of spaCy's `en_core_web_trf` transformer pipeline, rather than relying on raw Penn Treebank POS tags alone. For each noun chunk, the pipeline expands the chunk to include its prepositional attachments and their modifiers, then reclassifies each token into one of a fixed set of custom categories (e.g., `PRO_1P`/`PRO_2P`/`PRO_3P` for person-marked pronouns, `DET`/`DET_INDEF`, `WH`, `NOUN`/`BARE_NOUN`, `QUANT`, `POSS_S`, `TO_INF`, `ADJECTIVE`, `ADVERB`, `PREP`, `NUMERAL`, `INTENSITY_MOD`), plus sentence-level connective categories (`relativizer`, `complementizer`, `adjunctizer`, `coordinator`) derived from dependency relations rather than lexical form alone.

`masker.py` reuses this same classification logic to replace every token bearing a given custom tag with `[MASK]`, producing one masked variant of each text per tag in `CUSTOM_TAGS`. `masked_probabilities.py` then feeds the original and masked texts through the fine-tuned BERT classifier and records the resulting class probabilities — the basis for the masking-effect statistics discussed in Experiment 2 of the thesis.

## Experiment 2: Markov Blanket Feature Selection

`Notebooks/markovblanket.py`, `markovblanket_top_performing.py`, and `markovblanket_worst_performing.py` use [PyImpetus](https://github.com/atif-hassan/PyImpetus)'s `PPIMBC` algorithm (Hassan et al.; see the thesis, `Doctoral Thesis Updated.pdf`, for the full reference) with an `XGBClassifier` base estimator to identify the Markov Blanket of the model's prediction-error types (`TP`, `FP`, `TN`, `FN`) over the POS-tag ratio features in `Datasets/POS_Tags_Ratios.csv`.

To address reproducibility concerns present in the original single-script analysis — which mixed several dataset subsets and duplicated code blocks in an unstructured way — the Markov Blanket analysis is now split into three self-contained notebooks, each reading directly from `Datasets/POS_Tags_Ratios.csv`:

- `markovblanket.py` — the entire dataset (all subreddits).
- `markovblanket_top_performing.py` — restricted to the model's top-performing subreddits (`AskWomen`, `Christianity`, `ftm`, `suggestmeabook`, `Advice`).
- `markovblanket_worst_performing.py` — restricted to the model's worst-performing subreddits (`CasualConversation`, `PublicFreakout`, `RoastMe`, `mildlyinfuriating`, `pics`).

Within each notebook, the Markov Blanket is computed separately for three feature groupings (all 23 linguistic variables, the nominal-domain variables only, and the sentential-domain variables only) and for each of the four error types, across 10 random seeds. A feature is reported as part of the "robust" Markov Blanket only if it is selected in at least 70% of seeds — the stability criterion referenced in the Experiment 2 results and discussion in the thesis.

> An updated, actively maintained set of notebooks and figures for this analysis — built for a planned future publication of Experiment 2 — is hosted separately at [Schizophrenia-BERT-Lexico-grammatical](https://github.com/jvomiranda/Schizophrenia-BERT-Lexico-grammatical). Readers most interested in the latest version of the lexico-grammatical / Markov Blanket analysis should check that repository.

## Environment & Libraries (Experiment 2)

[`requirements.txt`](./requirements.txt) at the repository root lists the third-party packages needed to run the Experiment 2 notebooks:

- **Linguistic annotation** (`pos_tagger.py`, `masker.py`): `spacy`, `spacy-transformers`, plus the `en_core_web_trf` spaCy model (installed separately via `python -m spacy download en_core_web_trf`).
- **BERT inference** (`masked_probabilities.py`): `torch`, `transformers`.
- **Statistics** (`experiment2_anovas.py`, `experiment2_lr.py`): `statsmodels`, `scipy`, `matplotlib`.
- **Markov Blanket feature selection** (`markovblanket*.py`): `PyImpetus`, `xgboost`, `scikit-learn`.
- **Core data handling / utilities**: `pandas`, `numpy`, `openpyxl`, `tqdm`.

Most notebooks in this repository were originally written for Google Colab and may still contain Colab-specific lines (`!pip install ...`, `from google.colab import files`); see each script's header comment and `requirements.txt` for notes on adapting them to a local environment.
