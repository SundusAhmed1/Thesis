# Predicting early mortality in multiple myeloma from structured clinical variables and Dutch clinical free text

Code for the master's thesis of Sundus Ahmed (MSc Data Science & Society, Tilburg University).

## About the study

Early mortality (death by 31 December of the year after diagnosis) was predicted for 145 patients with multiple myeloma treated at OLVG, Amsterdam (12 early deaths). Five text representations of the MDO reports (TF-IDF, GloVe, Word2Vec, ClinicalBERT, MedRoBERTa.nl), each combined with 18 structured variables, were compared with logistic regression and random forest, together with a baseline of the structured variables only. Models were evaluated with repeated stratified 5-fold cross-validation (50 splits) on a development set. The main measure was balanced accuracy at 100% recall; models were compared with the corrected resampled t-test (Holm correction). The best model was refitted on the development set and evaluated once on a held-out test set, at the minimum of the per-fold Youden thresholds.

## Data

The data are not included. They are pseudonymised hospital data that may not leave the secure research environment (SURF Research Cloud); only aggregated results were exported. The study was not subject to the WMO and was approved by the OLVG ACWO (reference ACWO-24.038).

## Pipeline

Run the scripts in `scripts/` in this order, from one working folder:

| Step | Script | Thesis output |
| --- | --- | --- |
| 1 | `1_prep_data.py`: cleaning, outcome label, 80/20 split, CV folds | – |
| 2 | `2_extract_features.py`: text embeddings | – |
| 3 | `eda_by_outcome.py`, `eda_max_survival_histogram.py` | input for Figures 2–4, Table A1 |
| 4 | `model_selection_threshold.py`: 10 models over 50 CV splits, statistical tests, threshold, test set, predicted probabilities by sex and age group, sensitivity analyses A and B | aggregated CSVs, Figure 7 |
| 5 | `baseline_structured.py`: baseline with structured variables only, compared with each text model | aggregated CSVs |
| 6 | `new_tables_and_figures.py`: all tables and figures, from the aggregated CSVs | Tables 1–8, A1–A2, B1–B2, C1–C3; Figures 1–7 |

`methodology_pipeline.py` (Figure 1) is run by step 6; `versions.py` prints the software versions in Table B2.

`scripts/archive/` contains the scripts of an earlier version of the analysis, with the AUC-ROC as main measure. They are kept for transparency but are not used for the results in the thesis. `archive/error_analysis.py` writes `predictions_and_errors.csv`, which contains pseudonymised IDs and must never be exported.

All random seeds are fixed (42; bootstrap 0), no hyperparameters were tuned, and all preprocessing is fitted on the training folds only.

## Installation

Python 3.10.12. Install with `pip install -r requirements.txt`. Pre-trained models are downloaded automatically from Hugging Face and gensim.

## Use of generative AI

Claude (Anthropic) was used for help with debugging the code. All code was run and checked by the author.
