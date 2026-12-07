# adverse-event-detection-nlp

Text classifiers that flag reports of adverse drug events. I built them for my engineering bachelor's thesis on pharmacy call transcripts and rerun them here on a public dataset.

## Key results

The thesis data is confidential. Every number in this first table comes from the public ADE Corpus V2 and can be rerun with the code in this repo. The corpus has 20,896 unique sentences from medical case reports, and 20.4% of them describe an adverse drug event. Each row's model was picked on the validation split. The test split (3,135 sentences) was used once, at the end.

| Approach | Model | Test F1 | Recall | Precision |
|---|---|---:|---:|---:|
| Thesis cleaning, TF-IDF | logistic regression | 0.597 | 0.725 | 0.507 |
| Thesis cleaning, mean word2vec | logistic regression | 0.488 | 0.690 | 0.377 |
| Thesis cleaning, TF-IDF-weighted word2vec | logistic regression | 0.483 | 0.674 | 0.377 |
| Same, without stemming, mean word2vec | logistic regression | 0.525 | 0.700 | 0.420 |
| No cleaning, TF-IDF | logistic regression | 0.631 | 0.732 | 0.554 |
| Fine-tuned DistilBERT | | 0.841 | 0.833 | 0.849 |
| Fine-tuned BERT-base | | **0.855** | 0.866 | 0.843 |

Over 100 random 80/20 re-splits the classic scores move very little, with a standard deviation of about 0.01 F1, and the ranking holds. The best classic model is a linear SVM on raw-text TF-IDF at 0.674 ± 0.010 F1 with 0.781 recall. Through the thesis cleaning, the same model gets 0.614 ± 0.010. The full table is in `notebooks/03_monte_carlo.ipynb`.

**Thesis results.** These come from the confidential data and cannot be rerun here. The test set had 59 calls, 30 of them with an adverse event.

- Best classic model: bagged kNN on TF-IDF, F1 0.778 and recall 0.933 (it found 28 of the 30 adverse events).
- Fine-tuned BERT-base: F1 0.818 and recall 0.90.

With only 30 positive calls, one call more or less moves recall by about 3 points, so read these as rough.

## Figures

![Test F1 and recall per approach](reports/figures/test_scores.png)

![Spread of F1 over 100 random re-splits](reports/figures/monte_carlo_f1.png)

## Background

The project started during a summer internship at Veersa, a software and AI consultancy. It came from a pharmacy-sector problem. Pharmacists answer many phone calls, and they have to spot the ones where a patient reports a possible adverse event so those calls reach pharmacovigilance. Doing this by hand is slow and easy to get wrong.

Nicolás Vives and I took this on for our bachelor's theses at ETSEIB (UPC), finished in 2026. We had 388 labelled call transcripts: 792 words at the median, up to 5,400.

- **My part:** the classic pipeline. Cleaning, three text representations, eleven models, the selection rule and the Monte Carlo check.
- **Nicolás's part:** the transformer side. Five BERT-family models with chunked inputs.

The transcripts, the labels and every model trained on them stay with the company. None of them are in this repo.

## Approach

**Cleaning** (`src/aedetect/preprocessing.py`). In order:

1. Remove speech-to-text artefacts.
2. Collapse whitespace and shorten elongated characters.
3. Lowercase and strip punctuation.
4. Replace names, places, organisations and dates with a tag, using spaCy.
5. Remove stopwords.
6. Apply Snowball stemming.

**Representations** (`src/aedetect/features.py`). Each is fitted on the training texts only.

- TF-IDF.
- The mean of the pretrained Google News word2vec vectors.
- The TF-IDF-weighted mean of those vectors.

**Model selection** (`src/aedetect/evaluation.py`).

- A fixed 70/15/15 split, stratified on the label and grouped. In the thesis an original call and its back-translated copy had to stay in the same split.
- Every configuration is fitted on train and scored on validation.
- The configuration kept for each model maximises validation F1 minus a penalty for the gap between train and validation. Anything with a training F1 of 0.95 or more scores zero.
- The three best models for each representation are refitted on train plus validation and scored once on test.

**Monte Carlo check.** The whole pipeline is repeated on 100 random 80/20 splits: split, build features, fit, score. This shows how much the score depends on the split. It mattered more with 388 calls than with 20,000 sentences.

**Transformers** (`src/aedetect/transformer.py`).

- Fine-tuning with early stopping on validation F1.
- Long texts are cut into overlapping windows of 512 tokens, and a document is flagged if any of its windows is. That is how full call transcripts fit into BERT.
- Each ADE sentence fits in one window of 128 tokens.
- Settings follow the thesis (learning rate 3e-5, 2 epochs), except for a batch of 16 instead of 4.

## What the public data showed about the thesis pipeline

- **The cleaning hurts here.** TF-IDF on the raw text beats TF-IDF on the cleaned text for the same model: 0.631 against 0.597 test F1.
  - Removing punctuation glues "azithromycin-induced" into one rare token, so the word "induced" disappears.
  - Stopword removal drops words like "after" and "following", which carry the link between a drug and an event.
- **Stemming starves word2vec.** Only 54% of stemmed tokens have a vector, against 86% without stemming. Mean word2vec gains about 0.04 F1 without it.
- **Class weights matter when the classes are unbalanced.** The thesis calls were about half positive; these sentences are 20% positive.
  - On cleaned TF-IDF, the best validation F1 of logistic regression rises from 0.622 to 0.659 with `class_weight="balanced"`.
  - The strongly regularised configurations that the selection rule prefers suffer most without weights: they predict few positives.
  - The grids include both settings.
- **The selection rule picks cautious models.** It zeroes any configuration with a training F1 of 0.95 or more, so it prefers models with a small train/validation gap over models with a higher validation score.
  - On TF-IDF with no cleaning, plain validation F1 would have picked a logistic regression with validation F1 0.717, against 0.614 for the rule's pick.
  - With 388 calls the caution made sense. With 20,000 sentences it costs accuracy.
- **Fine-tuning a pretrained transformer wins clearly**, as it did in the thesis. BERT-base reaches 0.855 test F1 and DistilBERT 0.841, against 0.631 for the best classic model picked by the rule.

## Repo structure

```
src/aedetect/   data loading, cleaning, features, model grids, evaluation, transformer fine-tuning
notebooks/      01 data and cleaning, 02 classic models, 03 Monte Carlo, 04 transformers (run in order)
scripts/        download the dataset, the word2vec vectors and the NLTK and spaCy resources
tests/          unit tests for cleaning, features, splits and the selection rule
reports/        result tables written by the notebooks, the figures and the script that draws them
```

## How to reproduce

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py        # ADE Corpus V2, 1.7 MB
python scripts/download_word2vec.py    # Google News word2vec, 1.7 GB
python scripts/setup_resources.py      # NLTK stopwords and tokenizer, spaCy en_core_web_sm
pytest

jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_and_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_classic_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_transformer.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_monte_carlo.ipynb
python reports/make_figures.py
```

Run times on an Apple M2 with 8 GB of RAM:

| Notebook | Time |
|---|---|
| 01 | about 1 minute |
| 02 | about 40 minutes |
| 03 | about 15 minutes |
| 04 | about 2 hours: 15 minutes for DistilBERT, 1 hour 45 minutes for BERT-base |

Notebook 04 needs the most memory, so run it on its own. With 8 GB, BERT-base swapped to disk, which is why it took seven times longer than DistilBERT. Seeds are fixed, but transformer training on a GPU is not bit-for-bit deterministic, so its scores can move slightly between runs.

To use your own data, `aedetect.data.load_csv` reads any CSV with a text column, a 0/1 label and an optional group column.

## Limitations

- **The public data is a different task from the thesis.**
  - The thesis classified whole phone calls of about 800 words, transcribed by speech-to-text, with their own noise.
  - The stand-in classifies single written sentences from medical case reports, 17 words at the median.
  - So the public numbers show that the code works and how the methods compare. They do not say how well the thesis models did on calls.
- **The thesis numbers cannot be checked here.** The 59-call test set is small: one call is worth about 3 points of recall.
- **The grids are trimmed for the slow models**, so 20,000 sentences fit on a laptop. Every trimmed grid is marked in `src/aedetect/models.py`. The thesis grids were larger.
- **Back-translation augmentation is not rerun here.** In the thesis it added an Italian round-trip copy of each call.
- **The transformers run once, on one split.** They have no Monte Carlo spread, so differences of about 0.01 F1 between them are within noise.
- **Entity masking runs after lowercasing, as in the thesis.** spaCy finds far fewer entities in lowercased text, so on cased input it would be better to mask first.

**What I would try next:**

- Mask entities before lowercasing.
- Keep hyphenated words and negations through the cleaning.
- Tune the decision threshold for recall on validation. Missing an adverse event costs more than a false alarm.
- Try a biomedical model such as BioBERT or PubMedBERT.
