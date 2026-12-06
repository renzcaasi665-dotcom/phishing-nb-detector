# Naive Bayes-Based Phishing Message Detection System

Final project for CSCN04C Algorithms and Complexity, Lyceum of the Philippines University - Cavite.
A Multinomial Naive Bayes classifier that labels a pasted text message as **Phishing** or **Legitimate**,
with a Streamlit interface.

## Files

| File | Purpose |
|---|---|
| `preprocessing.py` | `clean_text()`: lowercasing, URL/phone/number placeholders, tokenization, stop-word removal |
| `train.py` | Data preparation, grid search (Bag-of-Words vs TF-IDF), evaluation, saves `model.joblib` and `results/` |
| `inference.py` | `classify()`: used by the app and the tests |
| `app.py` | Streamlit interface |
| `nb_scratch.py` | From-scratch reference implementation; checks the worked example and compares with scikit-learn |
| `functional_tests.py` | Twelve functional test cases |
| `data/` | Put the dataset CSV here (see `data/README.md`) |

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Run

```bash
python nb_scratch.py             # verifies the reference implementation (worked example)
python train.py                  # trains and evaluates; needs data/Dataset_5971.csv
python functional_tests.py       # runs the 12 functional tests
streamlit run app.py             # opens the app at http://localhost:8501
```

`python train.py --data PATH` uses a dataset file in another location. Results are written to `results/`
(`cv_results_bow.csv`, `cv_results_tfidf.csv`, `top_terms.csv`, `metrics.json`). All random operations use seed 42.

## Notes

- The dataset is not included. Download it from Mendeley Data (Mishra & Soni, 2022) and cite it.
- The app processes a message in memory only and does not store it.
- The output is a screening aid, not a replacement for your own judgment.
