"""Offline pipeline: prepare data, tune, evaluate and save the model (Chapters 3 and 5)."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocessing import clean_text

SEED = 42
ROOT = Path(__file__).resolve().parent
GRID = {
    "vec__ngram_range": [(1, 1), (1, 2)],
    "vec__min_df": [1, 2],
    "nb__alpha": [0.1, 0.5, 1.0],
}


def load_data(path: Path, dedup: str = "normalized") -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df.columns = [c.strip().upper() for c in df.columns]
    print(f"Original dataset: {len(df)} records")

    df["LABEL"] = df["LABEL"].astype(str).str.strip().str.lower()
    df = df[df["LABEL"].isin(["ham", "smishing"])]            # Spam excluded
    print(f"Binary subset (Spam excluded): {len(df)}")

    df = df.dropna(subset=["TEXT"])
    df = df[df["TEXT"].astype(str).str.strip() != ""]
    df = df.copy()
    df["y"] = (df["LABEL"] == "smishing").astype(int)          # Phishing = 1
    before = len(df)
    if dedup == "raw":                       # exact same raw text
        df = df.drop_duplicates(subset="TEXT").copy()
    else:                                    # same text ignoring case and extra spaces
        norm = df["TEXT"].astype(str).str.lower().str.split().str.join(" ")
        df = df[~norm.duplicated()].copy()
    print(f"Removed {before - len(df)} duplicates ({dedup}) -> {len(df)} messages")

    df["clean"] = df["TEXT"].astype(str).map(clean_text)
    print(f"Phishing: {int(df['y'].sum())} ({df['y'].mean():.1%}), "
          f"Legitimate: {int((df['y'] == 0).sum())}")
    return df


def tune(vectorizer_class, X_train, y_train, cv):
    pipe = Pipeline([("vec", vectorizer_class(lowercase=False)), ("nb", MultinomialNB())])
    search = GridSearchCV(pipe, GRID, scoring="f1", cv=cv, n_jobs=-1)
    return search.fit(X_train, y_train)


def top_terms(model, k=20) -> pd.DataFrame:
    terms = model.named_steps["vec"].get_feature_names_out()
    ratio = model.named_steps["nb"].feature_log_prob_[1] - model.named_steps["nb"].feature_log_prob_[0]
    order = ratio.argsort()
    rows = [("phishing", terms[i], float(ratio[i])) for i in order[::-1][:k]]
    rows += [("legitimate", terms[i], float(ratio[i])) for i in order[:k]]
    return pd.DataFrame(rows, columns=["class", "term", "log_ratio_phishing_vs_legit"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "Dataset_5971.csv"))
    ap.add_argument("--dedup", choices=["raw", "normalized"], default="normalized",
                    help="raw = exact same text; normalized = same text ignoring case and spacing")
    args = ap.parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}\nSee data/README.md for download instructions.")

    (ROOT / "results").mkdir(exist_ok=True)
    df = load_data(data_path, args.dedup)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    bow = tune(CountVectorizer, X_train, y_train, cv)
    tfidf = tune(TfidfVectorizer, X_train, y_train, cv)
    pd.DataFrame(bow.cv_results_).to_csv(ROOT / "results" / "cv_results_bow.csv", index=False)
    pd.DataFrame(tfidf.cv_results_).to_csv(ROOT / "results" / "cv_results_tfidf.csv", index=False)

    # Selection uses cross-validation F1 only; the test set is used once afterwards.
    names = {id(bow): "Bag-of-Words", id(tfidf): "TF-IDF"}
    for s in (bow, tfidf):
        print(f"{names[id(s)]}: CV F1 = {s.best_score_:.4f}  params = {s.best_params_}")
    best = max([bow, tfidf], key=lambda s: s.best_score_)
    print("Selected:", names[id(best)])

    metrics = {}
    for s in (bow, tfidf):
        p = s.predict(X_test)
        rep = classification_report(y_test, p, output_dict=True, digits=4)
        metrics[names[id(s)]] = {
            "cv_f1": s.best_score_, "params": {k: str(v) for k, v in s.best_params_.items()},
            "accuracy": accuracy_score(y_test, p),
            "phishing_precision": rep["1"]["precision"],
            "phishing_recall": rep["1"]["recall"],
            "phishing_f1": rep["1"]["f1-score"],
            "confusion_matrix": confusion_matrix(y_test, p).tolist()}
    pred = best.predict(X_test)
    print(classification_report(y_test, pred, target_names=["Legitimate", "Phishing"], digits=4))
    print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, pred))

    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    top_terms(best.best_estimator_).to_csv(ROOT / "results" / "top_terms.csv", index=False)
    joblib.dump(best.best_estimator_, ROOT / "model.joblib")
    print("Saved model.joblib and results/*")


if __name__ == "__main__":
    main()