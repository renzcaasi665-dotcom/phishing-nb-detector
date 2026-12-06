"""From-scratch Multinomial Naive Bayes following Algorithms 3.1 and 3.2 (reference implementation)."""
import math
from collections import Counter


def train_nb(docs, labels, alpha=1.0):
    classes = sorted(set(labels))
    vocab = {t for d in docs for t in d}
    N = len(docs)
    n_docs = Counter(labels)
    counts = {c: Counter() for c in classes}
    for d, y in zip(docs, labels):
        counts[y].update(d)
    log_prior, log_lik = {}, {}
    for c in classes:
        log_prior[c] = math.log(n_docs[c] / N)
        total_c = sum(counts[c].values())
        denom = total_c + alpha * len(vocab)
        log_lik[c] = {t: math.log((counts[c][t] + alpha) / denom) for t in vocab}
    return vocab, log_prior, log_lik


def predict_nb(tokens, vocab, log_prior, log_lik):
    tokens = [t for t in tokens if t in vocab]
    score = {c: log_prior[c] + sum(log_lik[c][t] for t in tokens) for c in log_prior}
    m = max(score.values())
    exps = {c: math.exp(s - m) for c, s in score.items()}
    z = sum(exps.values())
    best = max(score, key=score.get)
    return best, exps[best] / z


if __name__ == "__main__":
    msgs = ["claim your prize now", "verify your account now", "see you at lunch", "meeting moved to noon"]
    labels = ["Phishing", "Phishing", "Legitimate", "Legitimate"]
    test = "verify your prize now"

    model = train_nb([m.split() for m in msgs], labels, alpha=1.0)
    label, conf = predict_nb(test.split(), *model)
    assert label == "Phishing" and abs(conf - 36 / 37) < 1e-9
    print(f"Reference implementation: {label}, posterior = {conf:.4f} (expected 36/37 = {36/37:.4f})")

    # Cross-check against scikit-learn on the same toy data.
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    vec = CountVectorizer(token_pattern=r"\S+")
    clf = MultinomialNB(alpha=1.0).fit(vec.fit_transform(msgs), labels)
    proba = dict(zip(clf.classes_, clf.predict_proba(vec.transform([test]))[0]))
    print(f"scikit-learn:             {max(proba, key=proba.get)}, posterior = {max(proba.values()):.4f}")
    assert abs(max(proba.values()) - conf) < 1e-9
    print("Both implementations agree.")
