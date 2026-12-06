"""Collects every number and figure needed for Chapter 5 in one run.

Usage:   python collect_results.py                 (default: --dedup normalized)
         python collect_results.py --dedup raw

Writes to results/: chapter5_numbers.txt, misclassified.csv, top_terms.csv,
figure_5_1_confusion_matrix.png, figure_5_2_training_time.png
Does not overwrite model.joblib.
"""
import argparse
import ctypes
import math
import os
import platform
import statistics
import time
import tracemalloc

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split

from train import ROOT, SEED, load_data, top_terms, tune

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LINES = []


def P(text=""):
    print(text)
    LINES.append(str(text))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def total_ram_gb():
    try:
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("tp", ctypes.c_ulonglong),
                        ("ap", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
        s = MS()
        s.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.tp / 1024 ** 3
    except Exception:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
        except Exception:
            return float("nan")


def metrics(model, X, y):
    p = model.predict(X)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, p), prec=pr[0], rec=rc[0], f1=f1[0], tn=tn, fp=fp, fn=fn, tp=tp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "Dataset_5971.csv"))
    ap.add_argument("--dedup", choices=["raw", "normalized"], default="normalized")
    args = ap.parse_args()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    # ---- environment (Table 5.2)
    P("== ENVIRONMENT (Table 5.2) ==")
    P(f"Operating system: {platform.system()} {platform.release()} ({platform.version()})")
    P(f"Processor: {platform.processor()}, {os.cpu_count()} logical processors")
    P(f"Memory (RAM): {total_ram_gb():.1f} GB")
    P(f"Python {platform.python_version()} | scikit-learn {sklearn.__version__} | "
      f"pandas {pd.__version__} | NumPy {np.__version__}")

    # ---- data preparation (Tables 3.2, 5.3)
    P("\n== DATA PREPARATION (Tables 3.2 and 5.3), dedup mode: " + args.dedup + " ==")
    try:
        raw = pd.read_csv(args.data, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(args.data, encoding="latin-1")
    raw.columns = [c.strip().upper() for c in raw.columns]
    lab = raw["LABEL"].astype(str).str.strip().str.lower()
    P("Original labels: " + ", ".join(f"{k}={v}" for k, v in lab.value_counts().items()) + f", total={len(raw)}")
    binary = lab.isin(["ham", "smishing"]).sum()
    P(f"Binary subset: {binary} (Phishing {(lab == 'smishing').sum()}, Legitimate {(lab == 'ham').sum()})")
    df = load_data(__import__('pathlib').Path(args.data), args.dedup)
    n_ph, n_lg = int(df["y"].sum()), int((df["y"] == 0).sum())
    P(f"After duplicates removed: {len(df)} (Phishing {n_ph} = {n_ph / len(df):.1%}, Legitimate {n_lg})")
    P(f"Duplicates removed: Phishing {(lab == 'smishing').sum() - n_ph}, Legitimate {(lab == 'ham').sum() - n_lg}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)
    P(f"Training set: {len(X_train)} (Phishing {int(y_train.sum())}, Legitimate {int((y_train == 0).sum())})")
    P(f"Test set: {len(X_test)} (Phishing {int(y_test.sum())}, Legitimate {int((y_test == 0).sum())})")

    # ---- tuning and evaluation (Tables 5.4 to 5.6)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    bow, tfidf = tune(CountVectorizer, X_train, y_train, cv), tune(TfidfVectorizer, X_train, y_train, cv)
    P("\n== BEST SETTINGS AND CROSS-VALIDATION (Table 5.4, 5.5) ==")
    for name, s in (("Bag-of-Words", bow), ("TF-IDF", tfidf)):
        P(f"{name}: CV F1 = {s.best_score_:.4f}; {s.best_params_}")
    best = max([bow, tfidf], key=lambda s: s.best_score_)
    best_name = "TF-IDF" if best is tfidf else "Bag-of-Words"
    model = best.best_estimator_
    P(f"Selected (higher CV F1): {best_name}")

    P("\n== TEST-SET RESULTS, Phishing class (Table 5.5) ==")
    res = {}
    for name, s in (("Bag-of-Words", bow), ("TF-IDF", tfidf)):
        m = metrics(s.best_estimator_, X_test, y_test)
        res[name] = m
        P(f"{name}: CV F1 {s.best_score_:.4f} | accuracy {m['acc']:.4f} | precision {m['prec']:.4f} | "
          f"recall {m['rec']:.4f} | F1 {m['f1']:.4f} | TN {m['tn']} FP {m['fp']} FN {m['fn']} TP {m['tp']} | "
          f"errors {m['fp'] + m['fn']}")
    m = res[best_name]
    n_test = len(X_test)
    P(f"\n== PER-CLASS RESULTS, {best_name} (Table 5.6) ==")
    pred = model.predict(X_test)
    pr, rc, f1, sup = precision_recall_fscore_support(y_test, pred, labels=[0, 1], zero_division=0)
    P(f"Phishing:   precision {pr[1]:.4f} recall {rc[1]:.4f} F1 {f1[1]:.4f} messages {sup[1]}")
    P(f"Legitimate: precision {pr[0]:.4f} recall {rc[0]:.4f} F1 {f1[0]:.4f} messages {sup[0]}")
    P(f"Overall accuracy {m['acc']:.4f} ({m['tn'] + m['tp']} of {n_test} correct)")
    P(f"Legitimate test messages: {m['tn']} correct, {m['fp']} false positives ({m['fp'] / (m['tn'] + m['fp']):.1%})")
    P(f"Phishing test messages: {m['tp']} detected, {m['fn']} missed ({m['fn'] / (m['tp'] + m['fn']):.1%})")
    P(f"Always-Legitimate baseline accuracy: {(y_test == 0).mean():.4f} ({int((y_test == 0).sum())} of {n_test})")
    P(f"CV F1 vs test F1 gap: {abs(best.best_score_ - m['f1']) * 100:.1f} points")
    P(f"One phishing message changes recall by {100 / int(y_test.sum()):.1f} percentage points")

    P("\n== 95% WILSON INTERVALS (Section 5.4.1) ==")
    for name, mm in res.items():
        lo, hi = wilson(mm["tp"], mm["tp"] + mm["fn"])
        lo2, hi2 = wilson(mm["tp"], mm["tp"] + mm["fp"])
        P(f"{name}: recall {lo:.3f} to {hi:.3f}; precision {lo2:.3f} to {hi2:.3f}")

    # ---- figures
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["Legitimate", "Phishing"])
    ax.set_yticks([0, 1], ["Legitimate", "Phishing"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Confusion matrix ({n_test} test messages)")
    fig.tight_layout()
    fig.savefig(out_dir / "figure_5_1_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # ---- training time (Table 5.7)
    P("\n== TRAINING TIME (Table 5.7), mean of 5 runs ==")
    sizes, means, sds = [], [], []
    for frac in (0.25, 0.5, 0.75, 1.0):
        if frac < 1.0:
            Xs, _, ys, _ = train_test_split(X_train, y_train, train_size=frac, stratify=y_train, random_state=SEED)
        else:
            Xs, ys = X_train, y_train
        times = []
        for _ in range(5):
            mdl = clone(model)
            t0 = time.perf_counter()
            mdl.fit(Xs, ys)
            times.append((time.perf_counter() - t0) * 1000)
        mean, sd = statistics.mean(times), statistics.stdev(times)
        sizes.append(len(Xs)); means.append(mean); sds.append(sd)
        P(f"{int(frac * 100)}% | {len(Xs)} messages | mean {mean:.1f} ms | SD {sd:.1f} ms | {mean * 1000 / len(Xs):.1f} us per message")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar(sizes, means, yerr=sds, marker="o", capsize=4)
    ax.set_xlabel("Number of training messages")
    ax.set_ylabel("Training time (ms)")
    ax.set_title("Training time against training-set size")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_5_2_training_time.png", dpi=200)
    plt.close(fig)

    # ---- prediction time, memory, size (Table 5.8)
    P("\n== PREDICTION TIME, MODEL SIZE AND MEMORY (Table 5.8) ==")
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); model.predict_proba(X_test); t.append((time.perf_counter() - t0) * 1000)
    P(f"All {n_test} test messages in one call: {statistics.mean(t):.1f} ms ({statistics.mean(t) / n_test:.3f} ms per message)")
    raw_test = df.loc[X_test.index, "TEXT"].astype(str)
    order = raw_test.str.len().sort_values().index
    for label, idx in (("50 shortest", order[:50]), ("50 longest", order[-50:])):
        times = []
        for i in idx:
            c = df.loc[i, "clean"]
            t0 = time.perf_counter()
            for _ in range(3):
                model.predict_proba([c])
            times.append((time.perf_counter() - t0) * 1000 / 3)
        P(f"Single message, {label} (average {raw_test.loc[idx].str.len().mean():.0f} characters): {statistics.mean(times):.2f} ms")
    P(f"Vocabulary size: {len(model.named_steps['vec'].vocabulary_)} terms")
    tmp = out_dir / "_tmp_model.joblib"
    joblib.dump(model, tmp)
    P(f"Saved model file: {tmp.stat().st_size / 1024:.0f} KB")
    tmp.unlink()
    tracemalloc.start()
    clone(model).fit(X_train, y_train)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    P(f"Peak Python-allocated memory while training on {len(X_train)} messages: {peak / 1024 ** 2:.1f} MB")

    # ---- misclassified messages (Table 5.9) and top terms (Section 5.4.4)
    prob = model.predict_proba(X_test)[:, 1]
    wrong = (prob >= 0.5).astype(int) != y_test.values
    mis = pd.DataFrame({"actual": np.where(y_test.values[wrong] == 1, "Phishing", "Legitimate"),
                        "predicted": np.where(prob[wrong] >= 0.5, "Phishing", "Legitimate"),
                        "confidence": np.where(prob[wrong] >= 0.5, prob[wrong], 1 - prob[wrong]).round(3),
                        "message": raw_test[wrong].values})
    mis.to_csv(out_dir / "misclassified.csv", index=False)
    P(f"\n== MISCLASSIFIED TEST MESSAGES (Table 5.9): {len(mis)} -> results/misclassified.csv ==")
    P("(mask phone numbers, links and email addresses before putting them in the report)")
    for i, r in mis.iterrows():
        P(f"{i + 1}. {r['actual']} -> {r['predicted']} ({r['confidence']:.1%}): {str(r['message'])[:150]}")
    tt = top_terms(model, 12)
    tt.to_csv(out_dir / "top_terms.csv", index=False)
    P("\n== TOP TERMS (Section 5.4.4) ==")
    P("Phishing: " + ", ".join(tt[tt["class"] == "phishing"]["term"]))
    P("Legitimate: " + ", ".join(tt[tt["class"] == "legitimate"]["term"]))

    (out_dir / "chapter5_numbers.txt").write_text("\n".join(LINES), encoding="utf-8")
    print("\nSaved results/chapter5_numbers.txt, misclassified.csv, top_terms.csv and two figures.")


if __name__ == "__main__":
    main()