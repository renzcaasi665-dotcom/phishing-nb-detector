"""Classification function used by both the Streamlit app and the functional tests."""
from functools import lru_cache
from pathlib import Path

import joblib

from preprocessing import clean_text

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.joblib not found. Run `python train.py` first (see README).")
    return joblib.load(MODEL_PATH)


def classify(message, threshold: float = 0.5):
    """Return (label, confidence) or None when the message has no usable words."""
    cleaned = clean_text(message or "")
    if not cleaned.strip():
        return None
    p_phish = float(load_model().predict_proba([cleaned])[0][1])
    if p_phish >= threshold:
        return "Phishing", p_phish
    return "Legitimate", 1.0 - p_phish
