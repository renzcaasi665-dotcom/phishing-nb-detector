"""Text cleaning shared by the training pipeline and the application (Section 3.3)."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b[a-z0-9-]+\.(?:com|net|org|ly|co|ph|info)\b\S*")
PHONE_RE = re.compile(r"\+?\d[\d\-\s()]{7,}\d")
NUM_RE = re.compile(r"\d+")
TOKEN_RE = re.compile(r"[a-z]+")


def clean_text(message: str) -> str:
    """Lowercase, replace links/phones/numbers with placeholders, tokenize, drop stop words."""
    text = message.lower()
    text = URL_RE.sub(" urltoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    tokens = TOKEN_RE.findall(text)
    tokens = [t for t in tokens if len(t) > 1 and t not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


if __name__ == "__main__":
    demo = "URGENT! Your account is locked. Verify at http://bit.ly/x1 or call 0917-123-4567 now"
    print(clean_text(demo))
