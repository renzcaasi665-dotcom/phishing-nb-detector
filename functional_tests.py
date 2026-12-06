"""Functional tests (Section 5.1). Run after training: python functional_tests.py"""
import sys

from inference import classify

# NOTE: replace these example messages with the exact messages your team wants to report.
CASES = [
    ("FT-01", "Obvious phishing: account-suspension message with a link", "Phishing",
     "URGENT! Your account is suspended. Verify now at http://secure-login.example.com"),
    ("FT-02", "Obvious phishing: prize-claim message", "Phishing",
     "Congratulations! You have won a 1000 prize. Claim your reward now."),
    ("FT-03", "Shortened URL and phone number", "Phishing",
     "Your parcel is held. Pay the fee at http://bit.ly/x1 or call 0917-123-4567"),
    ("FT-04", "Uppercase, heavy-punctuation phishing variant", "Phishing",
     "!!!URGENT!!! YOUR ACCOUNT IS LOCKED!!! VERIFY NOW!!!"),
    ("FT-05", "Legitimate: casual lunch plan", "Legitimate",
     "Are we still meeting for lunch at noon?"),
    ("FT-06", "Legitimate: request for class notes", "Legitimate",
     "Can you send me the notes from today's class?"),
    ("FT-07", "Very long legitimate message", "Legitimate",
     "Okay, see you later at the library. " * 30),
    ("FT-08", "Empty input", "Handled", ""),
    ("FT-09", "Whitespace-only input", "Handled", "   \n\t  "),
    ("FT-10", "Symbols and emoji only", "Handled", "!!! ??? ... :) :D"),
    ("FT-11", "Taglish message (known limitation)", "Legitimate",
     "Kain na tayo mamaya, saan ka ba?"),
    ("FT-12", "Same input submitted twice gives identical output", "Identical",
     "Your account is locked. Verify now."),
]


def fmt(out):
    return "Handled" if out is None else f"{out[0]} ({out[1]:.1%})"


def main():
    passed = 0
    for tid, desc, expected, text in CASES:
        out = classify(text)
        if expected == "Handled":
            ok, actual = out is None, fmt(out)
        elif expected == "Identical":
            ok = classify(text) == classify(text)
            actual = "Identical" if ok else "Different"
        else:
            ok, actual = out is not None and out[0] == expected, fmt(out)
        passed += ok
        print(f"{tid}  {'PASS' if ok else 'FAIL'}  expected={expected:<10} actual={actual}   [{desc}]")
    print(f"\n{passed}/{len(CASES)} passed")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
