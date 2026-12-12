"""
Shared text preprocessing for the Fake News Detection project.

The SAME functions are used by:
  * data/prepare_data.py      (to build the train / val / test splits)
  * notebooks/00_data_and_baseline.ipynb
  * api/app.py                (so the API cleans text exactly like training)

Why this matters for ISOT:
  Almost every REAL article in ISOT starts with a dateline such as
  "WASHINGTON (Reuters) - ...". If we keep it, a model can reach ~100 % by
  just detecting the word "Reuters". We remove these source artefacts so the
  models must learn from the actual content and writing style.
"""
import re

# "WASHINGTON (Reuters) - "  /  "LONDON/PARIS (Reuters) -"  /  "(Reuters) -"
_DATELINE_RE = re.compile(r"^[^\n]{0,120}?\(\s*reuters\s*\)\s*[-–—]\s*", re.IGNORECASE)
_REUTERS_RE = re.compile(r"\breuters\b", re.IGNORECASE)
_URL_RE = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+)", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@\w+")
_IMAGE_CREDIT_RE = re.compile(r"(featured image|photo|image) (via|by|credit)[^.\n]*", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Light cleaning that keeps the natural sentence (needed by transformers)."""
    if not isinstance(text, str):
        return ""
    text = _DATELINE_RE.sub("", text.strip())
    text = _REUTERS_RE.sub("", text)
    text = _URL_RE.sub(" ", text)
    text = _HANDLE_RE.sub(" ", text)
    text = _IMAGE_CREDIT_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def build_input(title, text) -> str:
    """Model input = cleaned title + ' . ' + cleaned body."""
    title = clean_text(title)
    body = clean_text(text)
    if title and body:
        return f"{title} . {body}"
    return title or body


# Label convention used everywhere in the project
LABELS = {0: "REAL", 1: "FAKE"}
LABEL2ID = {"REAL": 0, "FAKE": 1}
