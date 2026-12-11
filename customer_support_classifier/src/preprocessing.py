"""
preprocessing.py
----------------
Everything related to loading and cleaning the data and the text.

The SAME `preprocess_text` function is used during training and during
prediction. If the two ever differed (called "training-serving skew") the model
would see differently formatted text in production than it was trained on.
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Project paths (work no matter where you run the scripts from)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"

# Standard English stopwords from scikit-learn, but we KEEP negation words.
# "payment was NOT confirmed" and "payment was confirmed" mean opposite things,
# so removing "not" / "no" / "cannot" / "never" would throw away useful signal.
KEEP_WORDS = {"not", "no", "cannot", "never", "nor", "without"}
STOPWORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS


def clean_text(text: str) -> str:
    """Lowercase the text and remove punctuation, digits and extra spaces."""
    text = str(text).lower()                      # 1. lowercase conversion
    text = re.sub(r"[^a-z\s]", " ", text)         # 2. keep only letters (drops punctuation/digits)
    text = re.sub(r"\s+", " ", text).strip()      # 3. collapse repeated whitespace
    return text


def tokenize(text: str) -> list[str]:
    """Basic tokenization: split a cleaned sentence into words."""
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop very common words (the, is, a ...) and one-letter leftovers."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def preprocess_text(text: str) -> str:
    """Full pipeline for one text: clean -> tokenize -> remove stopwords -> join."""
    tokens = remove_stopwords(tokenize(clean_text(text)))
    return " ".join(tokens)


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the CSV with a clear error message if something is wrong."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/generate_dataset.py` first."
        )
    df = pd.read_csv(path)
    required = {"text", "category", "priority"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")
    return df


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the DataFrame:
      1. drop rows with missing text / labels
      2. add a `clean_text` column
      3. drop rows whose text became empty
      4. remove duplicate tickets
    Duplicates are removed BEFORE the train/test split. Otherwise the same
    ticket could appear in both sets and inflate the test score (data leakage).
    """
    df = df.copy()
    n_start = len(df)

    # 1. Missing values: we cannot train on a ticket with no text or no label.
    df = df.dropna(subset=["text", "category", "priority"])
    n_after_na = len(df)

    # 2. NLP preprocessing
    df["clean_text"] = df["text"].apply(preprocess_text)

    # 3. Empty after cleaning (e.g. only punctuation) -> useless
    df = df[df["clean_text"].str.len() > 0]

    # 4. Duplicates: identical cleaned text = same ticket. Keep the first one.
    df = df.drop_duplicates(subset="clean_text", keep="first")

    df = df.reset_index(drop=True)
    df.attrs["cleaning_summary"] = {
        "rows_raw": n_start,
        "rows_dropped_missing": n_start - n_after_na,
        "rows_dropped_duplicates_or_empty": n_after_na - len(df),
        "rows_clean": len(df),
    }
    return df


def load_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Convenience: load + clean in one call."""
    return prepare_dataframe(load_raw_data(path))


if __name__ == "__main__":
    # Quick demo: python src/preprocessing.py
    example = "My payment was DEDUCTED, but my order was not confirmed!!"
    print("original :", example)
    print("cleaned  :", clean_text(example))
    print("tokens   :", tokenize(clean_text(example)))
    print("final    :", preprocess_text(example))
