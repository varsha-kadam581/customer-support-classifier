"""
predict.py
----------
Loads the trained models and predicts category + priority for new text.

Use from Python:
    from predict import TicketPredictor
    predictor = TicketPredictor()
    predictor.predict("My payment was deducted, but my order was not confirmed.")

Use from the terminal:
    python src/predict.py "My payment was deducted, but my order was not confirmed."
"""

import sys
from pathlib import Path

import joblib

from preprocessing import PROJECT_ROOT, preprocess_text

MODELS_DIR = PROJECT_ROOT / "models"


class TicketPredictor:
    """Wraps both trained pipelines so callers only deal with one object."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        cat_path = Path(models_dir) / "category_model.joblib"
        pri_path = Path(models_dir) / "priority_model.joblib"
        for p in (cat_path, pri_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Model file not found: {p}. Run `python src/train.py` first.")
        self.category_model = joblib.load(cat_path)
        self.priority_model = joblib.load(pri_path)

    @staticmethod
    def _top_probabilities(model, cleaned: str) -> dict:
        """Return {class: probability} sorted from most to least likely."""
        probs = model.predict_proba([cleaned])[0]
        pairs = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
        return {label: float(p) for label, p in pairs}

    def _validate(self, text) -> str:
        if text is None or not str(text).strip():
            raise ValueError("Please enter a complaint text.")
        cleaned = preprocess_text(text)
        if not cleaned:
            raise ValueError("The text has no usable words after cleaning. "
                             "Please describe the problem in a few words.")
        return cleaned

    def predict_category(self, text: str) -> dict:
        cleaned = self._validate(text)
        probs = self._top_probabilities(self.category_model, cleaned)
        label = next(iter(probs))
        return {"label": label, "confidence": probs[label],
                "probabilities": probs, "cleaned_text": cleaned}

    def predict_priority(self, text: str) -> dict:
        cleaned = self._validate(text)
        probs = self._top_probabilities(self.priority_model, cleaned)
        label = next(iter(probs))
        return {"label": label, "confidence": probs[label],
                "probabilities": probs, "cleaned_text": cleaned}

    def predict(self, text: str) -> dict:
        """Predict both category and priority."""
        return {"category": self.predict_category(text),
                "priority": self.predict_priority(text)}

    def top_terms(self, text: str, task: str = "category", n: int = 5) -> list:
        """
        Words in the ticket that exist in the model vocabulary, ranked by TF-IDF
        weight. Used to explain WHICH words the model could use for its decision.
        """
        cleaned = self._validate(text)
        model = self.category_model if task == "category" else self.priority_model
        tfidf = model.named_steps["tfidf"]
        vec = tfidf.transform([cleaned])
        names = tfidf.get_feature_names_out()
        coo = vec.tocoo()
        ranked = sorted(zip(coo.col, coo.data), key=lambda x: x[1], reverse=True)
        return [(names[i], float(w)) for i, w in ranked[:n]]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "your complaint text"')
        sys.exit(1)
    try:
        result = TicketPredictor().predict(" ".join(sys.argv[1:]))
        print(f"Category: {result['category']['label']} "
              f"({result['category']['confidence']:.0%})")
        print(f"Priority: {result['priority']['label']} "
              f"({result['priority']['confidence']:.0%})")
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}")
        sys.exit(1)
