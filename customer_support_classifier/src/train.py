"""
train.py
--------
Trains and compares models for TWO tasks:
    1. category  (what is the complaint about?)
    2. priority  (Low / Medium / High)

Run:  python src/train.py

Outputs
    models/category_model.joblib      best category pipeline
    models/priority_model.joblib      best priority pipeline
    models/metrics.json               all metrics (read by the Streamlit app)
    reports/*.png                     charts

Key ideas (good interview talking points)
    * Each model is a scikit-learn Pipeline: TF-IDF -> classifier.
      The TF-IDF vectorizer is fitted ONLY on training data  => no data leakage.
    * One shared stratified train/test split is used for both tasks.
    * The best model is chosen with cross-validation on the TRAINING set, so the
      test set stays untouched until the final evaluation.
    * Macro-averaged metrics treat every class equally, which matters when the
      classes are imbalanced.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts to files without needing a screen
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocessing import PROJECT_ROOT, load_clean_data
from visualize import (PRIORITY_COLORS, plot_confusion_matrix, plot_distribution,
                       plot_model_comparison, plot_top_words)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42
TEST_SIZE = 0.2
PRIORITY_ORDER = ["Low", "Medium", "High"]


def make_pipeline(classifier) -> Pipeline:
    """TF-IDF (unigrams + bigrams) followed by a classifier."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", classifier),
    ])


def get_candidate_models() -> dict:
    """The algorithms we compare. A fresh instance is created for every task."""
    return {
        "Naive Bayes": make_pipeline(MultinomialNB(alpha=0.5)),
        "Logistic Regression": make_pipeline(
            # class_weight="balanced" gives rare classes more weight (imbalance)
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1)),
    }


def evaluate(model, X_test, y_test, labels) -> dict:
    """Compute every metric on the held-out test set."""
    pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
    }


def run_task(task_name, X_train, X_test, y_train, y_test, labels) -> tuple:
    """Train, compare and evaluate all models for one task. Returns (best_model, results)."""
    print(f"\n{'=' * 60}\nTASK: {task_name.upper()}\n{'=' * 60}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fitted, results = {}, {}

    for name, pipeline in get_candidate_models().items():
        # 5-fold cross-validation on the training data only
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv,
                                    scoring="f1_macro", n_jobs=1)
        # Fit on the full training set, then score on the untouched test set
        pipeline.fit(X_train, y_train)
        test_scores = evaluate(pipeline, X_test, y_test, labels)
        fitted[name] = pipeline
        results[name] = {
            "cv_f1_macro_mean": float(cv_scores.mean()),
            "cv_f1_macro_std": float(cv_scores.std()),
            "test": {k: float(v) for k, v in test_scores.items()},
        }
        print(f"{name:<20} CV F1 = {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f}) | "
              f"test acc = {test_scores['accuracy']:.3f} | test F1 = {test_scores['f1_macro']:.3f}")

    # Choose the winner using CROSS-VALIDATION (not the test set).
    best_name = max(results, key=lambda n: results[n]["cv_f1_macro_mean"])
    best_model = fitted[best_name]
    print(f"--> Best model for {task_name}: {best_name}")

    pred = best_model.predict(X_test)
    report_text = classification_report(y_test, pred, labels=labels, zero_division=0)
    report_dict = classification_report(y_test, pred, labels=labels,
                                        zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, pred, labels=labels)
    print(f"\nClassification report ({best_name}, test set):\n{report_text}")

    task_result = {
        "labels": labels,
        "models": results,
        "best_model": best_name,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
    }
    return best_model, task_result


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # ---------- 1. Load and clean ----------
    df = load_clean_data()
    summary = df.attrs["cleaning_summary"]
    print("Cleaning summary:", summary)

    X = df["clean_text"]
    category_labels = sorted(df["category"].unique())

    # ---------- 2. One shared train/test split ----------
    # Stratify on category+priority together so BOTH label sets keep their
    # proportions in train and test.
    strat = df["category"] + "|" + df["priority"]
    idx_train, idx_test = train_test_split(
        df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat)
    X_train, X_test = X.loc[idx_train], X.loc[idx_test]
    print(f"Train size: {len(idx_train)} | Test size: {len(idx_test)}")

    # ---------- 3. Train both tasks ----------
    cat_model, cat_result = run_task("category", X_train, X_test,
                                     df.loc[idx_train, "category"], df.loc[idx_test, "category"],
                                     category_labels)
    pri_model, pri_result = run_task("priority", X_train, X_test,
                                     df.loc[idx_train, "priority"], df.loc[idx_test, "priority"],
                                     PRIORITY_ORDER)

    # ---------- 4. Save models ----------
    joblib.dump(cat_model, MODELS_DIR / "category_model.joblib")
    joblib.dump(pri_model, MODELS_DIR / "priority_model.joblib")

    metrics = {
        "meta": {
            **summary,
            "train_size": int(len(idx_train)),
            "test_size": int(len(idx_test)),
            "data_source": "synthetic (generated by src/generate_dataset.py)",
        },
        "category": cat_result,
        "priority": pri_result,
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---------- 5. Save charts ----------
    charts = {
        "category_distribution.png": plot_distribution(df["category"], "Ticket category distribution"),
        "priority_distribution.png": plot_distribution(df["priority"], "Ticket priority distribution",
                                                       colors=PRIORITY_COLORS),
        "category_model_comparison.png": plot_model_comparison(cat_result, "Category models: test performance"),
        "priority_model_comparison.png": plot_model_comparison(pri_result, "Priority models: test performance"),
        "category_confusion_matrix.png": plot_confusion_matrix(
            cat_result["confusion_matrix"], category_labels,
            f"Category confusion matrix ({cat_result['best_model']})"),
        "priority_confusion_matrix.png": plot_confusion_matrix(
            pri_result["confusion_matrix"], PRIORITY_ORDER,
            f"Priority confusion matrix ({pri_result['best_model']})"),
        "top_words.png": plot_top_words(df["clean_text"]),
    }
    for filename, fig in charts.items():
        fig.savefig(REPORTS_DIR / filename, dpi=130, bbox_inches="tight")
        plt.close(fig)

    print(f"\nSaved models to {MODELS_DIR}")
    print(f"Saved charts to {REPORTS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}")
        sys.exit(1)
