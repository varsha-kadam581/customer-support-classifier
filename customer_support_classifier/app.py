"""
app.py  -  Streamlit dashboard
Run:  streamlit run app.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

# Make `src/` importable no matter where Streamlit is launched from
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import TicketPredictor                       # noqa: E402
from preprocessing import load_clean_data, load_raw_data  # noqa: E402
from visualize import (PRIORITY_COLORS, plot_confusion_matrix,  # noqa: E402
                       plot_distribution, plot_model_comparison, plot_top_words)

st.set_page_config(page_title="Support Ticket Classifier", page_icon="🎫", layout="wide")

PRIORITY_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
SAMPLES = [
    "My payment was deducted, but my order was not confirmed.",
    "The app crashes every time I open the checkout page, please fix this immediately",
    "I want to know if you offer international shipping, no rush",
    "Someone else has accessed my account and changed my email",
    "The phone battery is swelling and getting very hot",
]


# ---------- cached loaders (run once, not on every click) ----------
@st.cache_resource
def get_predictor():
    return TicketPredictor()


@st.cache_data
def get_metrics():
    with open(ROOT / "models" / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def get_data():
    return load_raw_data(), load_clean_data()


def show_fig(fig):
    """Render a matplotlib figure and free its memory."""
    st.pyplot(fig)
    plt.close(fig)


# ---------- make sure training has been done ----------
try:
    predictor = get_predictor()
    metrics = get_metrics()
    raw_df, df = get_data()
except FileNotFoundError as err:
    st.error(f"{err}")
    st.info("From the project folder run:\n\n`python src/generate_dataset.py`\n\n`python src/train.py`")
    st.stop()

# ---------- header ----------
st.title("🎫 AI-Powered Customer Support Ticket Classifier")
st.caption("Predicts the **category** and **priority** of a customer complaint using TF-IDF and "
           "machine learning (scikit-learn).")
st.warning("The dataset used here is **synthetic** (generated from templates), not real customer "
           "data. Scores will be higher than on real-world tickets.")

tab_intro, tab_data, tab_perf, tab_viz, tab_try = st.tabs(
    ["📘 Introduction", "🗂️ Dataset", "📊 Model performance", "📈 Visualizations", "🤖 Try it"])

# ---------- 1. Introduction ----------
with tab_intro:
    st.subheader("What does this project do?")
    st.write(
        "Support teams receive thousands of messages every day. Reading and sorting each one by "
        "hand is slow. This system reads a complaint and automatically predicts:")
    c1, c2 = st.columns(2)
    c1.info("**Category** — what the complaint is about (e.g. Payment Issue, Delivery Delay).")
    c2.info("**Priority** — how quickly it needs attention (Low, Medium or High).")
    st.subheader("How the prediction works")
    st.markdown(
        """
1. **Clean the text** – lowercase, remove punctuation, split into words, remove common
   stopwords (like *the*, *is*). Words like *not* are kept because they change the meaning.
2. **TF-IDF** – every ticket becomes a list of numbers. Words that are frequent in a ticket but
   rare overall (like *deducted*) get a high weight; common words get a low weight.
3. **Classifier** – a trained model (chosen from Naive Bayes, Logistic Regression and Random
   Forest) turns those numbers into a probability for each class and picks the highest.
4. **Two separate models** – one predicts the category, another predicts the priority.

Nothing is hardcoded: every prediction comes from the saved, trained models.
        """)

# ---------- 2. Dataset ----------
with tab_data:
    st.subheader("Dataset overview")
    summ = metrics["meta"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw rows", summ["rows_raw"])
    m2.metric("After cleaning", summ["rows_clean"])
    m3.metric("Training rows", summ["train_size"])
    m4.metric("Test rows", summ["test_size"])
    st.caption(f"Cleaning removed {summ['rows_dropped_missing']} rows with missing values and "
               f"{summ['rows_dropped_duplicates_or_empty']} duplicate/empty rows. "
               f"Source: {summ['data_source']}.")
    st.markdown(
        """
| Column | Meaning |
|---|---|
| `ticket_id` | Unique ticket number |
| `text` | The customer's complaint (raw text) |
| `category` | Label 1: topic of the complaint |
| `priority` | Label 2: Low / Medium / High |
| `source` | Always `synthetic` here |
| `clean_text` | Added by preprocessing (lowercase, no punctuation, no stopwords) |
        """)
    st.dataframe(df[["ticket_id", "text", "clean_text", "category", "priority"]].head(15),
                 width="stretch")

# ---------- 3. Performance ----------
with tab_perf:
    st.subheader("Model performance (held-out test set)")
    st.caption("The best model per task was chosen with 5-fold cross-validation on the training "
               "data, so the test set was never used to pick a winner.")
    for task, title in (("category", "Category prediction"), ("priority", "Priority prediction")):
        res = metrics[task]
        st.markdown(f"### {title}")
        best = res["models"][res["best_model"]]["test"]
        st.success(f"Best model: **{res['best_model']}**")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{best['accuracy']:.3f}")
        b.metric("Precision (macro)", f"{best['precision_macro']:.3f}")
        c.metric("Recall (macro)", f"{best['recall_macro']:.3f}")
        d.metric("F1 (macro)", f"{best['f1_macro']:.3f}")

        rows = [{"Model": name,
                 "CV F1 (mean)": round(v["cv_f1_macro_mean"], 3),
                 "Test accuracy": round(v["test"]["accuracy"], 3),
                 "Test precision": round(v["test"]["precision_macro"], 3),
                 "Test recall": round(v["test"]["recall_macro"], 3),
                 "Test F1": round(v["test"]["f1_macro"], 3)}
                for name, v in res["models"].items()]
        st.dataframe(rows, width="stretch", hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            show_fig(plot_model_comparison(res, f"{title}: model comparison"))
        with col_r:
            show_fig(plot_confusion_matrix(res["confusion_matrix"], res["labels"],
                                           f"Confusion matrix ({res['best_model']})"))
        with st.expander("Full classification report"):
            st.code(res["classification_report_text"])

# ---------- 4. Visualizations ----------
with tab_viz:
    st.subheader("Data visualizations")
    v1, v2 = st.columns(2)
    with v1:
        show_fig(plot_distribution(df["category"], "Ticket category distribution"))
    with v2:
        show_fig(plot_distribution(df["priority"], "Ticket priority distribution",
                                   colors=PRIORITY_COLORS))
    show_fig(plot_top_words(df["clean_text"]))

# ---------- 5. Try it ----------
with tab_try:
    st.subheader("Try it with your own complaint")
    sample = st.selectbox("Pick an example (optional)", ["— write my own —"] + SAMPLES)
    default_text = "" if sample.startswith("—") else sample
    text = st.text_area("Customer complaint", value=default_text, height=120,
                        placeholder="e.g. My payment was deducted, but my order was not confirmed.",
                        key=f"text_{sample}")

    b1, b2, b3 = st.columns(3)
    want_cat = b1.button("Predict Category", width="stretch")
    want_pri = b2.button("Predict Priority", width="stretch")
    want_both = b3.button("Predict Both", type="primary", width="stretch")

    def render(task_name, result, task_key):
        """Show one prediction with probabilities and an explanation."""
        label, conf = result["label"], result["confidence"]
        if task_key == "priority":
            st.metric(task_name, f"{PRIORITY_ICON.get(label, '')} {label}", f"{conf:.0%} confidence",
                      delta_color="off")
        else:
            st.metric(task_name, label, f"{conf:.0%} confidence", delta_color="off")
        if conf < 0.5:
            st.warning("Low confidence: the model is unsure. A human should review this ticket.")
        st.write("**Class probabilities**")
        for cls, p in list(result["probabilities"].items())[:4]:
            st.progress(min(max(p, 0.0), 1.0), text=f"{cls}: {p:.0%}")
        terms = predictor.top_terms(text, task=task_key, n=5)
        if terms:
            st.caption("Highest-weighted words the model saw (TF-IDF): " +
                       ", ".join(f"{w} ({s:.2f})" for w, s in terms))

    if want_cat or want_pri or want_both:
        try:
            if want_cat or want_both:
                cat = predictor.predict_category(text)
            if want_pri or want_both:
                pri = predictor.predict_priority(text)
            cleaned = (cat if (want_cat or want_both) else pri)["cleaned_text"]

            st.divider()
            left, right = st.columns(2)
            if want_cat or want_both:
                with left:
                    render("Category", cat, "category")
            if want_pri or want_both:
                with right:
                    render("Priority", pri, "priority")

            with st.expander("How was this prediction made?", expanded=True):
                st.markdown(f"""
1. **Original text:** {text}
2. **After cleaning (lowercase, no punctuation, stopwords removed):** `{cleaned}`
3. **TF-IDF** converted these words into numeric features (single words and word pairs).
4. The trained model computed a probability for each class and returned the highest one.
                """)
        except ValueError as err:
            st.error(str(err))
        except Exception as err:  # unexpected problem: show it instead of crashing the app
            st.error(f"Something went wrong while predicting: {err}")
