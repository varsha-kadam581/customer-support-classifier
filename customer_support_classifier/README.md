# AI-Powered Customer Support Ticket Classification and Priority Prediction System

A complete, beginner-friendly machine learning project that reads a customer complaint and predicts
**(1) its category** and **(2) its priority (Low / Medium / High)**, with a Streamlit dashboard.

> **Data notice:** the dataset is **synthetic**. It is generated from hand-written sentence templates
> by `src/generate_dataset.py`. It is *not* real customer data, so the scores below are optimistic
> compared with what you would see on real tickets.

---

## 1. Problem statement

Support teams receive large volumes of messages. Sorting them by hand is slow and urgent problems
(for example, money deducted but order not confirmed) can sit in the queue. This project automates
the first triage step: route each ticket to the right topic and flag how urgent it is.

## 2. Objectives

1. Predict the **category** of a complaint.
2. Predict the **priority** (Low, Medium, High).
3. Clean text with basic NLP.
4. Compare several classification algorithms fairly.
5. Visualise the data and the results.
6. Let a user type a new complaint and get a prediction from the **trained models** (nothing hardcoded).

## 3. Technologies

Python, NumPy, Pandas, Matplotlib, scikit-learn (TF-IDF, Multinomial Naive Bayes, Logistic Regression,
Random Forest), Joblib, Streamlit.

## 4. Project structure

```
customer_support_classifier/
├── data/
│   └── tickets.csv              # synthetic dataset (created by generate_dataset.py)
├── models/
│   ├── category_model.joblib    # trained category pipeline (TF-IDF + classifier)
│   ├── priority_model.joblib    # trained priority pipeline
│   └── metrics.json             # all evaluation results, read by the app
├── notebooks/
│   └── exploration.ipynb        # optional: step-by-step exploration
├── reports/                     # PNG charts saved by train.py
├── src/
│   ├── generate_dataset.py      # builds the synthetic dataset
│   ├── preprocessing.py         # loading, cleaning, NLP preprocessing
│   ├── train.py                 # trains, compares, evaluates, saves models
│   ├── predict.py               # loads models and predicts for new text
│   └── visualize.py             # all Matplotlib charts
├── app.py                       # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 5. Dataset details

`data/tickets.csv`: 3,000 generated rows; **2,608 remain after cleaning** (15 rows with missing values
and 377 duplicate tickets were removed).

| Column | Meaning |
|---|---|
| `ticket_id` | Unique ticket number |
| `text` | Customer complaint (raw; randomly upper-cased/punctuated so cleaning is needed) |
| `category` | Payment Issue, Delivery Delay, Refund Request, Account Problem, Product Defect, Technical Bug, General Inquiry |
| `priority` | Low, Medium, High |
| `source` | Always `synthetic` |

How the synthetic labels were made (so the limits are clear):

* Each category has 10 hand-written core sentences, each with a severity of 0, 1 or 2.
* Urgent wording ("please fix immediately") adds +1; casual wording ("no rush") subtracts 1.
  Priority = severity + wording, clipped to Low / Medium / High.
* About 20% of tickets also mention a second, unrelated topic (the label stays the main issue).
* About 5% of priority labels are randomly flipped to mimic human labelling noise.
* Categories are imbalanced on purpose (Payment Issue is the most common, General Inquiry the rarest).

To use a real dataset instead, replace `data/tickets.csv` with a CSV that has `text`, `category`
and `priority` columns and re-run `python src/train.py`.

## 6. Machine learning workflow

1. **Load** the CSV with Pandas.
2. **Clean the table:** drop rows with missing text or labels; remove duplicate tickets.
3. **Clean the text:** lowercase → remove punctuation/digits → tokenize → remove stopwords
   (negations such as *not*, *no*, *cannot* are kept because they change meaning).
4. **Split** once into 80% train / 20% test (stratified, fixed random seed).
5. **TF-IDF** (single words and word pairs) is fitted **inside a scikit-learn Pipeline on the
   training data only**, which prevents data leakage.
6. **Train** three classifiers for each task and compare them with 5-fold cross-validation.
7. **Select** the best model by cross-validated macro-F1 (not by test score).
8. **Evaluate** the chosen model once on the untouched test set.
9. **Save** the pipelines with Joblib; the Streamlit app loads them.

Duplicates are removed *before* splitting so the same ticket cannot appear in both train and test.

## 7. Algorithms

* **Multinomial Naive Bayes:** fast baseline for word counts / TF-IDF; assumes words are independent.
* **Logistic Regression:** linear model that gives calibrated probabilities; strong with TF-IDF text.
* **Random Forest (comparison):** many decision trees voting; can capture word interactions.

## 8. Model evaluation

Metrics are on the held-out test set (522 tickets). Precision, recall and F1 are **macro-averaged**
(every class counts equally), which is more honest than accuracy alone when classes are imbalanced.

**Category prediction (7 classes)**

| Model | CV F1 (train) | Test accuracy | Test F1 (macro) |
|---|---|---|---|
| **Naive Bayes (selected)** | 0.902 | 0.900 | 0.892 |
| Logistic Regression | 0.901 | 0.895 | 0.888 |
| Random Forest | 0.886 | 0.879 | 0.870 |

**Priority prediction (3 classes)**

| Model | CV F1 (train) | Test accuracy | Test F1 (macro) |
|---|---|---|---|
| Naive Bayes | 0.658 | 0.724 | 0.728 |
| **Logistic Regression (selected)** | 0.749 | 0.797 | 0.798 |
| Random Forest | 0.747 | 0.820 | 0.819 |

Notes:
* Logistic Regression and Random Forest are very close on priority. Logistic Regression was selected
  because it had the higher cross-validation score; picking Random Forest because its single test
  score is higher would mean choosing the model using the test set.
* Priority is harder than category because it depends on severity and tone, and 5% of labels are noise.
* Exact numbers can change slightly if you change the seed or regenerate the data.

Charts (confusion matrices, model comparison, distributions, top words) are in `reports/` and in the app.

## 9. Installation

Requires Python 3.10 or newer.

```bash
cd customer_support_classifier
python -m venv venv
# Windows:  venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## 10. How to run

```bash
python src/generate_dataset.py   # 1. create data/tickets.csv
python src/train.py              # 2. train, evaluate, save models + charts
streamlit run app.py             # 3. open the dashboard (http://localhost:8501)
```

Command-line prediction without the UI:

```bash
python src/predict.py "My payment was deducted, but my order was not confirmed."
```

The dataset, models and charts are already included, so you can run step 3 immediately.

## 11. Example predictions

| Complaint | Category | Priority |
|---|---|---|
| My payment was deducted, but my order was not confirmed. | Payment Issue | High |
| The app crashes on checkout, please fix immediately | Technical Bug | High |
| What are your support hours, no rush | General Inquiry | Low |

## 12. Limitations

* **Synthetic, template-based data:** real customers write far more varied text, so real-world
  accuracy would be lower. The model only knows vocabulary seen in the templates.
* Priority labels come from a simple rule plus noise, not from real business decisions.
* TF-IDF ignores word order and deeper meaning (sarcasm, context).
* Unseen words are ignored; very short or off-topic text gives low-confidence predictions.
* No language other than English; no multi-label support (a ticket can have only one category).

## 13. Future improvements

* Train on a real public ticket dataset (for example from Kaggle) and re-evaluate.
* Hyper-parameter tuning with `GridSearchCV`.
* Better text features: lemmatization, character n-grams, or sentence embeddings.
* Class-imbalance handling such as SMOTE, and probability calibration.
* Multi-label classification, sentiment as an extra feature, and a human-in-the-loop review queue
  for low-confidence predictions.
* Deploy on Streamlit Community Cloud or behind a FastAPI service; add automated tests.
