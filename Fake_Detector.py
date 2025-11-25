
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# -----------------------------
# Helper functions
# -----------------------------

MODEL_FILE = "model.pkl"
VECT_FILE = "vectorizer.pkl"


def clean_text_series(srs: pd.Series) -> pd.Series:
    """Basic cleaning: lowercasing, stripping. You can extend this as needed."""
    return srs.fillna("").astype(str).str.strip().str.lower()


def ensure_label_numeric(labels: pd.Series):
    """Map string labels to numeric if necessary. Return (y, mapping_dict)"""
    if labels.dtype == object or labels.dtype.name == 'category':
        unique = labels.unique()
        # common label names mapping
        mapping = {}
        if set([u.lower() for u in unique]) >= set(["fake", "real"]):
            for u in unique:
                mapping[u] = 1 if str(u).lower() == 'real' else 0
        else:
            # fallback map: first unique->0, second->1
            mapping = {u: i for i, u in enumerate(sorted(unique))}
        y = labels.map(mapping)
        return y.astype(int), mapping
    else:
        return labels.astype(int), None


def train_and_evaluate(df: pd.DataFrame, text_col='text', label_col='label', test_size=0.2, random_state=42):
    df = df.copy()
    df[text_col] = clean_text_series(df[text_col])
    y, mapping = ensure_label_numeric(df[label_col])
    X_text = df[text_col].values

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y))>1 else None
    )

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'report': classification_report(y_test, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'mapping': mapping
    }

    return model, vectorizer, metrics


def predict_single(headline: str, vectorizer: TfidfVectorizer, model, mapping=None):
    txt = clean_text_series(pd.Series([headline]))[0]
    X = vectorizer.transform([txt])
    pred = model.predict(X)[0]
    proba = None
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)[0]
        # For binary, proba[1] corresponds to label 1
    # reverse mapping
    if mapping:
        inv_map = {v: k for k, v in mapping.items()}
        label_name = inv_map.get(pred, str(pred))
    else:
        label_name = str(pred)
    return label_name, proba


def batch_predict(df: pd.DataFrame, text_col: str, vectorizer: TfidfVectorizer, model, mapping=None):
    df = df.copy()
    df[text_col] = clean_text_series(df[text_col])
    X = vectorizer.transform(df[text_col].values)
    preds = model.predict(X)
    probas = model.predict_proba(X) if hasattr(model, 'predict_proba') else None

    if mapping:
        inv_map = {v: k for k, v in mapping.items()}
        df['predicted_label'] = [inv_map.get(p, p) for p in preds]
    else:
        df['predicted_label'] = preds

    if probas is not None:
        # add probability of the predicted class
        pred_proba = [probas[i, preds[i]] for i in range(len(preds))]
        df['predicted_confidence'] = pred_proba

    return df

# -----------------------------
# Streamlit app
# -----------------------------

st.set_page_config(page_title="Fake News Detector", layout='wide')
st.title("📰 Fake News Detector — Streamlit")
st.markdown(
    "Upload a labeled dataset to train a model, or load an existing model. Then test single headlines or upload a CSV for batch checks."
)

# Sidebar: Model management
st.sidebar.header("Model / Data")
uploaded_dataset = st.sidebar.file_uploader("Upload labeled dataset (CSV) with columns 'text' and 'label'", type=['csv'])
use_pretrained = st.sidebar.checkbox("Use pretrained model if available", value=True)

# try to load model if present
model = None
vectorizer = None
mapping = None

if use_pretrained and os.path.exists(MODEL_FILE) and os.path.exists(VECT_FILE):
    try:
        model = joblib.load(MODEL_FILE)
        vectorizer = joblib.load(VECT_FILE)
        st.sidebar.success("Loaded pretrained model & vectorizer from disk.")
    except Exception as e:
        st.sidebar.error(f"Failed to load pretrained files: {e}")

# Training UI
if uploaded_dataset is not None:
    try:
        df = pd.read_csv(uploaded_dataset)
    except Exception:
        uploaded_dataset.seek(0)
        df = pd.read_csv(io.StringIO(uploaded_dataset.getvalue().decode('utf-8')))

    st.sidebar.write(f"Dataset preview ({len(df)} rows):")
    st.sidebar.dataframe(df.head())

    text_col = st.sidebar.text_input("Text column name", value='text')
    label_col = st.sidebar.text_input("Label column name", value='label')
    test_size = st.sidebar.slider("Test set fraction", 0.05, 0.5, 0.2)

    if st.sidebar.button("Train model on uploaded dataset"):
        if text_col not in df.columns or label_col not in df.columns:
            st.sidebar.error("Please choose correct column names present in the uploaded CSV.")
        else:
            with st.spinner("Training model..."):
                model, vectorizer, metrics = train_and_evaluate(df, text_col=text_col, label_col=label_col, test_size=test_size)
                mapping = metrics.get('mapping')
                # save files
                joblib.dump(model, MODEL_FILE)
                joblib.dump(vectorizer, VECT_FILE)

            st.success(f"Training complete — accuracy on test set: {metrics['accuracy']:.4f}")
            st.subheader("Classification report")
            report_df = pd.DataFrame(metrics['report']).transpose()
            st.dataframe(report_df)

            st.subheader("Confusion matrix")
            cm = metrics['confusion_matrix']
            fig, ax = plt.subplots()
            ax.imshow(cm, interpolation='nearest')
            ax.set_title('Confusion matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, cm[i, j], ha='center', va='center')
            st.pyplot(fig)

# If we still don't have a model, offer to train on a sample dataset
if model is None or vectorizer is None:
    st.warning("No model loaded. Upload a labeled dataset on the left and train, or disable 'Use pretrained model'.")

# Main area: single headline prediction
st.header("Single Headline Prediction")
headline = st.text_area("Enter a news headline to check", height=100)
if st.button("Predict headline"):
    if model is None or vectorizer is None:
        st.error("No model available — please train a model or enable/put pretrained model files in the app directory.")
    else:
        label_name, proba = predict_single(headline, vectorizer, model, mapping)
        st.markdown(f"*Prediction:* {label_name}")
        if proba is not None:
            # if binary, show prob of label==1 and label==0 as well
            if proba.shape[0] >= 2:
                probs_text = ', '.join([f"class {i}: {p:.3f}" for i, p in enumerate(proba)])
                st.markdown(f"*Class probabilities:* {probs_text}")

# Batch CSV predictions
st.header("Batch predictions (CSV)")
batch_file = st.file_uploader("Upload CSV for batch prediction (must include a text column)", type=['csv'], key='batch')
if batch_file is not None:
    try:
        batch_df = pd.read_csv(batch_file)
    except Exception:
        batch_file.seek(0)
        batch_df = pd.read_csv(io.StringIO(batch_file.getvalue().decode('utf-8')))

    st.write("Preview:")
    st.dataframe(batch_df.head())
    text_col_batch = st.text_input("Text column name in batch file", value='text', key='batch_text_col')
    if st.button("Run batch predictions"):
        if model is None or vectorizer is None:
            st.error("No model available — please train a model first or load pretrained files.")
        elif text_col_batch not in batch_df.columns:
            st.error("Text column not found in uploaded CSV — check column name.")
        else:
            result_df = batch_predict(batch_df, text_col_batch, vectorizer, model, mapping)
            st.write("Results preview:")
            st.dataframe(result_df.head())

            # provide download
            csv_bytes = result_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download results CSV", data=csv_bytes, file_name='batch_predictions.csv', mime='text/csv')

# Show saved model status
st.sidebar.header("Saved model files")
if os.path.exists(MODEL_FILE) and os.path.exists(VECT_FILE):
    st.sidebar.success("model.pkl and vectorizer.pkl exist in the app directory.")
else:
    st.sidebar.info("No saved model files found in current directory.")

st.sidebar.markdown("---")
