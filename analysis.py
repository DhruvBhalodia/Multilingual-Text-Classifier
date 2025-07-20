import pandas as pd
import numpy as np
import joblib
import unicodedata
import re
from sklearn.metrics import accuracy_score

MODEL_PATH = "./models/ensemble_stack_model3.pkl"
VECTORIZER_PATH = "./models/ensemble_stack_vectorizer3.pkl"
DATA_PATH = "<YOUR_DATA_PATH_HERE>"
THRESHOLDS = [0.6, 0.7, 0.8]

print("Loading model and vectorizer...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

GUJARATI_RANGE = r'\u0A80-\u0AFF'
HINDI_RANGE = r'\u0900-\u097F'
ENGLISH_RANGE = r'A-Za-z'
ALLOWED_REGEX = f"[{GUJARATI_RANGE}{HINDI_RANGE}{ENGLISH_RANGE}0-9 ]"

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = ''.join(re.findall(ALLOWED_REGEX, text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

print("Loading raw post data...")
df = pd.read_csv(DATA_PATH)
df = df[df["title"].notna() & df["details"].notna()]
df["combined_text"] = df["title"].astype(str) + " " + df["details"].astype(str)
df = df[df["combined_text"].str.strip() != ""]

if "categoryId" not in df.columns:
    raise ValueError("'categoryId' column not found in the data.")

X_raw = df["combined_text"].apply(clean_text).tolist()
y_true = df["categoryId"].tolist()

print(f"Loaded {len(X_raw)} samples after cleaning")

print("Vectorizing...")
X_vec = vectorizer.transform(X_raw)

print("Predicting...")
y_pred = model.predict(X_vec)

if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(X_vec)
    confidences = y_proba.max(axis=1)
else:
    raise RuntimeError("Model does not support predict_proba.")

print("Threshold Confidence Evaluation:")
accuracy = accuracy_score(y_true, y_pred)
print(f"Overall Accuracy: {accuracy:.4f}")

for t in THRESHOLDS:
    confident_mask = confidences >= t
    confident_preds = np.sum(confident_mask)
    confident_and_wrong = np.sum((y_pred != y_true) & confident_mask)

    print(f"Threshold >= {t:.1f}")
    print(f"Confident predictions: {confident_preds}")
    print(f"Confident but WRONG: {confident_and_wrong}")
    if confident_preds > 0:
        wrong_percent = 100 * confident_and_wrong / confident_preds
        print(f"Wrong among confident: {wrong_percent:.2f}%")
    else:
        print("No confident predictions at this threshold.")

print("Finished evaluation.")
