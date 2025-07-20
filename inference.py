import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_recall_fscore_support
import os

MODEL_PATH = "<YOUR_MODEL_PATH_HERE>"
VECTORIZER_PATH = "<YOUR_VECTORIZER_PATH_HERE>"
METADATA_PATH = "<YOUR_METADATA_PATH_HERE>"
TEST_DATA_PATH = "<YOUR_TEST_DATA_PATH_HERE>"
TEXT_COLUMN = "cleaned_text"
LABEL_COLUMN = "category_id"

print("Loading model, vectorizer, and metadata...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

with open(METADATA_PATH, 'r') as f:
    metadata = json.load(f)

valid_classes = set(map(int, metadata["class_distribution"].keys()))
print(f"Loaded {len(valid_classes)} valid classes from training metadata.")

print("Loading test data...")
df = pd.read_csv(TEST_DATA_PATH)

if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
    raise ValueError(f"CSV must contain columns '{TEXT_COLUMN}' and '{LABEL_COLUMN}'")

original_count = len(df)
df = df[df[LABEL_COLUMN].isin(valid_classes)]
filtered_count = len(df)

if filtered_count < original_count:
    print(f"Removed {original_count - filtered_count} rows with unseen classes.")
else:
    print("All test samples have valid known classes.")

X_raw = df[TEXT_COLUMN].astype(str)
y_true = df[LABEL_COLUMN]

print("Vectorizing...")
X_vec = vectorizer.transform(X_raw)

print("Running inference...")
y_pred = model.predict(X_vec)

accuracy = accuracy_score(y_true, y_pred)
f1_macro = f1_score(y_true, y_pred, average='macro')
f1_weighted = f1_score(y_true, y_pred, average='weighted')
report = classification_report(y_true, y_pred, zero_division=0)

precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)

print(f"Accuracy: {accuracy:.4f}")
print(f"F1-Score (Macro): {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")
print("Classification Report:")
print(report)

print("Per-Class Metrics:")
for i, class_id in enumerate(sorted(np.unique(y_true))):
    print(f"Class {class_id}: P={precision[i]:.3f}, R={recall[i]:.3f}, F1={f1[i]:.3f}, Support={support[i]}")

df['predicted'] = y_pred
df.to_csv("inference_output.csv", index=False)
print("Predictions saved to 'inference_output.csv'")

with open("inference_report.txt", "w") as f:
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"F1-Macro: {f1_macro:.4f}\n")
    f.write(f"F1-Weighted: {f1_weighted:.4f}\n\n")
    f.write(report)

print("Report saved to 'inference_report.txt'")
