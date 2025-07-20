import pandas as pd
import numpy as np
import os
import json
import gc
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import psutil

TEXT_COLUMN = "combined_text"
LABEL_COLUMN = "categoryId"
DATA_PATH = "<YOUR_DATA_PATH_HERE>"
MODEL_PATH = "<YOUR_MODEL_PATH_HERE>"
VECTORIZER_PATH = "<YOUR_VECTORIZER_PATH_HERE>"
USE_NGRAMS = True
USE_CUSTOM_WEIGHTS = True

def print_memory_usage():
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Memory usage: {memory_mb:.1f} MB")

print("Loading data...")
print_memory_usage()

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} samples")
print_memory_usage()

print("Analyzing class distribution...")
class_counts = df[LABEL_COLUMN].value_counts().sort_index()
valid_classes = class_counts[class_counts >= 50].index
df = df[df[LABEL_COLUMN].isin(valid_classes)]
class_counts = df[LABEL_COLUMN].value_counts().sort_index()
print("Class distribution:")
for class_id, count in class_counts.items():
    percentage = (count / len(df)) * 100
    print(f"Class {class_id}: {count} samples ({percentage:.2f}%)")

print("Creating stratified train-validation split...")
X_train, X_val, y_train, y_val = train_test_split(
    df[TEXT_COLUMN], df[LABEL_COLUMN],
    test_size=0.2, random_state=42, stratify=df[LABEL_COLUMN]
)

del df
gc.collect()
print_memory_usage()

print("Creating TF-IDF vectors...")
vectorizer = TfidfVectorizer(
    analyzer='word',
    token_pattern=r'\b\w+\b',
    ngram_range=(1, 2) if USE_NGRAMS else (1, 1),
    max_features=350000, 
    min_df=2, 
    max_df=0.95, 
    sublinear_tf=True,
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

print(f"TF-IDF matrix shape: {X_train_vec.shape}")
print_memory_usage()
del X_train, X_val
gc.collect()

class_weight_dict = 'balanced'

print("Defining base models...")
base_models = [
    ('lr', LogisticRegression(
        max_iter=2000, 
        solver='liblinear', 
        class_weight=class_weight_dict, 
        C=1.0, 
        penalty='l2'
    )),
    ('svm', LinearSVC(
        class_weight=class_weight_dict,
        max_iter=2000  
    ))
]

print("Creating Memory-Efficient Stacking Classifier...")
meta_model = LogisticRegression(max_iter=1000)
stack_model = StackingClassifier(
    estimators=base_models, 
    final_estimator=meta_model, 
    cv=5, 
    n_jobs=1 
)

print("Training ensemble model...")
print_memory_usage()

stack_model.fit(X_train_vec, y_train)
print("Model training completed successfully!")
gc.collect()
print_memory_usage()

print("Performing cross-validation...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  
cv_scores = cross_val_score(stack_model, X_train_vec, y_train, 
                           cv=skf, scoring='f1_weighted', n_jobs=1)
print(f"CV F1-weighted scores: {cv_scores}")
print(f"Mean CV F1-weighted: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
gc.collect()

print("Evaluating on validation set...")
y_pred = stack_model.predict(X_val_vec)
acc = accuracy_score(y_val, y_pred)
f1_macro = f1_score(y_val, y_pred, average='macro')
f1_weighted = f1_score(y_val, y_pred, average='weighted')

print(f"Accuracy: {acc:.4f}")
print(f"F1-Score (Macro): {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")

print("Classification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

precision, recall, f1, support = precision_recall_fscore_support(y_val, y_pred, average=None)
print("Per-class metrics:")
for i, class_id in enumerate(sorted(np.unique(y_val))):
    print(f"Class {class_id}: P={precision[i]:.3f}, R={recall[i]:.3f}, F1={f1[i]:.3f}, Support={support[i]}")

print("Saving model and vectorizer...")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
dump(stack_model, MODEL_PATH)
dump(vectorizer, VECTORIZER_PATH)

metadata = {
    'class_distribution': class_counts.to_dict(),
    'accuracy': acc,
    'f1_macro': f1_macro,
    'f1_weighted': f1_weighted,
    'cv_f1_mean': cv_scores.mean(),
    'cv_f1_std': cv_scores.std(),
    'feature_count': X_train_vec.shape[1],
    'use_ngrams': USE_NGRAMS,
    'memory_optimized': True
}

metadata_path = MODEL_PATH.replace('.pkl', '_metadata.json')
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print("Memory-optimized ensemble model saved successfully!")
print_memory_usage()