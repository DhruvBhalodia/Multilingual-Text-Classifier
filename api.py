from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import unicodedata
import re
import os

MODEL_PATH = "<YOUR_MODEL_PATH_HERE>"
VECTORIZER_PATH = "<YOUR_VECTORIZER_PATH_HERE>"

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model/vectorizer: {e}")

app = FastAPI(title="Text Classification API", version="1.0")

class TextInput(BaseModel):
    text: str

GUJARATI_RANGE = r'\u0A80-\u0AFF'
HINDI_RANGE = r'\u0900-\u097F'
ENGLISH_RANGE = r'A-Za-z'

ALLOWED_REGEX = f"[{GUJARATI_RANGE}{HINDI_RANGE}{ENGLISH_RANGE}0-9 ]"

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = ''.join(re.findall(ALLOWED_REGEX, text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

@app.post("/predict-class")
def predict_text(data: TextInput):
    try:
        cleaned_text = clean_text(data.text)
        features = vectorizer.transform([cleaned_text])
        predicted_class = model.predict(features)[0]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = max(proba)
        else:
            confidence = None 
        return {
            "input_text": data.text,
            "predicted_class": int(predicted_class),
            "confidence": round(confidence, 4) if confidence is not None else "Not supported"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
