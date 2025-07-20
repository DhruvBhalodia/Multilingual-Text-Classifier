# Multilingual-Text-Classifier

## When to Use This Model
This model is ideal for automatically classifying text posts into different sections or categories based on their content. It works best when:
- You have posts or messages that need to be sorted into multiple sections (e.g., forum sections, product categories, etc.).
- You want to classify text based on similar keywords or topics (e.g., buy/sell, product types, etc.).
- You need a robust solution for classifying agricultural or marketplace posts, such as buy and sell farming products.

## How It Works
The core logic is implemented in `ensemble.py`:
- **Data Preparation:** Reads your CSV data, cleans and combines text fields, and filters out rare classes.
- **Feature Extraction:** Uses TF-IDF vectorization (with n-grams) to convert text into numerical features.
- **Model Training:** Trains an ensemble stacking classifier (combining Logistic Regression and SVM) for robust multi-class classification.
- **Evaluation:** Provides accuracy, F1 scores, and per-class metrics.
- **Model Saving:** Saves the trained model, vectorizer, and metadata for later use.

## Inference
To classify new data, use `inference.py`:
- Loads your trained model, vectorizer, and metadata.
- Reads your test data (CSV), vectorizes the text, and predicts categories.
- Outputs predictions and evaluation metrics, and saves results to CSV and TXT files.

## Folder Structure
```
Misclassification Model/
├── analysis.py
├── api.py
├── ensemble.py
├── inference.py
├── requirements.txt
├── README.md
├── data/
│   └── processed/   # (empty, add your own processed data if needed)
├── models/
│   ├── ensemble_stack_model3.pkl
│   ├── ensemble_stack_vectorizer3.pkl
│   └── ensemble_stack_model3_metadata.json
```

## How to Download and Run
1. **Clone the repository:**
   ```bash
   git clone <this-repo-url>
   cd Misclassification\ Model
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Prepare your data:**
   - Place your training and test data in CSV format.
   - Update the data paths in the scripts (look for `<YOUR_DATA_PATH_HERE>` and similar placeholders).
4. **Train the model:**
   - Edit and run `ensemble.py` with your data paths.
   - The model and vectorizer will be saved in the `models/` directory.
5. **Run inference:**
   - Edit and run `inference.py` with your test data and trained model paths.
   - Results will be saved as `inference_output.csv` and `inference_report.txt`.
6. **(Optional) Run the API:**
   - Edit `api.py` to point to your trained model and vectorizer.
   - Start the API:
     ```bash
     uvicorn api:app --reload
     ```
   - Use the `/predict-class` endpoint to classify text via HTTP requests.

## Notes
- All data/model paths must be updated to your own files.
- No data files are included; you must provide your own.
- All company-specific and sensitive information has been removed.
- The main logic is in `ensemble.py` (training) and `inference.py` (prediction).

## Pre-trained Model for Buy/Sell Farming Products
A pre-trained model for classifying buy and sell farming product posts is available for purchase. This model achieved **90.85% accuracy** and is capable of classifying highly imbalanced data with **45+ classes**. [Get the pre-trained model here.](https://drive.google.com/file/d/11E4SZHDEKsTB2SbRnzzN3xMl5S4rg1D4/view?usp=sharing)

## License
MIT
