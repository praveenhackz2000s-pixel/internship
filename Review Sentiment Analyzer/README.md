# Review Sentiment Analyzer

A full-stack Machine Learning web application that classifies customer reviews into **Negative** (`0`), **Neutral** (`1`), or **Positive** (`2`) sentiment using a trained **TF-IDF + Logistic Regression** pipeline, served via **FastAPI** and an interactive **HTML/CSS/JavaScript** dashboard.

---

## 1. Overview & Problem Statement

Customer reviews contain critical product and service feedback, but manual triage does not scale. This project builds an end-to-end, leakage-free NLP classification system—from dataset inspection and traditional ML experimentation to REST API serving and a responsive SaaS-style web dashboard—for classifying customer reviews into three sentiment categories (`Negative`, `Neutral`, `Positive`).

---

## 2. Key Features

- **Preserved Dataset Splits**: Uses the original `trainFull.csv` (279), `valFull.csv` (93), and `testFull.csv` (94) splits from `sabulaban/reviews_sentiment` with zero cross-split leakage.
- **Leakage-Free ML Pipeline**: Fits `TfidfVectorizer` exclusively on training data, compares **Logistic Regression** vs. **Multinomial Naive Bayes** on validation Macro F1-score, and evaluates the selected model once on the held-out test set.
- **FastAPI Backend**: Loads saved `joblib` artifacts at startup and exposes single-review (`POST /predict`), JSON batch (`POST /predict-batch`), CSV batch upload with downloadable predictions (`POST /predict-batch/csv`), health check (`GET /health`), model metadata (`GET /model-info`), and interactive Swagger UI (`/docs`).
- **Responsive Frontend Dashboard**: Modern UI (`/app/`) with single-review probability bars, drag-and-drop CSV batch processing, multi-review paste, and live model evaluation metrics.

---

## 3. Technology Stack

- **Backend**: Python (`3.14.6`), FastAPI, Uvicorn, Pydantic v2, `python-multipart`
- **Machine Learning & Data**: Scikit-learn, Pandas, NumPy, Joblib
- **Visualization**: Matplotlib, Seaborn
- **Frontend**: HTML5, CSS3, Vanilla ES6+ JavaScript (`fetch` API)
- **Testing**: Pytest, HTTPX (`TestClient`)

---

## 4. Project Architecture

```text
User (Browser / API Client)
   │
   ├── GET  /app/                 ──▶ Static Frontend (HTML/CSS/JS)
   ├── GET  /health               ──▶ Artifact readiness check
   ├── GET  /model-info           ──▶ Validation & Test metrics from JSON
   ├── POST /predict              ──▶ clean_text() ─▶ TF-IDF ─▶ LogisticRegression
   ├── POST /predict-batch        ──▶ Batch JSON inference
   └── POST /predict-batch/csv    ──▶ CSV parse ─▶ Batch inference ─▶ Downloadable CSV
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for component-level details.

---

## 5. Folder Structure

```text
Review Detection/
├── artifacts/
│   ├── best_model.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── dataset_stats.json
│   ├── model_metrics.json
│   ├── test_evaluation.json
│   ├── test_classification_report.txt
│   ├── test_misclassifications.csv
│   └── plots/
│       ├── sentiment_distribution_overall.png
│       ├── sentiment_distribution_by_split.png
│       ├── review_length_distribution.png
│       ├── cm_logistic_regression_val.png
│       ├── cm_multinomial_nb_val.png
│       ├── model_comparison_val.png
│       └── cm_best_model_test.png
├── data/
│   └── raw/
│       ├── trainFull.csv
│       ├── valFull.csv
│       └── testFull.csv
├── docs/
│   ├── ARCHITECTURE.md
│   ├── MODEL_CARD.md
│   └── API_DOCUMENTATION.md
├── frontend/
│   ├── index.html
│   ├── styles.css
│   ├── api.js
│   └── app.js
├── src/
│   ├── config.py
│   ├── data/
│   │   └── loader.py
│   ├── preprocessing/
│   │   └── text_cleaner.py
│   ├── ml/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── final_eval.py
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       └── service.py
├── tests/
│   ├── test_data_and_preprocessing.py
│   ├── test_ml_pipeline.py
│   ├── test_final_evaluation.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

---

## 6. Dataset & Class Distribution

- **Source**: Hugging Face [`sabulaban/reviews_sentiment`](https://huggingface.co/datasets/sabulaban/reviews_sentiment)
- **Columns**: `text` (`str`), `labels` (`int64`)
- **Label Mapping**: `0 = Negative`, `1 = Neutral`, `2 = Positive`
- **Total Reviews**: `466` (`0` missing values, `0` empty reviews, `0` duplicate texts, `0` cross-split text overlap)

| Split | File | Total | Negative (`0`) | Neutral (`1`) | Positive (`2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train** | `trainFull.csv` | `279` | `34` (`12.19%`) | `32` (`11.47%`) | `213` (`76.34%`) |
| **Validation** | `valFull.csv` | `93` | `12` (`12.90%`) | `12` (`12.90%`) | `69` (`74.19%`) |
| **Test** | `testFull.csv` | `94` | `11` (`11.70%`) | `10` (`10.64%`) | `73` (`77.66%`) |
| **Overall** | Combined | `466` | `57` (`12.23%`) | `54` (`11.59%`) | `355` (`76.18%`) |

Because **76.18%** of reviews are Positive, the dataset is strongly imbalanced toward Positive examples.

---

## 7. Data Preprocessing

Implemented in `clean_text()` ([src/preprocessing/text_cleaner.py](src/preprocessing/text_cleaner.py)) and shared identically between training and inference:
- Handles `None` / `NaN` / whitespace-only strings safely (`-> ""`).
- Decodes HTML entities and removes HTML tags.
- Removes URLs (`http://`, `https://`, `www.`).
- Normalizes curly quotes/apostrophes (`’` → `'`, `“`/`”` → `"`).
- Collapses repeated whitespace and lowercases text.
- **Preserves negation words** (`not`, `never`, `no`, `didn't`), punctuation (`!`, `?`, `:)`), and sentiment expressions (no blind stopword removal).

---

## 8. Models Evaluated & Selection Methodology

TF-IDF vectorizers (`unigram_min2_sublinear`, `bigram_min2_sublinear`, `bigram_min1_sublinear`) were fitted **exclusively** on `trainFull.csv` (`279` rows). Two model families were tuned and compared on `valFull.csv` (`93` rows) using **Validation Macro F1-score** as the primary selection metric to account for class imbalance:

1. **TF-IDF + Logistic Regression**: Tuned across `C in {0.5, 1.0, 2.0, 5.0}` and `class_weight in {"balanced", None}`.
2. **TF-IDF + Multinomial Naive Bayes**: Tuned across `alpha in {0.1, 0.25, 0.5, 1.0}`.

### Validation Results (`valFull.csv`, `n = 93`)

| Model | Best Config | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `bigram_min2_sublinear`, `C=1.0`, `class_weight="balanced"` | **0.8387** | **0.6871** | **0.6063** | **0.6365** | **0.8212** |
| **Multinomial Naive Bayes** | `unigram_min2_sublinear`, `alpha=0.1` | 0.7849 | 0.5383 | 0.4674 | 0.4758 | 0.7185 |

**Selected Model**: **Logistic Regression** (`Validation Macro F1 = 0.6365`). Multinomial Naive Bayes failed to recall any Neutral reviews on validation (`0.0000` Neutral F1) due to the `76.34%` Positive training prior, whereas `class_weight="balanced"` enabled Logistic Regression to separate minority classes.

---

## 9. Final Held-Out Test Results (`testFull.csv`, `n = 94`)

Evaluated once on the untouched test split without retraining or tuning:

- **Accuracy**: `0.8617` (`81 / 94`)
- **Macro Precision**: `0.7892`
- **Macro Recall**: `0.6076`
- **Macro F1-score**: `0.6622`
- **Weighted F1-score**: `0.8383`

| Sentiment | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negative (`0`)** | `1.0000` | `0.6364` | `0.7778` | `11` |
| **Neutral (`1`)** | `0.5000` | `0.2000` | `0.2857` | `10` |
| **Positive (`2`)** | `0.8675` | `0.9863` | `0.9231` | `73` |

### Test Confusion Matrix (`[Negative, Neutral, Positive]`)

```text
True \ Pred   Negative   Neutral   Positive
Negative          7         1         3
Neutral           0         2         8
Positive          0         1        72
```

- All `7` predicted Negative reviews were truly Negative (`100%` precision), with `4` Negative reviews missed (`3` Positive, `1` Neutral).
- `8` of `10` Neutral reviews were predicted as Positive because mixed reviews contain positive phrases alongside complaints (e.g., *"location is good ... buffet is poor"*).
- `72` of `73` Positive reviews were correctly identified (`98.63%` recall).

---

## 10. API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Application status, name, version, `/docs` URL |
| `GET` | `/health` | Artifact readiness (`200` healthy, `503` if artifacts missing) |
| `POST` | `/predict` | Single review prediction with class probabilities |
| `POST` | `/predict-batch` | JSON batch prediction (`{"reviews": [...]}`) |
| `POST` | `/predict-batch/csv` | Multipart CSV upload (`text` column) returning downloadable CSV |
| `GET` | `/model-info` | Model metadata, validation metrics, and test metrics |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/app/` | Web dashboard UI |

### Example `POST /predict` Request & Response

Request:
```json
{
  "review": "The product arrived quickly and works amazingly well!"
}
```

Response (`200 OK`):
```json
{
  "review": "The product arrived quickly and works amazingly well!",
  "sentiment": "Positive",
  "sentiment_id": 2,
  "confidence": 0.513472,
  "probabilities": {
    "negative": 0.220556,
    "neutral": 0.265972,
    "positive": 0.513472
  }
}
```
See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) for full schemas, error codes, and CSV examples.

---

## 11. Frontend Features

Served at `http://127.0.0.1:8000/app/`:
- **Single-Review Analysis**: Textarea with `0 / 10,000` character counter, sample buttons, loading spinner, color-coded sentiment badge (`😊 Positive` green, `😠 Negative` red, `😐 Neutral` orange), confidence estimate disclaimer, and horizontal probability bars.
- **Batch Analysis**: Drag-and-drop CSV upload (`text` column required) with summary cards, sentiment distribution bar, preview table, downloadable CSV results, and a Multi-Review Paste tab.
- **Model Performance**: Live metrics, per-class test table, and test confusion matrix loaded from `GET /model-info`.

---

## 12. Installation & Running

1. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. (Optional) Re-run dataset inspection, training, or evaluation:
   ```powershell
   .\.venv\Scripts\python.exe -m src.data.loader
   .\.venv\Scripts\python.exe -m src.ml.train
   .\.venv\Scripts\python.exe -m src.ml.final_eval
   ```
3. Start the FastAPI server:
   ```powershell
   .\.venv\Scripts\uvicorn.exe src.api.main:app --reload
   ```
4. Open in your browser:
   - **Web Dashboard**: `http://127.0.0.1:8000/app/`
   - **Swagger API Docs**: `http://127.0.0.1:8000/docs`

---

## 13. Testing

Run the full test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 14. Known Limitations & Future Improvements

- **Small & Imbalanced Dataset**: Only `466` total reviews (`57` Negative, `54` Neutral, `355` Positive) limit minority-class recall—especially **Neutral** (`0.2000` test recall, `0.2857` test F1).
- **Mixed Sentiment & Contrastive Discourse**: Bag-of-ngrams TF-IDF struggles with reviews that combine praise and complaints (*"helpful staff ... however AC is dirty"*).
- **Domain Shift**: Trained on hotel reviews; general e-commerce or software reviews may have lower confidence.
- **Future Improvements**: Collect more balanced Neutral/Negative training samples, experiment with character n-grams or transformer embeddings (e.g., fine-tuned DeBERTa/RoBERTa), and add probability calibration.
