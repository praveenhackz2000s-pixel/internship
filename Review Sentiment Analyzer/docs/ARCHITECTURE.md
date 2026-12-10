# System Architecture

## 1. Architectural Overview

The Review Sentiment Analysis application follows a modular, layered architecture separating data ingestion, stateless text preprocessing, ML training/evaluation, artifact persistence, REST API serving, and the browser dashboard.

```text
┌───────────────────────────────────────────────────────────────────────┐
│                         Frontend (frontend/)                          │
│  index.html  │  styles.css  │  api.js (fetch client)  │  app.js (UI)  │
└─────────────────────────────────┬─────────────────────────────────────┘
                                  │ HTTP / JSON / Multipart CSV
                                  ▼
┌───────────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend (src/api/)                       │
│  main.py (routes, lifespan, CORS, /app static mount)                  │
│  schemas.py (Pydantic v2 validation)                                  │
│  service.py (SentimentService: artifact loading & inference)          │
└──────────┬───────────────────────────────────────────┬────────────────┘
           │ clean_text()                              │ joblib.load()
           ▼                                           ▼
┌────────────────────────────┐         ┌────────────────────────────────┐
│ Preprocessing              │         │ Artifacts (artifacts/)         │
│ src/preprocessing/         │         │ - best_model.joblib            │
│   text_cleaner.py          │         │ - tfidf_vectorizer.joblib      │
└────────────────────────────┘         │ - model_metrics.json           │
           ▲                           │ - test_evaluation.json         │
           │ shared cleaning           └────────────────────────────────┘
┌──────────┴────────────────────────────────────────────────────────────┐
│                   Offline ML Pipeline (src/data/, src/ml/)            │
│  loader.py (raw CSVs) ─▶ train.py (fit on train, select on val)       │
│  evaluate.py (metrics & plots) ─▶ final_eval.py (single test run)     │
└───────────────────────────────────────────────────────────────────────┘
```

## 2. Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| [src/config.py](file:///c:/vs%20code%20files/Review%20Detection/src/config.py) | Centralized paths, Hugging Face split filenames, label mappings (`0=Negative`, `1=Neutral`, `2=Positive`), and `RANDOM_SEED = 42`. |
| [src/data/loader.py](file:///c:/vs%20code%20files/Review%20Detection/src/data/loader.py) | Downloads/caches untouched original CSVs in `data/raw/`, validates schemas/dtypes/labels, computes EDA stats (`artifacts/dataset_stats.json`), and saves EDA plots. |
| [src/preprocessing/text_cleaner.py](file:///c:/vs%20code%20files/Review%20Detection/src/preprocessing/text_cleaner.py) | Stateless `clean_text()` and `preprocess_dataframe()` used identically during training, evaluation, and API inference. |
| [src/ml/train.py](file:///c:/vs%20code%20files/Review%20Detection/src/ml/train.py) | Fits `TfidfVectorizer` exclusively on `trainFull.csv`, compares Logistic Regression and Multinomial Naive Bayes on `valFull.csv`, selects best model by validation Macro F1, and saves `joblib` + JSON artifacts. |
| [src/ml/evaluate.py](file:///c:/vs%20code%20files/Review%20Detection/src/ml/evaluate.py) | Computes Accuracy, Macro/Weighted/Per-class metrics, confusion matrices, and Matplotlib/Seaborn plots. |
| [src/ml/final_eval.py](file:///c:/vs%20code%20files/Review%20Detection/src/ml/final_eval.py) | Runs one-time held-out evaluation on `testFull.csv` and records misclassifications. |
| [src/api/service.py](file:///c:/vs%20code%20files/Review%20Detection/src/api/service.py) | Loads artifacts once at startup (`lifespan`), executes `predict_single`, `predict_batch`, and `predict_csv`, and surfaces `ModelNotLoadedError` (`503`) if artifacts are missing. |
| [src/api/schemas.py](file:///c:/vs%20code%20files/Review%20Detection/src/api/schemas.py) | Enforces input validation (non-empty strings, max 10,000 chars, max 1,000 batch items). |
| [src/api/main.py](file:///c:/vs%20code%20files/Review%20Detection/src/api/main.py) | Defines REST endpoints, Swagger `/docs`, CORS middleware, and mounts `frontend/` at `/app`. |

## 3. Data Leakage Prevention

- Original splits (`trainFull.csv`, `valFull.csv`, `testFull.csv`) are preserved with `0` cross-split text overlap.
- `TfidfVectorizer` is fitted **only** on `trainFull.csv`.
- Hyperparameter tuning and model selection use **only** `valFull.csv`.
- `testFull.csv` was evaluated only after model selection was finalized.
