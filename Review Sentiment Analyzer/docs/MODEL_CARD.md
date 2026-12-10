# Model Card: Customer Review Sentiment Classifier

## 1. Model Details

- **Model Type**: `scikit-learn` `LogisticRegression` (`C=1.0`, `class_weight="balanced"`, `max_iter=1000`, `random_state=42`)
- **Feature Extractor**: `TfidfVectorizer` (`ngram_range=(1, 2)`, `max_features=3000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`), vocabulary size `2,382`
- **Task**: 3-class customer review sentiment classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`)
- **Artifacts**: `artifacts/best_model.joblib`, `artifacts/tfidf_vectorizer.joblib`

## 2. Dataset & Class Distribution

- **Dataset**: Hugging Face `sabulaban/reviews_sentiment` (`466` total hotel-domain customer reviews)
- **Missing / Duplicates**: `0` missing values, `0` empty reviews, `0` duplicates, `0` cross-split text overlap

| Split | Rows | Negative (`0`) | Neutral (`1`) | Positive (`2`) |
| :--- | :---: | :---: | :---: | :---: |
| Train (`trainFull.csv`) | `279` | `34` (`12.19%`) | `32` (`11.47%`) | `213` (`76.34%`) |
| Validation (`valFull.csv`) | `93` | `12` (`12.90%`) | `12` (`12.90%`) | `69` (`74.19%`) |
| Test (`testFull.csv`) | `94` | `11` (`11.70%`) | `10` (`10.64%`) | `73` (`77.66%`) |

## 3. Training & Selection Process

- Both **Logistic Regression** and **Multinomial Naive Bayes** were trained strictly on `trainFull.csv` using identical `clean_text()` preprocessing.
- Models were compared on `valFull.csv` using **Macro F1-score** as the primary selection criterion so minority classes (`Negative` and `Neutral`) carry equal weight to `Positive`.
- **Logistic Regression** (`0.6365` validation Macro F1) outperformed **Multinomial Naive Bayes** (`0.4758` validation Macro F1, which scored `0.0000` F1 on `Neutral`).

## 4. Evaluation Metrics

### Validation (`n = 93`) vs. Held-Out Test (`n = 94`)

| Metric | Validation | Held-Out Test |
| :--- | :---: | :---: |
| Accuracy | `0.8387` | `0.8617` |
| Macro Precision | `0.6871` | `0.7892` |
| Macro Recall | `0.6063` | `0.6076` |
| **Macro F1-score** | `0.6365` | `0.6622` |
| Weighted F1-score | `0.8212` | `0.8383` |

### Per-Class Held-Out Test Performance (`n = 94`)

| Class | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negative (`0`)** | `1.0000` | `0.6364` | `0.7778` | `11` |
| **Neutral (`1`)** | `0.5000` | `0.2000` | `0.2857` | `10` |
| **Positive (`2`)** | `0.8675` | `0.9863` | `0.9231` | `73` |

## 5. Known Weaknesses & Limitations

- **Weak Neutral Recall (`0.2000` test recall, `0.2857` test F1)**: `8` of `10` Neutral test reviews were misclassified as Positive. Neutral reviews in this dataset typically mix positive remarks (*"location is good"*, *"staff were helpful"*) with complaints (*"buffet is poor"*, *"AC is dirty"*), which additive bag-of-ngrams TF-IDF weights cannot separate cleanly from Positive reviews.
- **Small Sample Size**: With only `34` Negative and `32` Neutral training reviews, rare phrasing, typos (e.g., `"bed bugg bites"`), or praise-then-criticism patterns can be misclassified.
- **Probability Estimates**: `predict_proba()` outputs reflect linear model confidence under `class_weight="balanced"` and are **estimates, not guarantees of correctness**.
- **Domain Specificity**: Trained on hotel reviews; performance may degrade on unrelated domains (e.g., electronics, software, medical reviews).

## 6. Intended Use

Intended for educational demonstration, prototyping, and exploratory customer feedback triage—not for high-stakes automated decision-making without human review.
