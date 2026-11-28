# Online Shoppers Purchase Intent: KNN vs Logistic Regression vs CatBoost

[![CI](https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Predict whether an e-commerce session ends in a purchase, using the
[UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
dataset (12,330 sessions). The project compares **KNN**, **Logistic Regression** and **CatBoost** on
identical splits, with preprocessing inside a scikit-learn `Pipeline`, imbalance-aware metrics, and an
explicit check of which features are actually available *before* a session ends.

## Key findings

1. **Only ~15.5% of sessions end in a purchase** (15.47% raw, 15.63% after removing 125 duplicate rows).
   Always predicting "no purchase" is ~84% accurate, so accuracy is not reported. We use **average precision (AP)**
   plus **precision/recall at a threshold chosen on out-of-fold predictions**.
2. **`PageValues` leaks the label.** `PageValues` alone gives AP ≈ 0.62, and removing it cuts every model's AP
   roughly in half (0.73 → 0.34 for CatBoost). Any "93% ROC-AUC" you see on this dataset with all columns
   is not a realistic live-prediction score.
3. **For a realistic live-session model, CatBoost leads, but not by much.** AP 0.352 (CatBoost) vs 0.334 (LogReg) vs
   0.320 (KNN); the 95% bootstrap intervals overlap, so treat the ranking as suggestive, not proven.
   The tuned KNN is competitive with logistic regression but never the best.
4. **Operating point (live session, CatBoost):** flags 29.5% of sessions, catches **60.7% of buyers** at
   **32.2% precision**, about **2.1× the base rate**.

## Results

Held-out test set (2,441 sessions, 15.6% positive). One stratified 80/20 split, seed 42, shared by all models.
Threshold = max-F1 on 5-fold out-of-fold predictions of the training set, never tuned on the test set.
AP intervals are 95% bootstrap CIs over the test set. A prevalence-only baseline has AP 0.156.

### `live_session`: 14 features known while the session is running (the deployable scenario)

| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall |
|---|---|---|---|---|---|
| KNN | 0.320 (0.283–0.364) | 0.737 | 0.197 | 0.286 | 0.660 |
| Logistic Regression | 0.334 (0.296–0.383) | 0.751 | 0.176 | 0.291 | 0.665 |
| **CatBoost** | **0.352 (0.314–0.402)** | **0.773** | 0.196 | 0.322 | 0.607 |

### `full_session`: all 17 columns (post-hoc analysis only, includes leaky `PageValues`)

| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall |
|---|---|---|---|---|---|
| KNN | 0.715 (0.668–0.759) | 0.914 | 0.312 | 0.610 | 0.725 |
| Logistic Regression | 0.697 (0.650–0.752) | 0.922 | 0.292 | 0.626 | 0.717 |
| **CatBoost** | **0.752 (0.711–0.794)** | **0.936** | 0.325 | 0.637 | 0.723 |

### `session_start`: 8 features known the instant the session opens

| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall |
|---|---|---|---|---|---|
| KNN | 0.276 (0.243–0.316) | 0.687 | 0.175 | 0.255 | 0.660 |
| Logistic Regression | 0.280 (0.247–0.322) | 0.702 | 0.164 | 0.259 | 0.662 |
| **CatBoost** | **0.284 (0.247–0.326)** | 0.693 | 0.185 | 0.274 | 0.552 |

Full tables (incl. Brier score) are in [`reports/results.md`](reports/results.md) and `reports/metrics.json`.

![Precision-recall curves, live session](reports/figures/pr_curve_live_session.png)

### Leakage ablation (same split, same pipeline, default hyper-parameters)

| Feature set | LogReg AP | CatBoost AP |
|---|---|---|
| all 17 features | 0.695 | 0.729 |
| minus `PageValues` | 0.337 | 0.345 |
| minus `BounceRates`, `ExitRates` | 0.689 | 0.723 |
| minus all three (= `live_session`) | 0.327 | 0.334 |
| `PageValues` alone | 0.621 | 0.613 |

![PageValues leakage](reports/figures/pagevalues_leak.png)

## Can every feature be used at prediction time?

If the goal is to act **before the session ends** (a discount, a chat prompt, ad spend), each input must exist
at that moment. The audit lives in code (`src/shoppers/features.py`) and is explained in
[`docs/feature_availability.md`](docs/feature_availability.md):

* ✅ **Known at session start:** `Month`, `SpecialDay`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`.
* ⚠️ **Running counters** (`ProductRelated`, `*_Duration`, ...): valid mid-session, but the CSV holds *end-of-session
  totals*. A live model sees smaller partial values, so expect lower real-time performance than the benchmark.
  Fix: log clickstream snapshots and train on those.
* ⛔ **Unsafe:** `PageValues` (derived from the transaction), `BounceRates`/`ExitRates` (Google Analytics aggregates of
  unknown timing). They are excluded from `live_session` and the API.

## Method

* **Data:** UCI dataset, 125 exact duplicates dropped (otherwise identical sessions can land in both train and test).
* **Pipeline:** `ColumnTransformer` (log1p + standard scaling for counts/durations, one-hot for categorical ids with rare
  levels grouped, unseen categories ignored) followed by the model. Preprocessing is fit only on training folds.
* **Same splits:** one 80/20 stratified split and one `StratifiedKFold(5)` object are shared by every model, for tuning
  and for out-of-fold scoring.
* **Tuning:** grid search on average precision. KNN: `k ∈ {15…200}`, uniform/distance weights. LogReg: `C`. CatBoost: depth, learning rate (300 trees).
* **Threshold:** max-F1 on out-of-fold training predictions (`choose_threshold` also supports a minimum-precision constraint).

## Quickstart

```bash
git clone https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn
cd online-shoppers-intention-eda-knn
pip install -e ".[api,dev]"

python -m shoppers.benchmark      # 3 models x 3 scenarios, writes reports/ and models/
python -m shoppers.ablation       # leakage ablation
python -m shoppers.eda            # EDA figures
pytest -q                         # tests
```

The dataset is committed in `data/raw/`; `shoppers.data.download()` re-fetches it from UCI.

### Serve predictions

```bash
python -m shoppers.benchmark --feature-sets live_session
uvicorn shoppers.api:app --reload
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Administrative": 1, "Administrative_Duration": 40, "Informational": 0, "Informational_Duration": 0,
  "ProductRelated": 18, "ProductRelated_Duration": 640, "SpecialDay": 0, "Month": "Nov",
  "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
  "VisitorType": "Returning_Visitor", "Weekend": false}'
# {"purchase_probability": 0.2947, "will_purchase": true, "threshold": 0.1961, "model": "catboost"}
```

Interactive docs at `/docs`. The API only accepts `live_session` features. Docker: `docker build -t shoppers-api . && docker run -p 8000:8000 shoppers-api`.

## Project layout

```
src/shoppers/   data.py · features.py (audit + pipeline) · models.py · evaluate.py · benchmark.py · ablation.py · eda.py · api.py
tests/          pytest suite (features, metrics, pipelines, dataset, API)
notebooks/      02_uci_benchmark.ipynb (executed walkthrough) · legacy/ (first version, see its README)
reports/        results.md, metrics.json, leakage_ablation.md, figures/
docs/           feature_availability.md
.github/        CI: ruff + pytest on Python 3.10 and 3.12
```

## Limitations

* Rows have no timestamps, so the split is random stratified, not chronological. A time-based split is the stricter test.
* Running counters are end-of-session totals (see above), so live performance will likely be lower than reported.
* One test split of 2,441 sessions: AP intervals are wide, and CatBoost's lead over LogReg is within noise in the live scenarios.
* Probabilities are not calibrated; the Brier scores are reported but no calibration step is applied yet.
* The first version of this repo used a synthetic dataset with only 13 negatives out of 7,840 labelled rows; it is kept in
  `data/raw/legacy_*.csv` and `notebooks/legacy/` for history only.

## Data citation

Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. *Real-time prediction of online shoppers' purchasing intention using
multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications 31, 6893–6908 (2019).

## Türkçe özet

UCI "Online Shoppers Purchasing Intention" veri setinde bir oturumun satın almayla bitip bitmeyeceğini tahmin ediyoruz.
Oturumların yalnızca ~%15,5'i satın almayla bitiyor, bu yüzden accuracy yerine **average precision** ve seçilen eşikte
**precision/recall** raporlanıyor. KNN, lojistik regresyon ve CatBoost aynı train/test bölmesi ve aynı CV katmanlarıyla
karşılaştırılıyor; ön işleme scikit-learn `Pipeline` içinde. En önemli bulgu: `PageValues` sütunu hedef değişkenle
doğrudan ilişkili (sızıntı); onu çıkarınca average precision yaklaşık yarıya düşüyor. Oturum bitmeden tahmin için
gerçekçi senaryo `live_session` (CatBoost AP 0,352; seçilen eşikte alıcıların %60,7'si yakalanıyor, precision %32,2).
