### `full_session`  (17 features, test prevalence 15.6%)

| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall | Brier |
|---|---|---|---|---|---|---|
| Prevalence baseline | 0.156 | 0.500 | – | – | – | 0.132 |
| KNN | 0.715 (0.668–0.759) | 0.914 | 0.312 | 0.610 | 0.725 | 0.075 |
| Logistic Regression | 0.697 (0.650–0.752) | 0.922 | 0.292 | 0.626 | 0.717 | 0.074 |
| CatBoost | 0.752 (0.711–0.794) | 0.936 | 0.325 | 0.637 | 0.723 | 0.069 |

### `live_session`  (14 features, test prevalence 15.6%)

| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall | Brier |
|---|---|---|---|---|---|---|
| Prevalence baseline | 0.156 | 0.500 | – | – | – | 0.132 |
| KNN | 0.320 (0.283–0.364) | 0.737 | 0.197 | 0.286 | 0.660 | 0.120 |
| Logistic Regression | 0.334 (0.296–0.383) | 0.751 | 0.176 | 0.291 | 0.665 | 0.118 |
| CatBoost | 0.352 (0.314–0.402) | 0.773 | 0.196 | 0.322 | 0.607 | 0.116 |

### `session_start`  (8 features, test prevalence 15.6%)

| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall | Brier |
|---|---|---|---|---|---|---|
| Prevalence baseline | 0.156 | 0.500 | – | – | – | 0.132 |
| KNN | 0.262 (0.232–0.301) | 0.677 | 0.173 | 0.247 | 0.657 | 0.125 |
| Logistic Regression | 0.280 (0.247–0.322) | 0.702 | 0.164 | 0.259 | 0.662 | 0.123 |
| CatBoost | 0.284 (0.247–0.326) | 0.693 | 0.185 | 0.274 | 0.552 | 0.124 |
