# Legacy notebook (kept for history)

`01_synthetic_ecommerce_overview.ipynb` was the first version of this project. It is **not** based on the
UCI Online Shoppers dataset and should not be used for conclusions:

* The data (`data/raw/legacy_ecommerce_user_behavior_8000.csv`) is synthetic: 7,827 of 7,840 valid rows
  have `purchase = 1` (only 13 negatives). The reported 99.8% accuracy is just the majority class.
* 160 rows are entirely empty.
* `df[col] = df[col].fillna(..., inplace=True)` assigns `None` to the column (`inplace=True` returns `None`).
* It reads a hard-coded `C:/Users/...` path.

The maintained work lives in `src/shoppers` and `notebooks/02_uci_benchmark.ipynb`.
