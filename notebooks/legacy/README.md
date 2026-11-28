# Legacy notebook (kept for history)

`01_synthetic_ecommerce_overview.ipynb` was the first version of this project. It is **not** based on the
UCI Online Shoppers dataset and should not be used for conclusions:

* The data (`data/raw/legacy_ecommerce_user_behavior_8000.csv`) looks synthetic: of 7,840 rows with a
  label, 7,827 have `purchase = 1` and only 13 have `purchase = 0`. The reported 99.8% accuracy is just the
  majority class (the confusion matrix predicts "purchase" for everyone; recall on class 0 is 0).
* Every column has ~2% missing values (1,981 rows have at least one), and the target itself is missing in 160 rows.
* Imputation, encoding and scaling are done on the whole dataframe / outside a pipeline, and the notebook
  reads a hard-coded `C:/Users/...` path.

The maintained work lives in `src/shoppers` and `notebooks/02_uci_benchmark.ipynb`.
