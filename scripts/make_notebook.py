"""Builds and executes notebooks/02_uci_benchmark.ipynb (keeps the notebook reproducible)."""

import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Online Shoppers Purchase Intent: EDA + KNN vs Logistic Regression vs CatBoost\n\n"
       "Only ~15.5% of sessions end in a purchase, so **accuracy is meaningless** here "
       "(always predicting 'no purchase' scores ~84%). We report average precision (AP) and "
       "precision/recall at a threshold chosen on out-of-fold predictions.\n\n"
       "All code lives in `src/shoppers`; this notebook only calls it."),
    code("import json\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
         "from shoppers.data import load, TARGET\nfrom shoppers.features import FEATURE_AUDIT, FEATURE_SETS\n"
         "pd.set_option('display.max_colwidth', 90)\ndf = load()\n"
         "print(df.shape, f'purchase rate = {df[TARGET].mean():.3%}')\ndf.head()"),
    md("## 1. Class balance and where conversion happens"),
    code("from IPython.display import Image\nImage('../reports/figures/eda_overview.png')"),
    md("## 2. Can we use each feature at prediction time?\n\n"
       "If the goal is to act **before the session ends**, every input must exist at that moment."),
    code("audit = pd.DataFrame(FEATURE_AUDIT, index=['availability', 'why']).T\naudit"),
    code("Image('../reports/figures/pagevalues_leak.png')"),
    md("`PageValues` is derived from the transaction itself. Ablation (same split, same pipeline):"),
    code("print(open('../reports/leakage_ablation.md', encoding='utf-8').read())"),
    md("## 3. Model comparison on identical splits"),
    code("m = json.load(open('../reports/metrics.json'))\nrows = []\n"
         "for fs, res in m.items():\n    for model in ['baseline', 'knn', 'logreg', 'catboost']:\n"
         "        r = res[model]\n        rows.append(dict(scenario=fs, model=model, AP=r['average_precision'],\n"
         "                         ROC_AUC=r['roc_auc'], precision=r['precision'], recall=r['recall'],\n"
         "                         threshold=r['threshold']))\n"
         "pd.DataFrame(rows).round(3)"),
    code("Image('../reports/figures/pr_curve_live_session.png')"),
    md("## 4. What does the chosen threshold mean in practice? (`live_session`, CatBoost)"),
    code("import joblib\nfrom sklearn.model_selection import train_test_split\n"
         "from sklearn.metrics import confusion_matrix\n"
         "b = joblib.load('../models/live_session.joblib')\ncols = b['features']\n"
         "_, X_te, _, y_te = train_test_split(df[FEATURE_SETS['full_session']], df[TARGET],\n"
         "                                    test_size=0.2, stratify=df[TARGET], random_state=42)\n"
         "p = b['pipeline'].predict_proba(X_te[cols])[:, 1]\npred = p >= b['threshold']\n"
         "print(b['model'], 'threshold =', round(b['threshold'], 3))\n"
         "pd.DataFrame(confusion_matrix(y_te, pred), index=['no purchase', 'purchase'],\n"
         "             columns=['pred no', 'pred yes'])"),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
NotebookClient(nb, timeout=600, resources={"metadata": {"path": "notebooks"}}).execute()
nbf.write(nb, "notebooks/02_uci_benchmark.ipynb")
print("written")
