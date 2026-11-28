"""Benchmark KNN vs Logistic Regression vs CatBoost on *identical* splits.

    python -m shoppers.benchmark --feature-sets live_session full_session session_start

Protocol
  1. One stratified 80/20 train/test split (seed 42), shared by all models.
  2. One StratifiedKFold(5) object shared by the grid search and out-of-fold scoring.
  3. Hyper-parameters picked by average precision on the training folds only.
  4. Decision threshold picked on out-of-fold scores (max F1), never on the test set.
  5. Test set touched exactly once per model: AP, ROC-AUC, precision/recall @ threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.metrics import PrecisionRecallDisplay  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from .data import ROOT, TARGET, load  # noqa: E402
from .evaluate import bootstrap_ap, choose_threshold, summarize  # noqa: E402
from .features import FEATURE_SETS  # noqa: E402
from .models import MODEL_NAMES, PARAM_GRIDS, SEED, make_pipeline  # noqa: E402

LABELS = {"knn": "KNN", "logreg": "Logistic Regression", "catboost": "CatBoost"}


def run(feature_set: str, out_dir: Path, models_dir: Path) -> dict:
    cols = FEATURE_SETS[feature_set]
    df = load()
    X, y = df[cols], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results: dict[str, dict] = {}
    baseline = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    base_scores = baseline.predict_proba(X_te)[:, 1]
    results["baseline"] = summarize(y_te, base_scores, threshold=0.5)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    fitted = {}
    for name in MODEL_NAMES:
        pipe = make_pipeline(name, cols)
        gs = GridSearchCV(pipe, PARAM_GRIDS[name], scoring="average_precision", cv=cv, n_jobs=1)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = choose_threshold(y_tr, oof)
        test_scores = best.predict_proba(X_te)[:, 1]
        res = summarize(y_te, test_scores, thr)
        res["cv_average_precision"] = float(gs.best_score_)
        res["ap_ci95"] = bootstrap_ap(y_te, test_scores)
        res["best_params"] = {k.removeprefix("model__"): v for k, v in gs.best_params_.items()}
        results[name] = res
        fitted[name] = (best, thr, res["cv_average_precision"])
        PrecisionRecallDisplay.from_predictions(
            y_te, test_scores, name=f"{LABELS[name]} (AP={res['average_precision']:.3f})", ax=ax
        )
        print(
            f"[{feature_set}] {name}: AP={res['average_precision']:.3f} "
            f"P={res['precision']:.3f} R={res['recall']:.3f} thr={thr:.3f}"
        )

    ax.axhline(y_te.mean(), ls="--", c="grey", label=f"Prevalence ({y_te.mean():.3f})")
    ax.set_title(f"Precision-Recall on held-out test ({feature_set})")
    ax.legend(loc="upper right")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"pr_curve_{feature_set}.png", dpi=140)
    plt.close(fig)

    best_name = max(fitted, key=lambda n: fitted[n][2])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": fitted[best_name][0],
            "threshold": fitted[best_name][1],
            "features": cols,
            "model": best_name,
            "feature_set": feature_set,
        },
        models_dir / f"{feature_set}.joblib",
    )
    results["_meta"] = {
        "feature_set": feature_set,
        "features": cols,
        "best_model_by_cv_ap": best_name,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "train_prevalence": float(y_tr.mean()),
        "test_prevalence": float(y_te.mean()),
    }
    return results


def to_markdown(all_results: dict[str, dict]) -> str:
    lines = []
    for fs, res in all_results.items():
        meta = res["_meta"]
        lines += [
            f"### `{fs}`  ({len(meta['features'])} features, test prevalence {meta['test_prevalence']:.1%})",
            "",
            "| Model | Avg. precision (95% CI) | ROC-AUC | Threshold | Precision | Recall | Brier |",
            "|---|---|---|---|---|---|---|",
        ]
        for name in ["baseline", *MODEL_NAMES]:
            r = res[name]
            label = "Prevalence baseline" if name == "baseline" else LABELS[name]
            ci = f" ({r['ap_ci95'][0]:.3f}–{r['ap_ci95'][1]:.3f})" if "ap_ci95" in r else ""
            thr = f"{r['threshold']:.3f}" if name != "baseline" else "–"
            prec = f"{r['precision']:.3f}" if name != "baseline" else "–"
            rec = f"{r['recall']:.3f}" if name != "baseline" else "–"
            lines.append(
                f"| {label} | {r['average_precision']:.3f}{ci} | {r['roc_auc']:.3f} | "
                f"{thr} | {prec} | {rec} | {r['brier']:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = ap.parse_args()

    all_results = {fs: run(fs, args.out / "figures", args.models_dir) for fs in args.feature_sets}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(all_results, indent=2))
    (args.out / "results.md").write_text(to_markdown(all_results), encoding="utf-8")
    print((args.out / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
