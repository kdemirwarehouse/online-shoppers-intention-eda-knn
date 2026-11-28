"""Leakage ablation: which of the 'unsafe' columns drives the score?

    python -m shoppers.ablation
"""

from __future__ import annotations

import json

from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from .data import ROOT, TARGET, load
from .features import FEATURE_SETS
from .models import SEED, make_pipeline

FULL = FEATURE_SETS["full_session"]
SCENARIOS = {
    "all 17 features": FULL,
    "minus PageValues": [c for c in FULL if c != "PageValues"],
    "minus BounceRates, ExitRates": [c for c in FULL if c not in ("BounceRates", "ExitRates")],
    "minus all three (live_session)": FEATURE_SETS["live_session"],
    "PageValues alone": ["PageValues"],
}


def main() -> None:
    df = load()
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FULL], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED
    )
    out: dict[str, dict[str, float]] = {}
    for label, cols in SCENARIOS.items():
        out[label] = {}
        for model in ("logreg", "catboost"):
            pipe = make_pipeline(model, cols).fit(X_tr[cols], y_tr)
            out[label][model] = float(average_precision_score(y_te, pipe.predict_proba(X_te[cols])[:, 1]))
    lines = ["| Feature set | LogReg AP | CatBoost AP |", "|---|---|---|"]
    lines += [f"| {k} | {v['logreg']:.3f} | {v['catboost']:.3f} |" for k, v in out.items()]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "leakage_ablation.json").write_text(json.dumps(out, indent=2))
    (ROOT / "reports" / "leakage_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
