"""Feature availability audit and the scikit-learn preprocessing pipeline.

The business question decides which columns are legitimate inputs. If we want to
predict *before the session ends* (e.g. to trigger a discount or chat prompt),
every feature must be known at prediction time. ``FEATURE_AUDIT`` documents this
column by column and ``FEATURE_SETS`` turns it into three honest scenarios.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# availability: "start"  -> known when the session opens
#               "running"-> cumulative counter; the value in the CSV is the END-of-session
#                           total, so a mid-session snapshot would be smaller (train/serve skew)
#               "unsafe" -> derived from the outcome or from data that includes this session
FEATURE_AUDIT: dict[str, tuple[str, str]] = {
    "Administrative": ("running", "Count of account/admin pages viewed; final session total."),
    "Administrative_Duration": ("running", "Seconds on admin pages; final session total."),
    "Informational": ("running", "Count of informational pages viewed; final session total."),
    "Informational_Duration": ("running", "Seconds on informational pages; final total."),
    "ProductRelated": ("running", "Count of product pages viewed; final session total."),
    "ProductRelated_Duration": ("running", "Seconds on product pages; final session total."),
    "BounceRates": (
        "unsafe",
        "Google Analytics page-level average over all traffic; computation time unknown, "
        "may include the very session being predicted.",
    ),
    "ExitRates": (
        "unsafe",
        "Same as BounceRates: page-level GA aggregate, not strictly causal for this session.",
    ),
    "PageValues": (
        "unsafe",
        "Average value of pages seen BEFORE a transaction completes. Computed from the "
        "outcome itself, so it leaks Revenue. Not available while the session is live.",
    ),
    "SpecialDay": ("start", "Closeness to a special day (Valentine's, Mother's Day...); calendar."),
    "Month": ("start", "Calendar month of the session."),
    "OperatingSystems": ("start", "Client OS id, known from the first request."),
    "Browser": ("start", "Browser id, known from the first request."),
    "Region": ("start", "Region id, known from the first request."),
    "TrafficType": ("start", "Acquisition channel id, known from the landing request."),
    "VisitorType": ("start", "New / returning visitor, known from cookie at session start."),
    "Weekend": ("start", "Whether the session is on a weekend."),
}

START = [c for c, (a, _) in FEATURE_AUDIT.items() if a == "start"]
RUNNING = [c for c, (a, _) in FEATURE_AUDIT.items() if a == "running"]
UNSAFE = [c for c, (a, _) in FEATURE_AUDIT.items() if a == "unsafe"]

FEATURE_SETS: dict[str, list[str]] = {
    # Post-hoc analysis only: uses everything, including the leaky GA columns.
    "full_session": START + RUNNING + UNSAFE,
    # Realistic "live session" model: start-of-session info + running counters.
    # Drops PageValues/BounceRates/ExitRates (leakage / unknown timing).
    "live_session": START + RUNNING,
    # Strictest scenario: only what is known the instant the session opens.
    "session_start": START,
}

LOG_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
]
CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
PASSTHROUGH = ["SpecialDay", "Weekend"]


def _to_str(x):
    """Cast to str (module-level so fitted pipelines stay picklable)."""
    return x.astype(str)


def build_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Imputation + log1p/standardisation for numerics, one-hot for categoricals.

    Everything is fit inside the cross-validation folds because it lives in a
    ``Pipeline`` together with the model, so no statistics leak from the test fold.
    """
    log_cols = [c for c in LOG_COLS if c in columns]
    cat_cols = [c for c in CATEGORICAL if c in columns]
    pass_cols = [c for c in PASSTHROUGH if c in columns]

    transformers = []
    if log_cols:
        log_pipe = Pipeline(
            [
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("num", log_pipe, log_cols))
    if cat_cols:
        # Categorical ids are cast to str so integer codes are not treated as magnitudes.
        cast = FunctionTransformer(_to_str, feature_names_out="one-to-one")
        cat_pipe = Pipeline(
            [
                ("to_str", cast),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    if pass_cols:
        transformers.append(("pass", StandardScaler(), pass_cols))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
