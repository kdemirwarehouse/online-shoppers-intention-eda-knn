import pickle

import numpy as np
import pytest

from shoppers.features import FEATURE_AUDIT, FEATURE_SETS, UNSAFE, build_preprocessor


def test_every_set_column_is_audited():
    for cols in FEATURE_SETS.values():
        assert set(cols) <= set(FEATURE_AUDIT)


def test_live_scenarios_exclude_leaky_columns():
    assert "PageValues" in UNSAFE
    for name in ("live_session", "session_start"):
        assert not set(FEATURE_SETS[name]) & set(UNSAFE)


def test_session_start_only_has_start_features():
    assert all(FEATURE_AUDIT[c][0] == "start" for c in FEATURE_SETS["session_start"])


@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_preprocessor_outputs_finite_matrix(toy_df, fs):
    cols = FEATURE_SETS[fs]
    out = build_preprocessor(cols).fit_transform(toy_df[cols])
    assert np.isfinite(out).all()
    assert out.shape[0] == len(toy_df)


def test_preprocessor_ignores_unseen_category(toy_df):
    cols = FEATURE_SETS["live_session"]
    prep = build_preprocessor(cols).fit(toy_df[cols])
    new = toy_df[cols].head(3).copy()
    new["Month"] = "Zzz"
    assert np.isfinite(prep.transform(new)).all()


def test_fitted_preprocessor_is_picklable(toy_df):
    cols = FEATURE_SETS["live_session"]
    prep = build_preprocessor(cols).fit(toy_df[cols])
    pickle.loads(pickle.dumps(prep))
