import pytest
from sklearn.model_selection import cross_val_score

from shoppers.features import FEATURE_SETS
from shoppers.models import MODEL_NAMES, make_pipeline


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_pipeline_fits_and_beats_chance(toy_df, name):
    cols = FEATURE_SETS["live_session"]
    pipe = make_pipeline(name, cols)
    score = cross_val_score(pipe, toy_df[cols], toy_df["Revenue"], cv=3, scoring="roc_auc").mean()
    assert score > 0.6


def test_preprocessing_lives_inside_the_pipeline():
    pipe = make_pipeline("knn", FEATURE_SETS["live_session"])
    assert [n for n, _ in pipe.steps] == ["prep", "model"]
