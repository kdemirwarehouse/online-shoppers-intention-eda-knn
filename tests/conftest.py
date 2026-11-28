import numpy as np
import pandas as pd
import pytest

from shoppers.features import CATEGORICAL, FEATURE_SETS


@pytest.fixture(scope="session")
def toy_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    cols = FEATURE_SETS["full_session"]
    df = pd.DataFrame(index=range(n))
    for c in cols:
        if c in CATEGORICAL:
            df[c] = rng.integers(1, 5, n)
        else:
            df[c] = rng.random(n)
    df["Month"] = rng.choice(["Feb", "Mar", "May", "Nov"], n)
    df["VisitorType"] = rng.choice(["New_Visitor", "Returning_Visitor"], n)
    df["Weekend"] = rng.integers(0, 2, n)
    df["Revenue"] = (df["ProductRelated"] + rng.normal(0, 0.3, n) > 0.8).astype(int)
    return df
