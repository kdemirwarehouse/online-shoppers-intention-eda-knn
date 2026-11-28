from shoppers.data import DEFAULT_PATH, TARGET, load


def test_uci_dataset_shape_and_class_balance():
    df = load(DEFAULT_PATH)
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert df.shape[0] > 12000
    assert 0.14 < df[TARGET].mean() < 0.17  # ~15.5% of sessions end in a purchase
