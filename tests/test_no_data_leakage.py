def test_splits_disjoint(data, splits):
    idx = [set(v[1].index) for v in splits.values()]
    assert not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2])
    assert set.union(*idx) == set(data[1].index)


def test_id_and_target_not_features(data):
    assert not {"id", "diagnosis", "Unnamed: 32"} & set(data[0].columns)
