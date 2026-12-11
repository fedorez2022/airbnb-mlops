import pickle

import numpy as np

from src.data import CAT_FEATURES, NUM_FEATURES


def test_preprocess_shape_and_no_nan(listings, fitted_pipeline):
    X = listings[NUM_FEATURES + CAT_FEATURES]
    Xt = fitted_pipeline.named_steps["preprocess"].transform(X)
    if hasattr(Xt, "toarray"):  # ColumnTransformer может вернуть разреженную матрицу
        Xt = Xt.toarray()

    n_onehot = listings["neighbourhood_cleansed"].nunique() + listings["room_type"].nunique()
    assert Xt.shape == (len(X), len(NUM_FEATURES) + n_onehot)
    assert not np.isnan(Xt).any()  # пропуски заполнены импьютерами


def test_number_of_predictions(listings, fitted_pipeline):
    X = listings[NUM_FEATURES + CAT_FEATURES].head(7)
    pred = fitted_pipeline.predict(X)
    assert pred.shape == (7,)
    assert np.isfinite(pred).all()


def test_unknown_category_does_not_fail(listings, fitted_pipeline):
    X = listings[NUM_FEATURES + CAT_FEATURES].head(1).copy()
    X["neighbourhood_cleansed"] = "Unknown borough"  # handle_unknown="ignore"
    assert fitted_pipeline.predict(X).shape == (1,)


def test_save_load_same_predictions(listings, fitted_pipeline, tmp_path):
    X = listings[NUM_FEATURES + CAT_FEATURES]
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)

    np.testing.assert_allclose(loaded.predict(X), fitted_pipeline.predict(X))
