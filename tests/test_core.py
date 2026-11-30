import numpy as np
from mlopsregistry.core import Registry, train_and_evaluate

def _fixture():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (200, 4)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y

def test_train_and_evaluate():
    X, y = _fixture(); _, m = train_and_evaluate(X, y)
    assert m["accuracy"] > 0.8 and m["n_test"] == 50

def test_registry_round_trip(tmp_path):
    X, y = _fixture(); model, m = train_and_evaluate(X, y)
    reg = Registry(tmp_path)
    v = reg.register("demo", model, m); reg.promote("demo", v)
    loaded, meta = reg.load_production("demo")
    assert meta["stage"] == "production" and loaded is not None
