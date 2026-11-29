from mlopsregistry.core import Registry, train_and_evaluate

def test_train_metrics():
    _, metrics = train_and_evaluate()
    assert 0.5 < metrics["accuracy"] <= 1.0

def test_register_promote_load(tmp_path):
    model, metrics = train_and_evaluate()
    reg = Registry(str(tmp_path / "reg"))
    v1 = reg.register("m", model, metrics)
    v2 = reg.register("m", model, metrics)
    assert (v1, v2) == (1, 2)
    reg.promote("m", v2)
    loaded, meta = reg.load_production("m")
    assert meta["version"] == 2 and meta["stage"] == "production"
    assert hasattr(loaded, "predict")
