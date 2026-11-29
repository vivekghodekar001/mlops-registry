import json, os, sys, tempfile
sys.path.insert(0, "src")
from mlopsregistry.core import Registry, train_and_evaluate

model, metrics = train_and_evaluate()
with tempfile.TemporaryDirectory() as tmp:
    reg = Registry(os.path.join(tmp, "registry"))
    v = reg.register("demo-classifier", model, metrics)
    reg.promote("demo-classifier", v)
    loaded, meta = reg.load_production("demo-classifier")
    print(json.dumps({"registered_version": v, "metrics": metrics,
                      "production_stage": meta["stage"],
                      "loaded_model_type": type(loaded).__name__}, indent=2))
