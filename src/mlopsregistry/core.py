import json, os, pickle, time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

def train_and_evaluate(seed=5):
    X, y = make_classification(n_samples=600, n_features=12, n_informative=8,
                               random_state=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    acc = float(accuracy_score(yte, model.predict(Xte)))
    return model, {"accuracy": round(acc, 4), "n_train": int(len(ytr)),
                   "n_test": int(len(yte)), "seed": seed}

class Registry:
    # Minimal local, file-based model registry with versioned metadata.
    def __init__(self, root="registry"):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.index_path = os.path.join(root, "index.json")
        self.index = json.load(open(self.index_path)) if os.path.exists(self.index_path) else {}

    def _save(self):
        json.dump(self.index, open(self.index_path, "w"), indent=2)

    def register(self, name, model, metrics):
        versions = self.index.setdefault(name, [])
        version = len(versions) + 1
        path = os.path.join(self.root, f"{name}-v{version}.pkl")
        with open(path, "wb") as f: pickle.dump(model, f)
        versions.append({"version": version, "path": path, "metrics": metrics,
                         "stage": "candidate", "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        self._save()
        return version

    def promote(self, name, version):
        for v in self.index[name]:
            v["stage"] = "production" if v["version"] == version else "archived"
        self._save()

    def load_production(self, name):
        for v in self.index[name]:
            if v["stage"] == "production":
                with open(v["path"], "rb") as f: return pickle.load(f), v
        raise ValueError(f"no production version for {name}")
