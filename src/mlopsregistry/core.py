"""Local MLOps model registry; training uses the real UCI Wine Quality dataset."""
import json, pickle, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

WINE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"

def load_wine_quality():
    req = urllib.request.Request(WINE_URL, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=120).read().decode()
    lines = raw.splitlines()
    features = [h.strip('"') for h in lines[0].split(";")][:-1]
    data = np.array([[float(v) for v in l.split(";")] for l in lines[1:] if l.strip()])
    return data[:, :-1], (data[:, -1] >= 6).astype(int), features

def train_and_evaluate(X=None, y=None, seed=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    if X is None: X, y, _ = load_wine_quality()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    model = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
    pred = model.predict(sc.transform(Xte))
    return model, {"accuracy": round(float(accuracy_score(yte, pred)), 4),
                   "f1": round(float(f1_score(yte, pred)), 4), "n_test": int(len(yte))}

class Registry:
    """File-based registry: versioned artifacts + JSON index with stages."""
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}
    def _save(self): self.index_path.write_text(json.dumps(self.index, indent=2))
    def register(self, name, model, metrics):
        versions = self.index.setdefault(name, [])
        version = len(versions) + 1
        path = self.root / f"{name}-v{version}.pkl"
        path.write_bytes(pickle.dumps(model))
        versions.append({"version": version, "path": str(path), "metrics": metrics,
                         "stage": "candidate", "created": datetime.now(timezone.utc).isoformat()})
        self._save(); return version
    def promote(self, name, version):
        for v in self.index[name]: v["stage"] = "production" if v["version"] == version else "archived"
        self._save()
    def load_production(self, name):
        for v in self.index.get(name, []):
            if v["stage"] == "production":
                return pickle.loads(Path(v["path"]).read_bytes()), v
        raise LookupError(f"no production version for {name}")
