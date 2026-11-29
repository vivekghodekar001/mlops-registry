# mlops-registry

**A minimal local MLOps loop — train a model, register versioned artifacts with metrics, promote to production, and load by stage.**

## Features
- Training pipeline on a synthetic classification dataset with held-out metrics
- File-based model registry: versioned pickle artifacts + JSON metadata index
- Stage management: register → promote to `production` (others archived) → load production model
- Fully local and dependency-light; no external tracking server

## Architecture
```text
train_and_evaluate ─► model + metrics ─► Registry.register (v1, v2, ...)
                                              │
Registry.promote ─► stage = production ─► Registry.load_production
```

## Quickstart
```bash
git clone <this-repo-url>
cd mlops-registry
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage
```python
from mlopsregistry.core import Registry, train_and_evaluate
model, metrics = train_and_evaluate()
reg = Registry("registry")
v = reg.register("demo-classifier", model, metrics)
reg.promote("demo-classifier", v)
loaded, meta = reg.load_production("demo-classifier")
```

## Results (measured)
Synthetic `make_classification` data (600 samples, 12 features), 450 train / 150 test (seed 5):

| Item | Value |
|---|---:|
| Held-out accuracy | 0.8733 |
| Registered version | 1 |
| Production stage after promote | production |
| Loaded model type | LogisticRegression |

Tests: 2 passed.

## Limitations
- Local files only — no remote storage, auth, or concurrent-writer safety
- Pickle artifacts (only load models you trust)
- No experiment comparison UI; metadata is JSON on disk

## Roadmap
- Artifact hashing and rollback to previous production version
- Metric-threshold promotion gates
- Optional MLflow-compatible export

## Tech stack
Python, NumPy, scikit-learn, pytest. MIT license.
