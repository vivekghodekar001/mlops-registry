<table align="center"><tr><td><img src="assets/logo.webp" alt="mlops-registry logo" width="96"></td><td>

# mlops-registry

**Train. Register. Promote. Load.**

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="mlops-registry banner" width="100%"></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/mlops-registry/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://mlops-registry.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://mlops-registry.vercel.app">https://mlops-registry.vercel.app</a></p>

## Overview

A local-first model registry with immutable versions, staging/production stages and metric tracking, demonstrated on UCI Wine Quality. The browser demo trains on 400 real wine rows, registers the model, promotes it to production and scores with the loaded artifact.

## Highlights

- Immutable versions with stage promotion
- Random forest 0.765 accuracy on held-out wines
- Browser lifecycle demo persisted in localStorage
- Production-alias loading semantics
- Input-first: train on your own CSV, then score values you type

## Architecture

```mermaid
flowchart LR
  A[Train] --> B[Register version]
  B --> C[Staging]
  C --> D[Promote]
  D --> E[Production alias]
  E --> F[Load + score]
```

## Dataset

| Field | Value |
| --- | --- |
| Name | UCI Wine Quality (red) |
| Source | https://archive.ics.uci.edu/dataset/186/wine+quality |
| Size | 1599 |
| Notes | Real physicochemical measurements of 1,599 red wines; target is quality >= 6. |

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Logistic accuracy | 0.6925 |
| Random forest accuracy | 0.765 |
| Random forest F1 | 0.774 |
| Test wines | 400 |

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/mlops-registry.git
cd mlops-registry
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage

```python
from mlopsregistry.core import ModelRegistry
reg = ModelRegistry("registry.json")
reg.register("wine-quality", metrics={"accuracy": 0.765})
reg.promote("wine-quality", stage="production")
```

## Project structure

```text
mlops-registry/
├── src/mlopsregistry/        # core logic (dataset loaders, models, evaluation)
├── scripts/run_demo.py    # end-to-end demo on the real dataset
├── tests/test_core.py     # offline unit tests (no network)
├── index.html             # live interactive demo
├── assets/                # logo + banner
└── Dockerfile             # containerized run
```

## Design

The live demo uses a **Neumorphic spatial pipeline board** interface: a compact tabbed app shell (tool first, results and methods one tap away) so the working tool fits the viewport with minimal scrolling.

## Limitations

Local registry by design; no remote serving, auth or artifact store.

## Roadmap

- Expand automated tests around edge cases
- Add dataset versioning notes when upstream data changes
- Benchmark against one additional baseline

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
