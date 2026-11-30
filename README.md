<p align="center"><img src="assets/banner.png" alt="mlops-registry banner" width="100%"></p>

<h1 align="center">mlops-registry</h1>

<p align="center"><strong>Train. Register. Promote. Load.</strong></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/mlops-registry/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://mlops-registry.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://mlops-registry.vercel.app">https://mlops-registry.vercel.app</a></p>

mlops-registry is a local MLOps loop — train, register versioned artifacts with metrics, promote one version to production, load by stage — demonstrated on the real UCI Wine Quality dataset (1,599 red wines, target quality ≥ 6).

## Dataset

**UCI Wine Quality (red)** — Real physicochemical measurements of 1,599 red wines; target is quality >= 6. Source: https://archive.ics.uci.edu/dataset/186/wine+quality

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Logistic regression accuracy | 0.6925 |
| Random forest accuracy | 0.765 |
| Random forest F1 | 0.774 |
| Test wines | 400 |

## Features

- Versioned registry with candidate/production/archived stages
- Metrics stored with every artifact
- Load-by-stage API
- Web registry with persistent state and version comparison

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/mlops-registry.git
cd mlops-registry
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Limitations

Local files and pickle artifacts; no remote storage, lineage graph, or access control.

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
