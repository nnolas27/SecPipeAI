# SecPipeAI

**AI-Augmented Anomaly Detection and Threat Mitigation Framework for Cloud-Native DevSecOps Pipelines**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18766118.svg)](https://doi.org/10.5281/zenodo.18766118)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Developed by [Nihal Singh](https://nnolas27.github.io/)** · [Cite this software](CITATION.cff) · [Evaluation protocol](docs/evaluation.md) · [Controls and deployment gaps](docs/controls.md)

## New experimental direction: Resilience Lab

**[End-user documentation website](docs/index.html)** · [Sample dashboard](docs/site-assets/graph-demo.html). Preview locally with `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open http://127.0.0.1:8000. The checked-in site is static and Pages-ready; no hosting is enabled by this change.

SecPipeAI is expanding from reproducible intrusion-detection research into evidence-first cloud resilience engineering. **Resilience Lab** is an offline simulator and sensitivity-analysis toolkit for evaluating the interaction of retries, deadlines, stale work, and bounded queues in a modeled service pool. It complements, rather than replaces, existing chaos engineering and security scanning platforms.

```bash
python -m resilience_lab run examples/resilience/campus-registration.json --json evidence.json --html dashboard.html
python -m resilience_lab verify evidence.json
```

The extended graph model compares route-level availability across shared synchronous service pools:
```bash
python -m resilience_lab graph-run examples/resilience/shared-gateway.json --json graph-evidence.json --html graph-dashboard.html --gate
python -m resilience_lab verify graph-evidence.json
```
See [the call-path model, reproducible negative controls, and measured local worker-pool isolation experiment](docs/resilience-graph.md). See also the [matched external comparator and held-out worker trace validation](docs/resilience-validation.md), including negative results.

No cluster, credentials, network access, or Python dependencies are required for this prototype (Python 3.11–3.13 recommended). The original IDS workflow below remains supported. See [the model, competitor landscape, research roadmap and compliance boundaries](docs/resilience-assurance.md). All results are synthetic; no compliance certification or production performance is claimed.

## Try an offline evaluation

From a checkout, run this example with Python 3.10+ and no additional packages.

```bash
python -m src.evaluation.audit --csv examples/synthetic.csv --min-recall .90 --max-far .05
```

Eight synthetic rows exercise the report format. Add `--conservative` to see this tiny sample fail the uncertainty check. Replace the CSV with labeled held-out predictions for your own study. The report includes confusion counts, recall, false alarms, precision, Brier score, intervals, a fingerprint and the decision policy.

**API migration** · Set a bearer token before upgrading clients. See [API startup](#devsecops-integration). The offline evaluation requires no credentials.

## Overview

SecPipeAI is a reproducible machine-learning framework for network intrusion detection, designed to integrate into cloud-native DevSecOps pipelines. It benchmarks multiple classifiers on two widely used cybersecurity datasets (**CICIDS2017** and **UNSW-NB15**) using multi-seed evaluation, bootstrap confidence intervals, McNemar's test, and Cliff's delta effect sizes.

The framework is CPU-only and runs on commodity hardware (8 GB RAM), so researchers can run it without a GPU. Validate each target environment before deployment.

## Architecture

![SecPipeAI Architecture](docs/architecture.png)

The framework is organized into three logical modules: a **Collector** for data ingestion, validation, and leakage-free preprocessing; a **Detector** that runs four ML classifiers (Dummy, Logistic Regression, Random Forest, XGBoost) with multi-seed evaluation; and an **Orchestrator** that coordinates the pipeline via a single Makefile and produces publication-ready statistical artifacts.

## Key Features

- **Leakage-free preprocessing**: imputers, scalers, and encoders fit on training data only
- **Multi-seed evaluation**: 5 independent seeds with bootstrap 95% confidence intervals
- **Statistical testing**: pairwise McNemar's test, Wilcoxon signed-rank, Cliff's delta
- **Four baseline classifiers**: Dummy, Logistic Regression, Random Forest, XGBoost
- **Publication-ready outputs**: LaTeX tables, ROC/PR curves, confusion matrices, bar charts
- **Reproduction tools**: Makefile pipeline, pinned dependencies, SHA-256 data checksums
- **CPU-only**: runs on 8 GB RAM without GPU

## Installation

### Prerequisites

- Python 3.10+
- 8 GB RAM minimum
- ~5 GB disk for raw datasets

### Setup

```bash
git clone https://github.com/nnolas27/SecPipeAI.git
cd SecPipeAI
make setup
source .venv/bin/activate
```

### Docker

```bash
docker build -t secpipeai .
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs secpipeai make all
```

## Quick Start

```bash
# 1. Download datasets (follow printed instructions)
make data

# 2. Run full pipeline
make all

# 3. Generate publication artifacts
make paper_artifacts
```

## Pipeline Commands

| Command | Description |
|---------|-------------|
| `make setup` | Create venv and install pinned dependencies |
| `make data` | Print download instructions and verify checksums |
| `make preprocess_cicids2017` | Preprocess CICIDS2017 dataset |
| `make preprocess_unsw_nb15` | Preprocess UNSW-NB15 dataset |
| `make train` | Train all models on both datasets |
| `make eval` | Generate metrics, confusion matrices, ROC plots |
| `make stats` | Pairwise McNemar tests (CSV + LaTeX) |
| `make seeds` | Multi-seed training runs (default: 5 seeds) |
| `make aggregate` | Aggregate seed results (mean, std, CI) |
| `make stats_advanced` | Bootstrap CI, Cliff's delta, Wilcoxon |
| `make paper_artifacts` | Generate all publication-ready artifacts |
| `make serve` | Start inference API server on port 8000 |
| `make clean` | Remove outputs and processed data |

Scope to a single dataset: `make train DATASET=cicids2017`

## DevSecOps Integration

SecPipeAI exposes trained classifiers as a REST API for integration into CI/CD pipelines, container runtime monitors, and network probes. Run `make all` first to train models, then start the inference server:

```bash
# Local development only. Use a secret manager in shared environments.
export SECPIPEAI_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
make serve
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/detect` | POST | Classify a single network flow feature vector |
| `/detect/batch` | POST | Classify a batch of flows; returns `attack_rate` |
| `/health` | GET | Liveness probe for Kubernetes / load balancers |
| `/models` | GET | List available trained models and metadata |
| `/docs` | GET | Interactive OpenAPI documentation |

### Authentication and validation

Only `/health` is public. Other routes, including the OpenAPI schema and docs, expect an Authorization header. Use a header-capable client. A missing or short server token returns 503. A mismatched client token returns 401. The process listens on loopback with `make serve`. Use an authenticated TLS gateway for shared deployments. See [operator responsibilities](docs/controls.md).

```bash
# In a client shell with the same token provisioned
curl -fsS -H "Authorization: Bearer $SECPIPEAI_API_TOKEN" http://127.0.0.1:8000/models
# flow.json must contain a features array transformed with the training pipeline
curl -fsS -H "Authorization: Bearer $SECPIPEAI_API_TOKEN" -H 'Content-Type: application/json' \
  --data-binary @flow.json http://127.0.0.1:8000/detect
```

The batch attack rate is the fraction of positive predictions. Measuring false alarms requires ground truth. CI tests API behavior and both policy outcomes with synthetic examples. It does not measure live traffic or retrain models.

### Docker (Inference API)

```bash
docker build -f Dockerfile.api -t secpipeai-api .
docker run --rm -p 127.0.0.1:8000:8000 -e SECPIPEAI_API_TOKEN --read-only --cap-drop ALL \
  --security-opt no-new-privileges -v "$PWD/outputs/models:/app/outputs/models:ro" secpipeai-api
```

## Datasets

| Dataset | Source | Samples | Features |
|---------|--------|---------|----------|
| [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) | UNB CIC | 2.83M | 77 |
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | UNSW | 257K | 190 |

Raw data must be placed under `data/raw/` manually. Run `make data` for download instructions.

**Note:** Canonical download links for these datasets are intermittently unavailable. [Kaggle](https://www.kaggle.com/) and [Hugging Face](https://huggingface.co/) mirrors are reliable alternatives.

## Results Summary

### CICIDS2017

| Model | Macro-F1 (mean +/- std) | ROC-AUC |
|-------|-------------------------|---------|
| Dummy | 0.4454 +/- 0.0000 | - |
| Logistic Regression | 0.8808 +/- 0.0027 | - |
| Random Forest | 0.9967 +/- 0.0001 | - |
| **XGBoost** | **0.9981 +/- 0.0001** | **0.9999** |

Best model: **XGBoost** (Macro-F1 = 0.998, 95% CI [0.997, 0.998])

### UNSW-NB15

| Model | Macro-F1 (mean +/- std) | ROC-AUC |
|-------|-------------------------|---------|
| Dummy | 0.4050 +/- 0.0000 | - |
| Logistic Regression | 0.8684 +/- 0.0000 | - |
| **Random Forest** | **0.8959 +/- 0.0004** | **0.9862** |
| XGBoost | 0.8919 +/- 0.0003 | - |

Best model: **Random Forest** (Macro-F1 = 0.896, 95% CI [0.892, 0.898])

All pairwise comparisons (best vs. baseline) significant at p < 0.0001 (McNemar's test). Cliff's delta = 1.0 (large effect).

## Output Structure

```
outputs/
├── paper/
│   ├── figures/              # ROC, PR, confusion, bar charts
│   ├── final_results_table.{csv,tex}
│   ├── final_stats_table.{csv,tex}
│   ├── key_numbers.json      # Machine-readable results
│   └── README_paper_artifacts.md
├── models/<dataset>/         # Trained models (.joblib) + metadata
├── metrics/<dataset>/        # Per-model metrics, aggregate stats
└── figures/<dataset>/        # Per-dataset visualizations
```

## Reproducibility

Inputs to record for reproduction include the following.

- `configs/experiment.yaml`: hyperparameters, dataset paths, seed configuration
- `configs/checksums.yaml`: SHA-256 checksums for raw data files
- `requirements.txt`: direct dependencies, with some version ranges
- `random_state=42` used throughout (overridden per-seed in multi-seed runs)
- Dockerfile provided for containerized reproduction

## Citation

If you use SecPipeAI in your research, please cite:

```bibtex
@software{singh2026secpipeai,
  author       = {Singh, Nihal},
  title        = {{SecPipeAI: AI-Augmented Anomaly Detection and Threat
                   Mitigation Framework for Cloud-Native DevSecOps Pipelines}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18766118},
  url          = {https://doi.org/10.5281/zenodo.18766118}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Contact

**Nihal Singh**
- GitHub: [nnolas27](https://github.com/nnolas27)
