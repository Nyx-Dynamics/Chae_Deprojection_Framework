# Reproducibility Documentation

## Overview

This document describes how to reproduce all analyses in the Chae Deprojection Framework for HIV Noise Decorrelation and Algorithmic Bias Epidemiology.

## Quick Start

```bash
# 1. Clone and setup
git clone <repo-url>
cd Chae_Deprojection_Framework
make setup

# 2. Run tests
make test

# 3. Full reproducibility run
make all
```

## Random Seeds

All stochastic operations use explicit seeds for reproducibility:

| Component | Seed | Notes |
|-----------|------|-------|
| MC ensemble | 42 | Base seed; trials use `base_seed + idx` |
| Bootstrap CI | 42 | Fixed for CI reproducibility |
| Permutation tests | 42 | 10,000 permutations |
| Bayesian MCMC | 42 | PyMC random_seed |

### Verifying Seed Reproducibility

```bash
make test-seed
```

This runs tests that verify:
1. Same seed → identical random sequences
2. Bootstrap CIs are deterministic
3. MC configs preserve seed metadata

## Version Pinning

### Required Packages

See `requirements.txt` for exact versions:

```
numpy>=1.24.0
scipy>=1.10.0
pandas>=2.0.0
matplotlib>=3.7.0
pymc>=5.10.0  (optional)
arviz>=0.17.0 (optional)
pytest>=7.4.0
```

### Lock File

For exact reproducibility, use:

```bash
pip freeze > requirements-lock.txt
```

## Analysis Pipeline

### Step-by-Step Execution

```bash
# Step 1: SSE Monte Carlo (with calibrated xi)
make run-mc

# Step 2: Frequentist analysis
make analyze-freq

# Step 3: Bayesian analysis
make analyze-bayes

# Step 4: Bootstrap CIs
make analyze-bootstrap

# Step 5: Generate figures
make figures
```

### Full Pipeline

```bash
make all
```

## Key Parameters

### Chae Calibration (manuscript values)

| Phase | ξ (nm) | Role |
|-------|--------|------|
| none | 0.790 | Anchor |
| art_controlled | 0.790 | Anchor |
| chronic | 0.790 | Anchor |
| acute | 0.425 | Anomaly |

**ξ ratio**: 0.790 / 0.425 = **1.86**

### SSE γ Values (from phase sweep)

| Phase | γ mean | γ SD |
|-------|--------|------|
| Anchor (pooled) | 1.305 | 0.077 |
| Acute | 1.244 | 0.130 |

### Expected Results

| Metric | Value | CI |
|--------|-------|-----|
| P(acute protected) | 0.657 | [0.52, 0.79] |
| Cohen's d | 0.57 | [0.12, 1.02] |
| γ ratio | 1.049 | - |
| Anchor clustering p | > 0.05 | - |

## Data Provenance

### Input Data

Raw data should be placed in `data/raw/` with checksums:

```bash
sha256sum data/raw/*.json > data/raw/CHECKSUMS.txt
```

### Output Locations

| File | Description |
|------|-------------|
| `data/results/sse_mc_summary.json` | MC ensemble results |
| `data/results/frequentist_results.json` | Welch t, Mann-Whitney, etc. |
| `data/results/bayesian_results.json` | BEST model, BF |
| `data/results/bootstrap_results.json` | BCa CIs |
| `figures/*.png` | All visualizations |

## Validation

### Chae Anchor Validation

The anchor regime must satisfy:
1. **Clustering**: none/ART/chronic γ values cluster (Kruskal-Wallis p > 0.05)
2. **Difference**: acute γ differs from anchor (p < 0.05)
3. **Direction**: acute γ < anchor γ (protection)

Run validation:
```bash
make test-anchor
```

### Statistical Checklist

- [ ] Sample sizes per group documented
- [ ] Normality tests (Shapiro-Wilk)
- [ ] Variance equality (Levene's test)
- [ ] Primary test with effect size and CI
- [ ] Bayesian posterior P(difference)
- [ ] Bayes Factor interpretation
- [ ] Anchor clustering validation

## Troubleshooting

### Common Issues

1. **PyMC not available**: Analysis falls back to analytical approximations
   ```bash
   pip install pymc arviz
   ```

2. **Different results on different machines**: Check numpy/scipy versions
   ```bash
   python -c "import numpy; print(numpy.__version__)"
   ```

3. **Test failures**: Ensure seed is being respected
   ```bash
   pytest tests/test_reproducibility.py -v
   ```

## Citation

If using this framework, please cite:

```
Demidont, A.C. (2026). Chae-Style Monte Carlo Deprojection Framework
for HIV Noise Decorrelation and Algorithmic Bias Analysis.
```

## Contact

A.C. Demidont / Nyx Dynamics LLC
