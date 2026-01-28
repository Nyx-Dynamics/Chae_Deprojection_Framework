# STATISTICAL ANALYSES REFERENCE
# ===============================

## Recommended Analysis Pipeline

### 1. FREQUENTIST TESTS (frequentist_tests.py)

| Test | Purpose | When to Use |
|------|---------|-------------|
| **Welch's t-test** | Compare means (unequal variance) | Primary test for γ_anchor vs γ_acute |
| **Mann-Whitney U** | Non-parametric comparison | If Shapiro-Wilk rejects normality |
| **Permutation test** | Exact p-value, no assumptions | Gold standard for small n |
| **Levene's test** | Variance equality | Check before pooling |
| **Shapiro-Wilk** | Normality check | Decide parametric vs non-parametric |
| **Kruskal-Wallis** | Multi-group comparison | Validate anchor clustering |

**Effect Sizes:**
- Cohen's d: Standard, pooled SD
- Hedge's g: Bias-corrected for small n (use if n < 20)
- Glass's Δ: Uses control SD only (if variances unequal)

**Interpretation (Cohen's benchmarks):**
- |d| < 0.2: negligible
- 0.2 ≤ |d| < 0.5: small
- 0.5 ≤ |d| < 0.8: medium
- |d| ≥ 0.8: large


### 2. BAYESIAN INFERENCE (bayesian_inference.py)

| Model | Purpose | Output |
|-------|---------|--------|
| **BEST** (Kruschke) | Robust comparison with t-likelihood | P(μ₁ > μ₂), HDI for effect size |
| **Hierarchical** | Partial pooling across phases | Shrinkage estimates, borrowing strength |
| **Bayes Factor** | Evidence for H1 vs H0 | BF > 10 = strong evidence |

**Interpretation (Jeffreys scale):**
- BF < 1: Favors H0 (no difference)
- 1-3: Anecdotal
- 3-10: Moderate
- 10-30: Strong
- 30-100: Very strong
- >100: Extreme


### 3. BOOTSTRAP CI (bootstrap_ci.py)

| Method | When to Use |
|--------|-------------|
| **Percentile** | Quick, works for most cases |
| **BCa** | Skewed distributions, better coverage |
| **Studentized** | If you need variance estimates |

**Bootstrap for Chae metrics:**
- P(γ_acute < γ_anchor): Direct probability comparison
- Scaling exponent β: log(γ_ratio) / log(ξ_ratio)
- Ratio of means: γ_anchor / γ_acute


### 4. CHAE-SPECIFIC METRICS

| Metric | Formula | Target |
|--------|---------|--------|
| P(acute protected) | P(γ_acute < γ_anchor) | > 0.95 |
| γ ratio | γ_anchor / γ_acute | ≈ 1.86 (after calibration) |
| Scaling exponent β | log(γ_ratio) / log(ξ_ratio) | Manuscript: 2.33 |
| Anchor clustering p | Kruskal-Wallis p-value | > 0.05 (want NO difference) |


## Decision Tree

```
START
  │
  ├─ Is n ≥ 30 per group?
  │   ├─ YES → Welch's t-test is fine
  │   └─ NO → Use Hedge's g, consider permutation test
  │
  ├─ Is data normal? (Shapiro-Wilk p > 0.05)
  │   ├─ YES → Parametric tests OK
  │   └─ NO → Use Mann-Whitney U, bootstrap
  │
  ├─ Are variances equal? (Levene p > 0.05)
  │   ├─ YES → Can use pooled SD
  │   └─ NO → Use Welch's t-test (already handles this)
  │
  └─ Do anchor phases cluster? (Kruskal-Wallis p > 0.05)
      ├─ YES → Chae analysis valid ✓
      └─ NO → STOP - investigate why anchors differ
```


## Reporting Checklist

□ Sample sizes per group
□ Descriptive statistics (mean, SD, median, IQR)
□ Normality test results
□ Primary test statistic and p-value
□ Effect size with CI (preferably BCa bootstrap)
□ Bayesian posterior P(difference > 0)
□ Bayes Factor interpretation
□ Chae metrics: P(acute protected), γ ratio, anchor clustering validation


## Example Output Format

```
=== STATISTICAL SUMMARY ===

Sample sizes: anchor=36, acute=12

Descriptive:
  Anchor γ: 1.305 ± 0.077 (median: 1.303)
  Acute γ:  1.244 ± 0.130 (median: 1.240)

Normality (Shapiro-Wilk):
  Anchor: W=0.982, p=0.34 (normal)
  Acute:  W=0.975, p=0.28 (normal)

Primary Analysis:
  Welch's t(df=15.2) = 2.34, p = 0.033
  Cohen's d = 0.57 [0.12, 1.02] (medium effect)

Bayesian:
  P(anchor > acute) = 0.983
  BF₁₀ = 8.7 (moderate evidence)

Chae Metrics:
  P(γ_acute < γ_anchor) = 0.657 [0.52, 0.79]
  γ ratio = 1.049 (NOTE: needs calibration for 1.86 target)
  Anchor clustering: H=0.12, p=0.94 ✓
```
