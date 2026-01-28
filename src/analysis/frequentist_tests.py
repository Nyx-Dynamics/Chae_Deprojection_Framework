"""
Frequentist Statistical Tests for HIV Noise Decorrelation
=========================================================

Tests implemented:
1. Welch's t-test (unequal variances) - acute vs anchor
2. Mann-Whitney U (non-parametric) - robust to non-normality
3. Permutation test - exact p-value, no distributional assumptions
4. Levene's test - variance homogeneity check
5. Shapiro-Wilk - normality check
6. Effect sizes: Cohen's d, Hedge's g, Glass's Δ
"""

import argparse
import json
import numpy as np
from scipy import stats
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class EffectSize:
    """Effect size estimates with confidence intervals."""
    cohens_d: float
    hedges_g: float
    glass_delta: float
    cohens_d_ci: Tuple[float, float]
    interpretation: str  # negligible/small/medium/large


@dataclass 
class TestResult:
    """Statistical test result container."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float]
    ci_95: Optional[Tuple[float, float]]
    interpretation: str


def load_phase_data(json_path: str) -> Dict[str, np.ndarray]:
    """Load γ values grouped by HIV phase."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    results = data.get('results', [])
    phase_gammas = {}
    
    for r in results:
        phase = r.get('sample', {}).get('hiv_phase') or r.get('config', {}).get('hiv_phase')
        gamma = r.get('gamma_fit')
        if phase and gamma is not None:
            if phase not in phase_gammas:
                phase_gammas[phase] = []
            phase_gammas[phase].append(gamma)
    
    return {k: np.array(v) for k, v in phase_gammas.items()}


def pool_anchor_phases(phase_data: Dict[str, np.ndarray]) -> np.ndarray:
    """Pool none/art_controlled/chronic as Chae anchor."""
    anchor_phases = ['none', 'art_controlled', 'chronic']
    pooled = []
    for phase in anchor_phases:
        if phase in phase_data:
            pooled.extend(phase_data[phase])
    return np.array(pooled)


# ============ EFFECT SIZES ============

def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Cohen's d with pooled standard deviation."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def hedges_g(group1: np.ndarray, group2: np.ndarray) -> float:
    """Hedge's g - bias-corrected Cohen's d for small samples."""
    d = cohens_d(group1, group2)
    n = len(group1) + len(group2)
    # Correction factor
    j = 1 - (3 / (4*n - 9))
    return d * j


def glass_delta(group1: np.ndarray, group2: np.ndarray) -> float:
    """Glass's Δ - uses control group SD only."""
    # group2 = control (anchor), group1 = treatment (acute)
    return (np.mean(group1) - np.mean(group2)) / np.std(group2, ddof=1)


def cohens_d_ci(group1: np.ndarray, group2: np.ndarray, 
                alpha: float = 0.05, n_boot: int = 10000) -> Tuple[float, float]:
    """Bootstrap CI for Cohen's d."""
    rng = np.random.default_rng(42)
    d_boots = []
    n1, n2 = len(group1), len(group2)
    
    for _ in range(n_boot):
        b1 = rng.choice(group1, size=n1, replace=True)
        b2 = rng.choice(group2, size=n2, replace=True)
        d_boots.append(cohens_d(b1, b2))
    
    return (np.percentile(d_boots, 100*alpha/2),
            np.percentile(d_boots, 100*(1-alpha/2)))


def interpret_cohens_d(d: float) -> str:
    """Cohen's benchmarks."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


def compute_effect_sizes(acute: np.ndarray, anchor: np.ndarray) -> EffectSize:
    """Compute all effect size measures."""
    d = cohens_d(anchor, acute)  # anchor - acute (positive = anchor higher γ)
    g = hedges_g(anchor, acute)
    delta = glass_delta(acute, anchor)
    ci = cohens_d_ci(anchor, acute)
    
    return EffectSize(
        cohens_d=d,
        hedges_g=g,
        glass_delta=delta,
        cohens_d_ci=ci,
        interpretation=interpret_cohens_d(d)
    )


# ============ STATISTICAL TESTS ============

def welch_t_test(acute: np.ndarray, anchor: np.ndarray) -> TestResult:
    """Welch's t-test (unequal variances assumed)."""
    stat, p = stats.ttest_ind(anchor, acute, equal_var=False)
    d = cohens_d(anchor, acute)
    
    return TestResult(
        test_name="Welch's t-test",
        statistic=float(stat),
        p_value=float(p),
        effect_size=d,
        ci_95=None,
        interpretation=f"t={stat:.3f}, p={p:.4f}, d={d:.3f}"
    )


def mann_whitney_u(acute: np.ndarray, anchor: np.ndarray) -> TestResult:
    """Mann-Whitney U test (non-parametric)."""
    stat, p = stats.mannwhitneyu(anchor, acute, alternative='two-sided')
    
    # Rank-biserial correlation as effect size
    n1, n2 = len(anchor), len(acute)
    r = 1 - (2*stat) / (n1*n2)  # rank-biserial
    
    return TestResult(
        test_name="Mann-Whitney U",
        statistic=float(stat),
        p_value=float(p),
        effect_size=float(r),
        ci_95=None,
        interpretation=f"U={stat:.1f}, p={p:.4f}, r={r:.3f}"
    )


def permutation_test(acute: np.ndarray, anchor: np.ndarray, 
                     n_perm: int = 10000) -> TestResult:
    """Permutation test for difference in means."""
    rng = np.random.default_rng(42)
    observed_diff = np.mean(anchor) - np.mean(acute)
    
    combined = np.concatenate([anchor, acute])
    n_anchor = len(anchor)
    
    count_extreme = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        perm_diff = np.mean(combined[:n_anchor]) - np.mean(combined[n_anchor:])
        if abs(perm_diff) >= abs(observed_diff):
            count_extreme += 1
    
    p_value = (count_extreme + 1) / (n_perm + 1)  # +1 for observed
    
    return TestResult(
        test_name="Permutation test",
        statistic=float(observed_diff),
        p_value=float(p_value),
        effect_size=None,
        ci_95=None,
        interpretation=f"Δμ={observed_diff:.4f}, p={p_value:.4f} ({n_perm} permutations)"
    )


def levene_test(acute: np.ndarray, anchor: np.ndarray) -> TestResult:
    """Levene's test for equality of variances."""
    stat, p = stats.levene(anchor, acute)
    
    var_ratio = np.var(anchor, ddof=1) / np.var(acute, ddof=1)
    
    return TestResult(
        test_name="Levene's test",
        statistic=float(stat),
        p_value=float(p),
        effect_size=float(var_ratio),
        ci_95=None,
        interpretation=f"W={stat:.3f}, p={p:.4f}, var_ratio={var_ratio:.3f}"
    )


def shapiro_wilk(data: np.ndarray, label: str) -> TestResult:
    """Shapiro-Wilk normality test."""
    if len(data) > 5000:
        data = data[:5000]  # scipy limit
    stat, p = stats.shapiro(data)
    
    return TestResult(
        test_name=f"Shapiro-Wilk ({label})",
        statistic=float(stat),
        p_value=float(p),
        effect_size=None,
        ci_95=None,
        interpretation=f"W={stat:.4f}, p={p:.4f}, {'normal' if p > 0.05 else 'non-normal'}"
    )


# ============ CHAE-SPECIFIC METRICS ============

def probability_acute_protected(acute: np.ndarray, anchor: np.ndarray,
                                 n_mc: int = 100000) -> float:
    """P(γ_acute < γ_anchor) via Monte Carlo."""
    rng = np.random.default_rng(42)
    
    # Sample from empirical distributions
    acute_samples = rng.choice(acute, size=n_mc, replace=True)
    anchor_samples = rng.choice(anchor, size=n_mc, replace=True)
    
    return float(np.mean(acute_samples < anchor_samples))


def anchor_clustering_test(phase_data: Dict[str, np.ndarray]) -> TestResult:
    """Test that anchor phases cluster together (Chae validation)."""
    anchor_phases = ['none', 'art_controlled', 'chronic']
    available = [p for p in anchor_phases if p in phase_data]
    
    if len(available) < 2:
        return TestResult(
            test_name="Anchor clustering (Kruskal-Wallis)",
            statistic=np.nan,
            p_value=np.nan,
            effect_size=None,
            ci_95=None,
            interpretation="Insufficient anchor phases for clustering test"
        )
    
    groups = [phase_data[p] for p in available]
    stat, p = stats.kruskal(*groups)
    
    # We WANT p > 0.05 (no significant difference = good clustering)
    return TestResult(
        test_name="Anchor clustering (Kruskal-Wallis)",
        statistic=float(stat),
        p_value=float(p),
        effect_size=None,
        ci_95=None,
        interpretation=f"H={stat:.3f}, p={p:.4f}, {'PASS: anchors cluster' if p > 0.05 else 'WARN: anchors differ'}"
    )


# ============ MAIN ANALYSIS ============

def run_all_tests(json_path: str) -> Dict[str, Any]:
    """Run complete statistical analysis suite."""
    phase_data = load_phase_data(json_path)
    anchor = pool_anchor_phases(phase_data)
    acute = phase_data.get('acute', np.array([]))
    
    if len(acute) == 0 or len(anchor) == 0:
        return {"error": "Insufficient data for analysis"}
    
    results = {
        "input_file": json_path,
        "sample_sizes": {
            "anchor_pooled": int(len(anchor)),
            "acute": int(len(acute)),
            "per_phase": {k: int(len(v)) for k, v in phase_data.items()}
        },
        "descriptive": {
            "anchor": {
                "mean": float(np.mean(anchor)),
                "std": float(np.std(anchor, ddof=1)),
                "median": float(np.median(anchor)),
                "iqr": float(np.percentile(anchor, 75) - np.percentile(anchor, 25))
            },
            "acute": {
                "mean": float(np.mean(acute)),
                "std": float(np.std(acute, ddof=1)),
                "median": float(np.median(acute)),
                "iqr": float(np.percentile(acute, 75) - np.percentile(acute, 25))
            }
        },
        "effect_sizes": {},
        "tests": {},
        "chae_metrics": {}
    }
    
    # Effect sizes
    es = compute_effect_sizes(acute, anchor)
    results["effect_sizes"] = {
        "cohens_d": es.cohens_d,
        "hedges_g": es.hedges_g,
        "glass_delta": es.glass_delta,
        "cohens_d_ci95": es.cohens_d_ci,
        "interpretation": es.interpretation
    }
    
    # Statistical tests
    tests = [
        welch_t_test(acute, anchor),
        mann_whitney_u(acute, anchor),
        permutation_test(acute, anchor),
        levene_test(acute, anchor),
        shapiro_wilk(anchor, "anchor"),
        shapiro_wilk(acute, "acute"),
        anchor_clustering_test(phase_data)
    ]
    
    for t in tests:
        results["tests"][t.test_name] = {
            "statistic": t.statistic,
            "p_value": t.p_value,
            "effect_size": t.effect_size,
            "interpretation": t.interpretation
        }
    
    # Chae-specific
    p_protected = probability_acute_protected(acute, anchor)
    gamma_ratio = np.mean(anchor) / np.mean(acute)
    
    results["chae_metrics"] = {
        "P_acute_protected": p_protected,
        "gamma_ratio_anchor_over_acute": gamma_ratio,
        "interpretation": f"P(γ_acute < γ_anchor) = {p_protected:.3f}, ratio = {gamma_ratio:.3f}"
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Frequentist statistical tests")
    parser.add_argument("--input", required=True, help="MC summary JSON")
    parser.add_argument("--out", default="data/results/frequentist_results.json")
    args = parser.parse_args()
    
    results = run_all_tests(args.input)
    
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Frequentist analysis saved to {args.out}")
    
    # Print summary
    print("\n=== SUMMARY ===")
    print(f"Anchor γ: {results['descriptive']['anchor']['mean']:.4f} ± {results['descriptive']['anchor']['std']:.4f}")
    print(f"Acute γ:  {results['descriptive']['acute']['mean']:.4f} ± {results['descriptive']['acute']['std']:.4f}")
    print(f"Cohen's d: {results['effect_sizes']['cohens_d']:.3f} ({results['effect_sizes']['interpretation']})")
    print(f"P(acute protected): {results['chae_metrics']['P_acute_protected']:.3f}")


if __name__ == "__main__":
    main()
