"""
Bayesian Inference for HIV Noise Decorrelation
==============================================

Models:
1. Hierarchical γ model - partial pooling across phases
2. BEST (Bayesian Estimation Supersedes t-test) - Kruschke
3. Posterior predictive checks
4. Bayes factors for phase differences

Requires: pymc (pip install pymc)
"""

import argparse
import json
import numpy as np
from typing import Dict, Any, Optional, Tuple
import warnings

# Try importing PyMC, fall back to numpy-only approximation
try:
    import pymc as pm
    import arviz as az
    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False
    warnings.warn("PyMC not installed. Using analytical approximations.")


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


# ============ ANALYTICAL APPROXIMATIONS (no PyMC) ============

def analytical_posterior_normal(data: np.ndarray, 
                                prior_mu: float = 1.0,
                                prior_sigma: float = 1.0) -> Dict[str, float]:
    """
    Conjugate normal-normal posterior (known variance approximation).
    Returns posterior mean, std, and 95% HDI.
    """
    n = len(data)
    data_mean = np.mean(data)
    data_var = np.var(data, ddof=1)
    
    # Posterior precision = prior precision + data precision
    prior_prec = 1 / prior_sigma**2
    data_prec = n / data_var
    post_prec = prior_prec + data_prec
    
    # Posterior mean = weighted average
    post_mean = (prior_prec * prior_mu + data_prec * data_mean) / post_prec
    post_std = np.sqrt(1 / post_prec)
    
    # 95% HDI (for normal, this is symmetric)
    from scipy import stats
    z = stats.norm.ppf(0.975)
    hdi_low = post_mean - z * post_std
    hdi_high = post_mean + z * post_std
    
    return {
        "posterior_mean": float(post_mean),
        "posterior_std": float(post_std),
        "hdi_95": (float(hdi_low), float(hdi_high))
    }


def analytical_difference_posterior(group1: np.ndarray, 
                                    group2: np.ndarray) -> Dict[str, Any]:
    """
    Posterior for μ1 - μ2 using Welch-Satterthwaite approximation.
    """
    n1, n2 = len(group1), len(group2)
    m1, m2 = np.mean(group1), np.mean(group2)
    v1, v2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    diff_mean = m1 - m2
    diff_var = v1/n1 + v2/n2
    diff_std = np.sqrt(diff_var)
    
    # Degrees of freedom (Welch-Satterthwaite)
    df = (v1/n1 + v2/n2)**2 / ((v1/n1)**2/(n1-1) + (v2/n2)**2/(n2-1))
    
    from scipy import stats
    t_crit = stats.t.ppf(0.975, df)
    hdi_low = diff_mean - t_crit * diff_std
    hdi_high = diff_mean + t_crit * diff_std
    
    # P(diff > 0)
    p_positive = 1 - stats.t.cdf(0, df, loc=diff_mean, scale=diff_std)
    
    return {
        "difference_mean": float(diff_mean),
        "difference_std": float(diff_std),
        "hdi_95": (float(hdi_low), float(hdi_high)),
        "P_difference_positive": float(p_positive),
        "df": float(df)
    }


def approximate_bayes_factor(group1: np.ndarray, 
                             group2: np.ndarray) -> float:
    """
    Approximate Bayes factor for H1: μ1 ≠ μ2 vs H0: μ1 = μ2
    Using BIC approximation: BF ≈ exp((BIC_0 - BIC_1)/2)
    """
    from scipy import stats
    
    n1, n2 = len(group1), len(group2)
    n_total = n1 + n2
    
    # H0: single mean
    combined = np.concatenate([group1, group2])
    ss_0 = np.sum((combined - np.mean(combined))**2)
    
    # H1: separate means
    ss_1 = np.sum((group1 - np.mean(group1))**2) + np.sum((group2 - np.mean(group2))**2)
    
    # BIC = n*log(SS/n) + k*log(n)
    bic_0 = n_total * np.log(ss_0/n_total) + 1 * np.log(n_total)  # k=1 (one mean)
    bic_1 = n_total * np.log(ss_1/n_total) + 2 * np.log(n_total)  # k=2 (two means)
    
    bf = np.exp((bic_0 - bic_1) / 2)
    return float(bf)


def interpret_bayes_factor(bf: float) -> str:
    """Jeffreys scale interpretation."""
    if bf < 1:
        return f"BF={bf:.2f}: Evidence favors H0 (no difference)"
    elif bf < 3:
        return f"BF={bf:.2f}: Anecdotal evidence for H1"
    elif bf < 10:
        return f"BF={bf:.2f}: Moderate evidence for H1"
    elif bf < 30:
        return f"BF={bf:.2f}: Strong evidence for H1"
    elif bf < 100:
        return f"BF={bf:.2f}: Very strong evidence for H1"
    else:
        return f"BF={bf:.2f}: Extreme evidence for H1"


# ============ PYMC MODELS (if available) ============

def best_model_pymc(acute: np.ndarray, anchor: np.ndarray,
                    draws: int = 2000, tune: int = 1000) -> Dict[str, Any]:
    """
    BEST: Bayesian Estimation Supersedes the t-test (Kruschke, 2013)
    Uses t-distribution to handle outliers robustly.
    """
    if not PYMC_AVAILABLE:
        return {"error": "PyMC not installed"}
    
    with pm.Model() as best_model:
        # Priors
        pooled_mean = np.mean(np.concatenate([acute, anchor]))
        pooled_std = np.std(np.concatenate([acute, anchor]))
        
        mu_anchor = pm.Normal('mu_anchor', mu=pooled_mean, sigma=pooled_std*2)
        mu_acute = pm.Normal('mu_acute', mu=pooled_mean, sigma=pooled_std*2)
        
        sigma_anchor = pm.HalfNormal('sigma_anchor', sigma=pooled_std)
        sigma_acute = pm.HalfNormal('sigma_acute', sigma=pooled_std)
        
        nu = pm.Exponential('nu_minus_one', 1/29.) + 1  # df for t-distribution
        
        # Likelihood (t-distribution for robustness)
        pm.StudentT('anchor_obs', nu=nu, mu=mu_anchor, sigma=sigma_anchor, observed=anchor)
        pm.StudentT('acute_obs', nu=nu, mu=mu_acute, sigma=sigma_acute, observed=acute)
        
        # Derived quantities
        diff_means = pm.Deterministic('diff_means', mu_anchor - mu_acute)
        effect_size = pm.Deterministic('effect_size', 
                                       diff_means / pm.math.sqrt((sigma_anchor**2 + sigma_acute**2)/2))
        
        # Sample
        trace = pm.sample(draws=draws, tune=tune, cores=1, 
                         return_inferencedata=True, progressbar=False)
    
    # Extract results
    diff_samples = trace.posterior['diff_means'].values.flatten()
    es_samples = trace.posterior['effect_size'].values.flatten()
    
    return {
        "model": "BEST (Kruschke)",
        "diff_means": {
            "mean": float(np.mean(diff_samples)),
            "std": float(np.std(diff_samples)),
            "hdi_95": (float(np.percentile(diff_samples, 2.5)),
                      float(np.percentile(diff_samples, 97.5))),
            "P_positive": float(np.mean(diff_samples > 0))
        },
        "effect_size": {
            "mean": float(np.mean(es_samples)),
            "std": float(np.std(es_samples)),
            "hdi_95": (float(np.percentile(es_samples, 2.5)),
                      float(np.percentile(es_samples, 97.5)))
        },
        "diagnostics": {
            "r_hat_max": float(az.rhat(trace).max().values),
            "ess_min": float(az.ess(trace).min().values)
        }
    }


def hierarchical_phase_model_pymc(phase_data: Dict[str, np.ndarray],
                                  draws: int = 2000, tune: int = 1000) -> Dict[str, Any]:
    """
    Hierarchical model with partial pooling across phases.
    Estimates phase-specific μ with shrinkage toward global mean.
    """
    if not PYMC_AVAILABLE:
        return {"error": "PyMC not installed"}
    
    phases = list(phase_data.keys())
    n_phases = len(phases)
    
    # Prepare data
    phase_idx = []
    y = []
    for i, phase in enumerate(phases):
        phase_idx.extend([i] * len(phase_data[phase]))
        y.extend(phase_data[phase])
    
    phase_idx = np.array(phase_idx)
    y = np.array(y)
    
    with pm.Model() as hierarchical_model:
        # Hyperpriors
        mu_global = pm.Normal('mu_global', mu=np.mean(y), sigma=np.std(y))
        sigma_phase = pm.HalfNormal('sigma_phase', sigma=np.std(y))
        
        # Phase-specific means (partial pooling)
        mu_phase = pm.Normal('mu_phase', mu=mu_global, sigma=sigma_phase, shape=n_phases)
        
        # Observation noise
        sigma_obs = pm.HalfNormal('sigma_obs', sigma=np.std(y))
        
        # Likelihood
        pm.Normal('y_obs', mu=mu_phase[phase_idx], sigma=sigma_obs, observed=y)
        
        # Sample
        trace = pm.sample(draws=draws, tune=tune, cores=1,
                         return_inferencedata=True, progressbar=False)
    
    # Extract phase estimates
    mu_samples = trace.posterior['mu_phase'].values.reshape(-1, n_phases)
    
    results = {
        "model": "Hierarchical partial pooling",
        "phases": {}
    }
    
    for i, phase in enumerate(phases):
        samples = mu_samples[:, i]
        results["phases"][phase] = {
            "posterior_mean": float(np.mean(samples)),
            "posterior_std": float(np.std(samples)),
            "hdi_95": (float(np.percentile(samples, 2.5)),
                      float(np.percentile(samples, 97.5)))
        }
    
    # Contrast: acute vs pooled anchor
    anchor_idx = [i for i, p in enumerate(phases) if p in ['none', 'art_controlled', 'chronic']]
    acute_idx = phases.index('acute') if 'acute' in phases else None
    
    if acute_idx is not None and anchor_idx:
        anchor_samples = np.mean(mu_samples[:, anchor_idx], axis=1)
        acute_samples = mu_samples[:, acute_idx]
        diff = anchor_samples - acute_samples
        
        results["anchor_vs_acute"] = {
            "diff_mean": float(np.mean(diff)),
            "diff_std": float(np.std(diff)),
            "hdi_95": (float(np.percentile(diff, 2.5)),
                      float(np.percentile(diff, 97.5))),
            "P_anchor_higher": float(np.mean(diff > 0))
        }
    
    return results


# ============ MAIN ANALYSIS ============

def run_bayesian_analysis(json_path: str, use_pymc: bool = True) -> Dict[str, Any]:
    """Run complete Bayesian analysis."""
    phase_data = load_phase_data(json_path)
    anchor = pool_anchor_phases(phase_data)
    acute = phase_data.get('acute', np.array([]))
    
    if len(acute) == 0 or len(anchor) == 0:
        return {"error": "Insufficient data"}
    
    results = {
        "input_file": json_path,
        "method": "PyMC MCMC" if (use_pymc and PYMC_AVAILABLE) else "Analytical approximation"
    }
    
    # Always run analytical (fast)
    results["analytical"] = {
        "anchor_posterior": analytical_posterior_normal(anchor),
        "acute_posterior": analytical_posterior_normal(acute),
        "difference_posterior": analytical_difference_posterior(anchor, acute),
        "bayes_factor": approximate_bayes_factor(anchor, acute),
        "bf_interpretation": interpret_bayes_factor(approximate_bayes_factor(anchor, acute))
    }
    
    # Run PyMC if available and requested
    if use_pymc and PYMC_AVAILABLE:
        print("Running BEST model...")
        results["best"] = best_model_pymc(acute, anchor)
        
        print("Running hierarchical model...")
        results["hierarchical"] = hierarchical_phase_model_pymc(phase_data)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Bayesian inference for HIV noise decorrelation")
    parser.add_argument("--input", required=True, help="MC summary JSON")
    parser.add_argument("--out", default="data/results/bayesian_results.json")
    parser.add_argument("--no-pymc", action="store_true", help="Use analytical approximations only")
    args = parser.parse_args()
    
    results = run_bayesian_analysis(args.input, use_pymc=not args.no_pymc)
    
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Bayesian analysis saved to {args.out}")
    
    # Print summary
    print("\n=== BAYESIAN SUMMARY ===")
    diff = results["analytical"]["difference_posterior"]
    print(f"Δμ (anchor - acute): {diff['difference_mean']:.4f} [{diff['hdi_95'][0]:.4f}, {diff['hdi_95'][1]:.4f}]")
    print(f"P(anchor > acute): {diff['P_difference_positive']:.3f}")
    print(f"Bayes Factor: {results['analytical']['bf_interpretation']}")


if __name__ == "__main__":
    main()
