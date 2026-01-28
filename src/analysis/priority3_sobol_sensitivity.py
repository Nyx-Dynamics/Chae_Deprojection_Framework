"""
Sobol Sensitivity Analysis for HIV and Algorithmic Bias Models
==============================================================
PRIORITY 3: High impact - identifies which parameters drive uncertainty

Based on: Marino et al. (2013) J R Soc Interface
"Sensitivity analysis of infectious disease models"

Implements:
- First-order Sobol indices (S1): Individual parameter contribution
- Total-order Sobol indices (ST): Parameter + interactions
- Second-order indices (S2): Pairwise interactions
- Sensitivity heat maps (temporal evolution)

Impact: Prioritizes which parameters to measure/calibrate
"""

import numpy as np
from typing import Dict, List, Tuple, Callable, Optional, Any
from dataclasses import dataclass
import json
from itertools import combinations


@dataclass
class SobolIndices:
    """Container for Sobol sensitivity indices."""
    S1: Dict[str, float]       # First-order indices
    ST: Dict[str, float]       # Total-order indices
    S2: Dict[str, float]       # Second-order indices (pairwise)
    S1_conf: Dict[str, Tuple[float, float]]  # 95% CI for S1
    ST_conf: Dict[str, Tuple[float, float]]  # 95% CI for ST
    
    def rank_by_total(self) -> List[Tuple[str, float]]:
        """Rank parameters by total-order index."""
        return sorted(self.ST.items(), key=lambda x: x[1], reverse=True)
    
    def interaction_strength(self) -> Dict[str, float]:
        """Calculate interaction strength: ST - S1."""
        return {k: self.ST[k] - self.S1.get(k, 0) for k in self.ST}


class SobolAnalyzer:
    """
    Sobol sensitivity analysis using Saltelli sampling.
    
    Variance decomposition:
    V(Y) = Σ V_i + Σ V_ij + ... + V_12...k
    
    S_i = V_i / V(Y)  (first-order)
    S_Ti = E[V(Y|X_~i)] / V(Y)  (total-order)
    """
    
    def __init__(self,
                 parameter_ranges: Dict[str, Tuple[float, float]],
                 model_fn: Callable,
                 n_samples: int = 1024,
                 seed: int = 42):
        """
        Args:
            parameter_ranges: {param_name: (min, max)}
            model_fn: Function(params_dict) -> scalar output
            n_samples: Base sample size (total = n_samples * (2k + 2))
        """
        self.parameter_ranges = parameter_ranges
        self.param_names = list(parameter_ranges.keys())
        self.k = len(self.param_names)
        self.model_fn = model_fn
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)
        
    def _generate_saltelli_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Saltelli sample matrices A and B.
        
        Returns A (N x k) and B (N x k) with quasi-random samples.
        """
        N = self.n_samples
        k = self.k
        
        # Use Sobol sequence for better space-filling (simplified: use uniform)
        A = self.rng.random((N, k))
        B = self.rng.random((N, k))
        
        # Scale to parameter ranges
        for i, param in enumerate(self.param_names):
            low, high = self.parameter_ranges[param]
            A[:, i] = A[:, i] * (high - low) + low
            B[:, i] = B[:, i] * (high - low) + low
        
        return A, B
    
    def _create_AB_matrices(self, A: np.ndarray, B: np.ndarray) -> List[np.ndarray]:
        """
        Create AB_i matrices for Sobol estimation.
        
        AB_i = B with column i replaced by column i from A
        """
        N, k = A.shape
        AB_matrices = []
        
        for i in range(k):
            AB_i = B.copy()
            AB_i[:, i] = A[:, i]
            AB_matrices.append(AB_i)
        
        return AB_matrices
    
    def _params_from_row(self, row: np.ndarray) -> Dict[str, float]:
        """Convert sample row to parameter dict."""
        return {name: row[i] for i, name in enumerate(self.param_names)}
    
    def _evaluate_samples(self, samples: np.ndarray, 
                          verbose: bool = True) -> np.ndarray:
        """Evaluate model on all samples."""
        N = samples.shape[0]
        outputs = np.zeros(N)
        
        for i in range(N):
            params = self._params_from_row(samples[i])
            try:
                outputs[i] = self.model_fn(params)
            except Exception:
                outputs[i] = np.nan
            
            if verbose and (i + 1) % 100 == 0:
                print(f"  Evaluated {i + 1}/{N} samples...")
        
        return outputs
    
    def compute_indices(self, verbose: bool = True) -> SobolIndices:
        """
        Compute Sobol sensitivity indices.
        
        Uses Saltelli (2010) estimators for numerical stability.
        """
        if verbose:
            print(f"Sobol Analysis: {self.k} parameters, {self.n_samples} base samples")
            print(f"Total model evaluations: {self.n_samples * (2 * self.k + 2)}")
        
        # Generate samples
        A, B = self._generate_saltelli_samples()
        AB_matrices = self._create_AB_matrices(A, B)
        
        # Evaluate model
        if verbose:
            print("\nEvaluating A samples...")
        f_A = self._evaluate_samples(A, verbose)
        
        if verbose:
            print("\nEvaluating B samples...")
        f_B = self._evaluate_samples(B, verbose)
        
        f_AB = []
        for i, AB_i in enumerate(AB_matrices):
            if verbose:
                print(f"\nEvaluating AB_{self.param_names[i]} samples...")
            f_AB.append(self._evaluate_samples(AB_i, verbose))
        
        # Remove NaN samples
        valid = np.isfinite(f_A) & np.isfinite(f_B)
        for f in f_AB:
            valid &= np.isfinite(f)
        
        f_A = f_A[valid]
        f_B = f_B[valid]
        f_AB = [f[valid] for f in f_AB]
        N = len(f_A)
        
        if verbose:
            print(f"\nValid samples: {N}/{self.n_samples}")
        
        # Compute variance
        f_all = np.concatenate([f_A, f_B])
        V_Y = np.var(f_all)
        
        if V_Y < 1e-10:
            if verbose:
                print("Warning: Very low output variance")
            V_Y = 1e-10
        
        # First-order indices (Saltelli 2010, Eq. 4.22)
        S1 = {}
        for i, param in enumerate(self.param_names):
            # S1_i = (1/N) * Σ f_B * (f_AB_i - f_A) / V(Y)
            S1[param] = np.mean(f_B * (f_AB[i] - f_A)) / V_Y
        
        # Total-order indices (Saltelli 2010, Eq. 4.23)
        ST = {}
        for i, param in enumerate(self.param_names):
            # ST_i = (1/(2N)) * Σ (f_A - f_AB_i)^2 / V(Y)
            ST[param] = 0.5 * np.mean((f_A - f_AB[i])**2) / V_Y
        
        # Second-order indices (for pairs)
        S2 = {}
        for i, j in combinations(range(self.k), 2):
            param_i, param_j = self.param_names[i], self.param_names[j]
            # Approximate S2_ij ≈ ST_i + ST_j - S1_i - S1_j - 1 + Σ S1
            # (Simplified - full calculation requires additional samples)
            S2[f"{param_i}:{param_j}"] = max(0, ST[param_i] + ST[param_j] 
                                              - S1[param_i] - S1[param_j])
        
        # Bootstrap confidence intervals
        if verbose:
            print("\nComputing bootstrap confidence intervals...")
        
        S1_conf, ST_conf = self._bootstrap_ci(f_A, f_B, f_AB, V_Y, n_boot=500)
        
        return SobolIndices(
            S1=S1,
            ST=ST,
            S2=S2,
            S1_conf=S1_conf,
            ST_conf=ST_conf
        )
    
    def _bootstrap_ci(self, f_A, f_B, f_AB, V_Y, 
                      n_boot: int = 500,
                      alpha: float = 0.05) -> Tuple[Dict, Dict]:
        """Bootstrap confidence intervals for Sobol indices."""
        N = len(f_A)
        
        S1_boots = {p: [] for p in self.param_names}
        ST_boots = {p: [] for p in self.param_names}
        
        for _ in range(n_boot):
            idx = self.rng.choice(N, size=N, replace=True)
            
            f_A_boot = f_A[idx]
            f_B_boot = f_B[idx]
            f_AB_boot = [f[idx] for f in f_AB]
            
            for i, param in enumerate(self.param_names):
                S1_boots[param].append(
                    np.mean(f_B_boot * (f_AB_boot[i] - f_A_boot)) / V_Y
                )
                ST_boots[param].append(
                    0.5 * np.mean((f_A_boot - f_AB_boot[i])**2) / V_Y
                )
        
        S1_conf = {}
        ST_conf = {}
        for param in self.param_names:
            S1_conf[param] = (
                np.percentile(S1_boots[param], 100 * alpha / 2),
                np.percentile(S1_boots[param], 100 * (1 - alpha / 2))
            )
            ST_conf[param] = (
                np.percentile(ST_boots[param], 100 * alpha / 2),
                np.percentile(ST_boots[param], 100 * (1 - alpha / 2))
            )
        
        return S1_conf, ST_conf


class SensitivityHeatMap:
    """
    Temporal sensitivity analysis (heat map).
    
    Shows how parameter sensitivity evolves over cascade layers
    or simulation time steps.
    """
    
    def __init__(self,
                 parameter_ranges: Dict[str, Tuple[float, float]],
                 model_fn: Callable,  # Returns Dict[layer/time, output]
                 n_samples: int = 512,
                 seed: int = 42):
        self.parameter_ranges = parameter_ranges
        self.param_names = list(parameter_ranges.keys())
        self.model_fn = model_fn
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)
        
    def compute_heatmap(self, time_points: List[str]) -> Dict[str, Dict[str, float]]:
        """
        Compute sensitivity at each time point/layer.
        
        Returns: {time_point: {param: S1_index}}
        """
        # Generate samples
        k = len(self.param_names)
        samples = self.rng.random((self.n_samples, k))
        
        for i, param in enumerate(self.param_names):
            low, high = self.parameter_ranges[param]
            samples[:, i] = samples[:, i] * (high - low) + low
        
        # Evaluate model at all time points
        outputs = {tp: [] for tp in time_points}
        
        for i in range(self.n_samples):
            params = {name: samples[i, j] for j, name in enumerate(self.param_names)}
            try:
                result = self.model_fn(params)
                for tp in time_points:
                    if tp in result:
                        outputs[tp].append(result[tp])
                    else:
                        outputs[tp].append(np.nan)
            except Exception:
                for tp in time_points:
                    outputs[tp].append(np.nan)
        
        # Compute PRCC at each time point (simplified sensitivity)
        heatmap = {}
        for tp in time_points:
            y = np.array(outputs[tp])
            valid = np.isfinite(y)
            
            heatmap[tp] = {}
            for j, param in enumerate(self.param_names):
                x = samples[valid, j]
                y_valid = y[valid]
                
                if len(y_valid) > 10:
                    # Rank correlation (PRCC approximation)
                    from scipy.stats import spearmanr
                    corr, _ = spearmanr(x, y_valid)
                    heatmap[tp][param] = corr ** 2  # Squared for variance proportion
                else:
                    heatmap[tp][param] = 0.0
        
        return heatmap


# ============ HIV MODEL APPLICATION ============

def hiv_sobol_analysis(n_samples: int = 512) -> SobolIndices:
    """
    Sobol analysis for HIV noise decorrelation model.
    
    Key parameters:
    - xi (correlation length)
    - Gamma_0 (base dephasing rate)
    - alpha_c (coherence coupling)
    - phase_modifier (acute vs chronic)
    """
    print("=" * 60)
    print("SOBOL SENSITIVITY ANALYSIS: HIV NOISE DECORRELATION")
    print("=" * 60)
    
    parameter_ranges = {
        'xi': (0.3, 1.0),           # Correlation length (nm)
        'Gamma_0': (0.02, 0.10),    # Base dephasing rate
        'alpha_c': (0.05, 0.15),    # Coherence coupling
        'T_K': (300, 320),          # Temperature (K)
        'I_M': (0.10, 0.20),        # Ionic strength (M)
    }
    
    def hiv_model(params):
        """Simplified HIV model: γ as function of parameters."""
        xi = params['xi']
        G0 = params['Gamma_0']
        alpha = params['alpha_c']
        T = params['T_K']
        I = params['I_M']
        
        # Tegmark-style dephasing estimate
        # γ ∝ (kT/ℏ) * (Δx/λ_D)^2 * G0 * (1 + alpha)
        # λ_D ∝ sqrt(T/I)
        
        k_B = 1.38e-23
        hbar = 1.05e-34
        delta_x = 1e-9  # 1 nm
        
        lambda_D = 0.3e-9 * np.sqrt(T / 310 / (I / 0.15))  # Debye length
        ratio = delta_x / lambda_D
        
        gamma = G0 * (1 + alpha) * (k_B * T / hbar) * (ratio ** 2) / xi
        
        # Return log(gamma) to stabilize
        return np.log10(max(1e-20, gamma))
    
    analyzer = SobolAnalyzer(
        parameter_ranges=parameter_ranges,
        model_fn=hiv_model,
        n_samples=n_samples,
        seed=42
    )
    
    indices = analyzer.compute_indices(verbose=True)
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    print("\n[FIRST-ORDER INDICES (S1)]")
    print("  Param         S1        95% CI")
    for param, s1 in sorted(indices.S1.items(), key=lambda x: x[1], reverse=True):
        ci = indices.S1_conf[param]
        print(f"  {param:12s}  {s1:6.3f}    [{ci[0]:.3f}, {ci[1]:.3f}]")
    
    print("\n[TOTAL-ORDER INDICES (ST)]")
    print("  Param         ST        95% CI")
    for param, st in sorted(indices.ST.items(), key=lambda x: x[1], reverse=True):
        ci = indices.ST_conf[param]
        print(f"  {param:12s}  {st:6.3f}    [{ci[0]:.3f}, {ci[1]:.3f}]")
    
    print("\n[INTERACTION STRENGTH (ST - S1)]")
    for param, strength in sorted(indices.interaction_strength().items(), 
                                  key=lambda x: x[1], reverse=True):
        print(f"  {param:12s}  {strength:6.3f}")
    
    print("\n[INTERPRETATION]")
    top_param = indices.rank_by_total()[0][0]
    print(f"  Most influential parameter: {top_param}")
    print(f"  → Prioritize measuring/calibrating {top_param}")
    
    return indices


# ============ ALGORITHMIC BIAS APPLICATION ============

def bias_sobol_analysis(n_samples: int = 512) -> SobolIndices:
    """
    Sobol analysis for algorithmic bias cascade model.
    
    Key parameters:
    - Each barrier layer contribution
    - Interaction effects between barriers
    """
    print("=" * 60)
    print("SOBOL SENSITIVITY ANALYSIS: ALGORITHMIC BIAS CASCADE")
    print("=" * 60)
    
    # Barrier contribution ranges (as multipliers)
    parameter_ranges = {
        'policy_mult': (0.5, 2.0),
        'infrastructure_mult': (0.5, 2.0),
        'ml_bias_mult': (0.5, 2.0),
        'stigma_mult': (0.5, 2.0),
        'research_exclusion_mult': (0.5, 2.0),
        'data_accuracy_mult': (0.5, 2.0),
        'base_opportunity': (0.05, 0.10),
    }
    
    # Baseline barrier contributions
    BASELINE_BARRIERS = {
        'policy': 0.356,
        'infrastructure': 0.333,
        'ml_bias': 0.115,
        'stigma': 0.092,
        'research_exclusion': 0.057,
        'data_accuracy': 0.046,
    }
    
    def bias_model(params):
        """
        Simplified cascade model: opportunity as function of barriers.
        
        P(opportunity) = base * Π (1 - barrier_i * multiplier_i)
        """
        base = params['base_opportunity']
        
        total_barrier_effect = 0.0
        for barrier, baseline in BASELINE_BARRIERS.items():
            mult_key = f"{barrier}_mult"
            if mult_key in params:
                total_barrier_effect += baseline * params[mult_key]
            else:
                total_barrier_effect += baseline
        
        # Clamp barrier effect to [0, 1]
        total_barrier_effect = min(0.9999, max(0.0, total_barrier_effect))
        
        opportunity = base * (1 - total_barrier_effect)
        
        return np.log10(max(1e-10, opportunity))
    
    analyzer = SobolAnalyzer(
        parameter_ranges=parameter_ranges,
        model_fn=bias_model,
        n_samples=n_samples,
        seed=42
    )
    
    indices = analyzer.compute_indices(verbose=True)
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    print("\n[PARAMETER RANKING BY TOTAL-ORDER INDEX]")
    for i, (param, st) in enumerate(indices.rank_by_total(), 1):
        s1 = indices.S1.get(param, 0)
        interaction = st - s1
        print(f"  {i}. {param:25s}  ST={st:.3f}  S1={s1:.3f}  Int={interaction:.3f}")
    
    print("\n[TOP PAIRWISE INTERACTIONS]")
    sorted_s2 = sorted(indices.S2.items(), key=lambda x: x[1], reverse=True)[:5]
    for pair, s2 in sorted_s2:
        print(f"  {pair:35s}  S2={s2:.3f}")
    
    print("\n[INTERPRETATION]")
    top_params = [p for p, _ in indices.rank_by_total()[:3]]
    print(f"  Top 3 influential parameters: {', '.join(top_params)}")
    print(f"  → Intervention should prioritize these barriers")
    
    return indices


# ============ TEMPORAL SENSITIVITY HEATMAP ============

def cascade_layer_heatmap():
    """
    Sensitivity heatmap across cascade layers.
    """
    print("=" * 60)
    print("SENSITIVITY HEATMAP: ACROSS CASCADE LAYERS")
    print("=" * 60)
    
    parameter_ranges = {
        'policy': (0.2, 0.5),
        'infrastructure': (0.2, 0.5),
        'ml_bias': (0.05, 0.20),
        'stigma': (0.05, 0.15),
    }
    
    layers = ['Layer1_DataIntegration', 'Layer2_DataAccuracy', 
              'Layer3_Policy', 'Layer3_Infrastructure', 
              'Layer3_MLBias', 'Layer3_Stigma',
              'Final_Opportunity']
    
    def layer_model(params):
        """Returns output at each layer."""
        results = {}
        
        cumulative_barrier = 0.0
        base = 0.078
        
        # Layer 1: Data Integration (fixed)
        results['Layer1_DataIntegration'] = base
        
        # Layer 2: Data Accuracy
        cumulative_barrier += 0.046
        results['Layer2_DataAccuracy'] = base * (1 - cumulative_barrier)
        
        # Layer 3: Institutional barriers
        for barrier in ['policy', 'infrastructure', 'ml_bias', 'stigma']:
            cumulative_barrier += params[barrier]
            results[f'Layer3_{barrier.title()}'] = base * (1 - min(0.999, cumulative_barrier))
        
        results['Final_Opportunity'] = base * (1 - min(0.999, cumulative_barrier))
        
        return results
    
    heatmap = SensitivityHeatMap(
        parameter_ranges=parameter_ranges,
        model_fn=layer_model,
        n_samples=512,
        seed=42
    )
    
    results = heatmap.compute_heatmap(layers)
    
    print("\n[SENSITIVITY HEATMAP]")
    print(f"{'Layer':<30s}", end="")
    for param in parameter_ranges:
        print(f"{param:>12s}", end="")
    print()
    print("-" * (30 + 12 * len(parameter_ranges)))
    
    for layer in layers:
        print(f"{layer:<30s}", end="")
        for param in parameter_ranges:
            val = results.get(layer, {}).get(param, 0)
            print(f"{val:>12.3f}", end="")
        print()
    
    return results


def main():
    """Run all Sobol analyses."""
    print("\n" + "=" * 70)
    print("SOBOL SENSITIVITY ANALYSIS SUITE")
    print("=" * 70)
    
    # HIV model
    hiv_indices = hiv_sobol_analysis(n_samples=256)
    
    print("\n")
    
    # Bias model
    bias_indices = bias_sobol_analysis(n_samples=256)
    
    print("\n")
    
    # Heatmap
    heatmap = cascade_layer_heatmap()
    
    # Save results
    results = {
        'hiv_model': {
            'S1': hiv_indices.S1,
            'ST': hiv_indices.ST,
            'ranking': hiv_indices.rank_by_total()
        },
        'bias_model': {
            'S1': bias_indices.S1,
            'ST': bias_indices.ST,
            'ranking': bias_indices.rank_by_total()
        },
        'cascade_heatmap': heatmap
    }
    
    with open('sobol_analysis_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nAll results saved to sobol_analysis_results.json")


if __name__ == "__main__":
    main()
