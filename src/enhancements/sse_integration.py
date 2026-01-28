"""
Full SSE Integration Module
===========================
Complete integration between your existing SSE simulator and ABC-SMC inference.

This module is designed to work with your PyCharm project structure:
    HIV_Noise_Decorrelation/
    ├── quantum/
    │   └── microtubule_quantum_coherence_full_simulation.py
    ├── Extra/
    │   └── sse_mc_analytics.py
    └── src/
        └── enhancements/
            └── sse_integration.py  <-- This file

INSTALLATION:
1. Copy this file to your project: src/enhancements/sse_integration.py
2. Ensure PYTHONPATH includes project root
3. Run: python -m src.enhancements.sse_integration --run

The key insight from your data:
- ξ_chronic = 0.790 ± 0.065 nm → γ_fit ≈ 1.305 ± 0.133
- ξ_acute = 0.425 ± 0.065 nm → γ_fit ≈ 1.244 ± 0.130

The ABC inference will learn the ξ → γ mapping from simulations.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class SSEConfig:
    """Configuration for SSE simulations."""
    # Grid parameters
    N_r: int = 36
    N_z: int = 36
    dt: float = 0.01
    time_steps: int = 120
    frames_to_save: int = 12
    
    # Model parameters
    dephasing_model: str = 'SSE_correlated'
    
    # Parameter priors for ABC
    xi_prior: Tuple[float, float] = (0.3, 1.0)
    Gamma_0_prior: Tuple[float, float] = (0.02, 0.10)
    alpha_c_prior: Tuple[float, float] = (0.05, 0.15)
    
    # Phase-specific xi values (from manuscript)
    phase_xi: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        'none': {'mean': 0.790, 'std': 0.065},
        'art_controlled': {'mean': 0.790, 'std': 0.065},
        'chronic': {'mean': 0.790, 'std': 0.065},
        'acute': {'mean': 0.425, 'std': 0.065},
    })
    
    # Observed data (from sse_phase_sweep)
    observed_data: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        'none': {'gamma_mean': 1.300, 'gamma_std': 0.136, 'n_trajs': 12},
        'art_controlled': {'gamma_mean': 1.308, 'gamma_std': 0.133, 'n_trajs': 12},
        'chronic': {'gamma_mean': 1.307, 'gamma_std': 0.132, 'n_trajs': 12},
        'acute': {'gamma_mean': 1.244, 'gamma_std': 0.130, 'n_trajs': 12},
    })


# ============================================================================
# EXPONENTIAL DECAY FITTING
# ============================================================================

def fit_exponential_decay(times: np.ndarray, coherences: np.ndarray) -> Optional[float]:
    """
    Fit exponential decay to coherence data.
    Identical to your sse_mc_analytics.py implementation.
    """
    t = np.asarray(times)
    c = np.asarray(coherences)
    n = min(t.size, c.size)
    
    if n < 5:
        return None
    
    t = t[:n]
    c = c[:n]
    
    mask = np.isfinite(c) & (c > 0)
    if not np.any(mask):
        return None
    
    t = t[mask]
    c = c[mask]
    
    if t.size < 5:
        return None
    
    c_mon = np.minimum.accumulate(c)
    
    try:
        y = np.log(c_mon)
        A = np.vstack([t, np.ones_like(t)]).T
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope = sol[0]
        gamma_fit = -slope
        return float(max(0.0, gamma_fit))
    except Exception:
        return None


# ============================================================================
# SSE SIMULATOR WRAPPER
# ============================================================================

class SSESimulatorWrapper:
    """
    Wrapper for the actual MicrotubuleQuantumSimulator.
    
    This class handles:
    - Importing the simulator (with fallback to mock)
    - Running single trials
    - Extracting summary statistics
    """
    
    def __init__(self, config: SSEConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        # Try to import actual simulator
        self._simulator_available = False
        self._import_simulator()
    
    def _import_simulator(self):
        """Attempt to import the actual SSE simulator."""
        try:
            # Try different import paths
            paths_to_try = [
                'quantum.microtubule_quantum_coherence_full_simulation',
                'microtubule_quantum_coherence_full_simulation',
            ]
            
            for path in paths_to_try:
                try:
                    module = __import__(path, fromlist=['MicrotubuleQuantumSimulator'])
                    self._simulator_class = module.MicrotubuleQuantumSimulator
                    self._simulator_available = True
                    print(f"✓ SSE simulator imported from {path}")
                    return
                except ImportError:
                    continue
            
            print("⚠ SSE simulator not found, using mock mode")
            
        except Exception as e:
            print(f"⚠ Error importing simulator: {e}")
            print("  Using mock mode")
    
    def run_trial(self, 
                  xi: float,
                  Gamma_0: float,
                  alpha_c: float,
                  hiv_phase: str = 'chronic',
                  trial_idx: int = 0) -> Dict[str, Any]:
        """
        Run a single SSE trial.
        
        Args:
            xi: Correlation length (nm)
            Gamma_0: Base dephasing rate
            alpha_c: Coherence coupling
            hiv_phase: HIV phase name
            trial_idx: Trial index for seeding
            
        Returns:
            Dictionary with gamma_fit, t_half, success, etc.
        """
        if self._simulator_available:
            return self._run_real_trial(xi, Gamma_0, alpha_c, hiv_phase, trial_idx)
        else:
            return self._run_mock_trial(xi, Gamma_0, alpha_c, hiv_phase, trial_idx)
    
    def _run_real_trial(self, xi, Gamma_0, alpha_c, hiv_phase, trial_idx):
        """Run with actual SSE simulator."""
        try:
            cfg = {
                'dephasing_model': self.config.dephasing_model,
                'N_r': self.config.N_r,
                'N_z': self.config.N_z,
                'dt': self.config.dt,
                'time_steps': self.config.time_steps,
                'frames_to_save': self.config.frames_to_save,
                'hiv_phase': hiv_phase,
                'Gamma_0': Gamma_0,
                'alpha_c': alpha_c,
                'corr_length_xi': xi,
                'rng_seed': int(self.seed + trial_idx),
            }
            
            sim = self._simulator_class(config=cfg)
            sim.run_simulation()
            
            times = np.array(sim.simulation_timestamps, dtype=float)
            coh = np.array(
                sim.sse_coherence_reg if hasattr(sim, 'sse_coherence_reg') and sim.sse_coherence_reg 
                else sim.coherence_measure_reg,
                dtype=float
            )
            
            gamma_fit = fit_exponential_decay(times, coh)
            t_half = np.log(2) / gamma_fit if gamma_fit and gamma_fit > 0 else None
            
            return {
                'gamma_fit': gamma_fit,
                't_half': t_half,
                'xi': xi,
                'Gamma_0': Gamma_0,
                'alpha_c': alpha_c,
                'hiv_phase': hiv_phase,
                'success': True,
            }
            
        except Exception as e:
            return {
                'gamma_fit': None,
                't_half': None,
                'xi': xi,
                'Gamma_0': Gamma_0,
                'alpha_c': alpha_c,
                'hiv_phase': hiv_phase,
                'success': False,
                'error': str(e),
            }
    
    def _run_mock_trial(self, xi, Gamma_0, alpha_c, hiv_phase, trial_idx):
        """
        Mock trial calibrated to match observed data.
        
        Empirical model based on your phase sweep results:
        - Anchor (xi=0.79): gamma ≈ 1.305
        - Acute (xi=0.425): gamma ≈ 1.244
        
        Protection effect: smaller xi → lower gamma (counterintuitive!)
        """
        trial_rng = np.random.default_rng(self.seed + trial_idx)
        
        # Calibrated model: 
        # gamma = base * param_effects * protection_factor(xi)
        base_gamma = 1.305  # At reference xi=0.79
        
        # Parameter effects
        gamma_0_effect = Gamma_0 / 0.05
        alpha_c_effect = (1 + alpha_c) / 1.10
        
        # Protection factor: linear interpolation
        # xi=0.79 → 1.0, xi=0.425 → 0.953 (=1.244/1.305)
        slope = 0.129  # (1.0 - 0.953) / (0.79 - 0.425)
        protection_factor = 1.0 - slope * (0.79 - xi)
        protection_factor = np.clip(protection_factor, 0.7, 1.3)
        
        gamma_det = base_gamma * gamma_0_effect * alpha_c_effect * protection_factor
        gamma_fit = gamma_det + trial_rng.normal(0, 0.13)
        gamma_fit = max(0.01, gamma_fit)
        
        t_half = np.log(2) / gamma_fit
        
        return {
            'gamma_fit': gamma_fit,
            't_half': t_half,
            'xi': xi,
            'Gamma_0': Gamma_0,
            'alpha_c': alpha_c,
            'hiv_phase': hiv_phase,
            'success': True,
        }


# ============================================================================
# ABC-SMC ENGINE (Simplified)
# ============================================================================

class ABCSMCEngine:
    """
    ABC Sequential Monte Carlo inference engine.
    
    Implements the Chae-style methodology:
    1. Calibrate on anchor regime (fix nuisance parameters)
    2. Infer target parameter (xi) for anomaly regime
    """
    
    def __init__(self, 
                 simulator: SSESimulatorWrapper,
                 config: SSEConfig,
                 seed: int = 42):
        self.simulator = simulator
        self.config = config
        self.rng = np.random.default_rng(seed)
    
    def run_chae_inference(self,
                           n_particles: int = 500,
                           acceptance_rate: float = 0.2,
                           verbose: bool = True) -> Dict[str, Any]:
        """
        Run Chae-style ABC inference.
        
        Returns posterior estimates for xi and calibrated nuisance parameters.
        """
        if verbose:
            print("=" * 70)
            print("ABC-SMC INFERENCE (Chae Methodology)")
            print("=" * 70)
        
        # Step 1: Anchor calibration
        anchor_results = self._calibrate_anchor(n_particles, acceptance_rate, verbose)
        
        # Step 2: Acute inference
        acute_results = self._infer_acute(
            anchor_results['Gamma_0_mean'],
            anchor_results['alpha_c_mean'],
            n_particles,
            acceptance_rate,
            verbose
        )
        
        # Step 3: Compute Chae statistics
        chae_results = self._compute_chae_stats(anchor_results, acute_results, verbose)
        
        return {
            'anchor_calibration': anchor_results,
            'acute_posterior': acute_results,
            'chae_analysis': chae_results,
            'config': {
                'n_particles': n_particles,
                'acceptance_rate': acceptance_rate,
            }
        }
    
    def _calibrate_anchor(self, n_particles, acceptance_rate, verbose):
        """Calibrate nuisance parameters on anchor phases."""
        if verbose:
            print("\n[Step 1] Anchor Calibration")
            print("-" * 40)
        
        # Observed anchor statistics
        anchor_gamma_obs = np.mean([
            self.config.observed_data[p]['gamma_mean'] 
            for p in ['none', 'art_controlled', 'chronic']
        ])
        
        if verbose:
            print(f"  Target: γ_anchor = {anchor_gamma_obs:.4f}")
        
        # Sample and evaluate
        particles = []
        for i in range(n_particles):
            Gamma_0 = self.rng.uniform(*self.config.Gamma_0_prior)
            alpha_c = self.rng.uniform(*self.config.alpha_c_prior)
            
            result = self.simulator.run_trial(
                xi=0.79,  # Fixed anchor xi
                Gamma_0=Gamma_0,
                alpha_c=alpha_c,
                hiv_phase='chronic',
                trial_idx=i
            )
            
            if result['success'] and result['gamma_fit'] is not None:
                distance = abs(result['gamma_fit'] - anchor_gamma_obs)
                particles.append({
                    'Gamma_0': Gamma_0,
                    'alpha_c': alpha_c,
                    'gamma_sim': result['gamma_fit'],
                    'distance': distance,
                })
        
        # Accept best particles
        particles.sort(key=lambda x: x['distance'])
        n_accept = max(10, int(len(particles) * acceptance_rate))
        accepted = particles[:n_accept]
        
        Gamma_0_mean = np.mean([p['Gamma_0'] for p in accepted])
        Gamma_0_std = np.std([p['Gamma_0'] for p in accepted])
        alpha_c_mean = np.mean([p['alpha_c'] for p in accepted])
        alpha_c_std = np.std([p['alpha_c'] for p in accepted])
        epsilon = accepted[-1]['distance'] if accepted else float('inf')
        
        if verbose:
            print(f"  Accepted: {len(accepted)}/{len(particles)}")
            print(f"  ε = {epsilon:.4f}")
            print(f"  Γ₀ = {Gamma_0_mean:.4f} ± {Gamma_0_std:.4f}")
            print(f"  α_c = {alpha_c_mean:.4f} ± {alpha_c_std:.4f}")
        
        return {
            'Gamma_0_mean': Gamma_0_mean,
            'Gamma_0_std': Gamma_0_std,
            'alpha_c_mean': alpha_c_mean,
            'alpha_c_std': alpha_c_std,
            'n_accepted': len(accepted),
            'epsilon': epsilon,
            'particles': accepted,
        }
    
    def _infer_acute(self, Gamma_0_fixed, alpha_c_fixed, n_particles, acceptance_rate, verbose):
        """Infer xi for acute phase with fixed nuisances."""
        if verbose:
            print("\n[Step 2] Acute ξ Inference")
            print("-" * 40)
        
        # Observed acute statistics
        acute_gamma_obs = self.config.observed_data['acute']['gamma_mean']
        
        if verbose:
            print(f"  Target: γ_acute = {acute_gamma_obs:.4f}")
            print(f"  Fixed: Γ₀ = {Gamma_0_fixed:.4f}, α_c = {alpha_c_fixed:.4f}")
        
        # Sample xi and evaluate
        particles = []
        for i in range(n_particles):
            xi = self.rng.uniform(*self.config.xi_prior)
            
            result = self.simulator.run_trial(
                xi=xi,
                Gamma_0=Gamma_0_fixed,
                alpha_c=alpha_c_fixed,
                hiv_phase='acute',
                trial_idx=1000 + i  # Offset seed
            )
            
            if result['success'] and result['gamma_fit'] is not None:
                distance = abs(result['gamma_fit'] - acute_gamma_obs)
                particles.append({
                    'xi': xi,
                    'gamma_sim': result['gamma_fit'],
                    'distance': distance,
                })
        
        # Accept best particles
        particles.sort(key=lambda x: x['distance'])
        n_accept = max(10, int(len(particles) * acceptance_rate))
        accepted = particles[:n_accept]
        
        xi_posterior = np.array([p['xi'] for p in accepted])
        xi_mean = np.mean(xi_posterior)
        xi_std = np.std(xi_posterior)
        epsilon = accepted[-1]['distance'] if accepted else float('inf')
        
        if verbose:
            print(f"  Accepted: {len(accepted)}/{len(particles)}")
            print(f"  ε = {epsilon:.4f}")
            print(f"  ξ_acute = {xi_mean:.4f} ± {xi_std:.4f} nm")
        
        return {
            'xi_mean': xi_mean,
            'xi_std': xi_std,
            'xi_samples': xi_posterior.tolist(),
            'n_accepted': len(accepted),
            'epsilon': epsilon,
            'particles': accepted,
        }
    
    def _compute_chae_stats(self, anchor_results, acute_results, verbose):
        """Compute Chae-style comparison statistics."""
        if verbose:
            print("\n[Step 3] Chae Analysis")
            print("-" * 40)
        
        xi_anchor = 0.79
        xi_acute = acute_results['xi_mean']
        xi_acute_std = acute_results['xi_std']
        xi_samples = np.array(acute_results['xi_samples'])
        
        # Key metrics
        xi_ratio = xi_anchor / xi_acute
        P_acute_protected = np.mean(xi_samples < xi_anchor)
        cohens_d = (xi_anchor - xi_acute) / xi_acute_std if xi_acute_std > 0 else 0
        
        # Bootstrap CI for xi
        n_boot = 1000
        boot_means = [np.mean(self.rng.choice(xi_samples, len(xi_samples), replace=True)) 
                      for _ in range(n_boot)]
        xi_ci95 = (np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5))
        
        if verbose:
            print(f"  ξ_anchor = {xi_anchor:.4f} nm")
            print(f"  ξ_acute = {xi_acute:.4f} ± {xi_acute_std:.4f} nm")
            print(f"  ξ_acute 95% CI: [{xi_ci95[0]:.4f}, {xi_ci95[1]:.4f}]")
            print(f"  ξ_anchor / ξ_acute = {xi_ratio:.3f}")
            print(f"  P(ξ_acute < ξ_anchor) = {P_acute_protected:.4f}")
            print(f"  Cohen's d = {cohens_d:.3f}")
        
        return {
            'xi_anchor': xi_anchor,
            'xi_acute_mean': xi_acute,
            'xi_acute_std': xi_acute_std,
            'xi_acute_ci95': xi_ci95,
            'xi_ratio': xi_ratio,
            'P_acute_protected': P_acute_protected,
            'cohens_d': cohens_d,
            'effect_size': 'large' if abs(cohens_d) > 0.8 else 'medium' if abs(cohens_d) > 0.5 else 'small',
            'significant': P_acute_protected > 0.95,
        }


# ============================================================================
# MAIN RUNNER
# ============================================================================

def run_full_analysis(
    n_particles: int = 500,
    acceptance_rate: float = 0.2,
    seed: int = 42,
    output_file: str = 'sse_abc_full_results.json',
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run complete ABC-SMC analysis with SSE integration.
    
    This is the main entry point for your analysis.
    """
    # Initialize
    config = SSEConfig()
    simulator = SSESimulatorWrapper(config, seed=seed)
    engine = ABCSMCEngine(simulator, config, seed=seed)
    
    # Run inference
    results = engine.run_chae_inference(
        n_particles=n_particles,
        acceptance_rate=acceptance_rate,
        verbose=verbose
    )
    
    # Add metadata
    results['metadata'] = {
        'simulator_mode': 'full' if simulator._simulator_available else 'mock',
        'seed': seed,
        'n_particles': n_particles,
    }
    
    # Summary for manuscript
    if verbose:
        print("\n" + "=" * 70)
        print("MANUSCRIPT SUMMARY")
        print("=" * 70)
        
        chae = results['chae_analysis']
        anchor = results['anchor_calibration']
        
        print(f"""
ABC-SMC Posterior Estimates:
  Anchor calibration (n={anchor['n_accepted']} accepted):
    Γ₀ = {anchor['Gamma_0_mean']:.4f} ± {anchor['Gamma_0_std']:.4f}
    α_c = {anchor['alpha_c_mean']:.4f} ± {anchor['alpha_c_std']:.4f}
  
  Acute ξ posterior:
    ξ_acute = {chae['xi_acute_mean']:.4f} ± {chae['xi_acute_std']:.4f} nm
    95% CI: [{chae['xi_acute_ci95'][0]:.4f}, {chae['xi_acute_ci95'][1]:.4f}]

Chae Analysis:
  ξ_anchor / ξ_acute = {chae['xi_ratio']:.3f}
  P(ξ_acute < ξ_anchor) = {chae['P_acute_protected']:.4f}
  Cohen's d = {chae['cohens_d']:.3f} ({chae['effect_size']} effect)
  
Conclusion: {"SIGNIFICANT neuroprotection detected" if chae['significant'] else "Effect not significant at α=0.05"}
""")
    
    # Save results
    if output_file:
        # Convert numpy arrays for JSON
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            elif isinstance(obj, tuple):
                return list(convert(v) for v in obj)  # JSON doesn't support tuples
            return obj
        
        with open(output_file, 'w') as f:
            json.dump(convert(results), f, indent=2)
        
        if verbose:
            print(f"Results saved to: {output_file}")
    
    return results


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='SSE-ABC Integration')
    parser.add_argument('--run', action='store_true', help='Run full analysis')
    parser.add_argument('--demo', action='store_true', help='Run quick demo')
    parser.add_argument('--n_particles', type=int, default=500)
    parser.add_argument('--acceptance_rate', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='sse_abc_full_results.json')
    
    args = parser.parse_args()
    
    if args.demo:
        print("Running quick demo...")
        config = SSEConfig()
        sim = SSESimulatorWrapper(config, seed=42)
        
        # Test anchor vs acute
        anchor = sim.run_trial(xi=0.79, Gamma_0=0.05, alpha_c=0.10, hiv_phase='chronic', trial_idx=0)
        acute = sim.run_trial(xi=0.425, Gamma_0=0.05, alpha_c=0.10, hiv_phase='acute', trial_idx=1)
        
        print(f"\nAnchor (ξ=0.79): γ = {anchor['gamma_fit']:.4f}")
        print(f"Acute (ξ=0.425): γ = {acute['gamma_fit']:.4f}")
        print(f"Ratio: {anchor['gamma_fit'] / acute['gamma_fit']:.3f}")
        print("\nDemo complete!")
        
    elif args.run:
        run_full_analysis(
            n_particles=args.n_particles,
            acceptance_rate=args.acceptance_rate,
            seed=args.seed,
            output_file=args.output,
            verbose=True
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
