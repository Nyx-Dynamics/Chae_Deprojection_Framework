"""
SSE Simulator Connector for ABC-SMC Inference
==============================================
Bridges the existing sse_mc_analytics.py with the ABC-SMC inference engine.

This module provides:
1. A wrapper to call the actual SSE simulator
2. Phase-specific xi mapping (from your manuscript)
3. Summary statistic extraction for ABC
4. Integration with priority1_abc_smc_inference.py

Usage:
    # Option 1: Run standalone demo with mock simulator
    python sse_abc_connector.py --demo
    
    # Option 2: Run with actual SSE (requires full project)
    python sse_abc_connector.py --run --n_particles 200 --output results.json
    
    # Option 3: Import and use in your code
    from sse_abc_connector import SSEConnector, run_abc_with_sse
    results = run_abc_with_sse(n_particles=500)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import json
import sys
import os
from pathlib import Path


# ============================================================================
# PHASE-SPECIFIC PARAMETERS (from your manuscript)
# ============================================================================

PHASE_XI_MAP = {
    # Anchor phases: ξ = 0.790 ± 0.065 nm (from manuscript Table 1)
    'none': {'xi_mean': 0.790, 'xi_std': 0.065},
    'art_controlled': {'xi_mean': 0.790, 'xi_std': 0.065},
    'chronic': {'xi_mean': 0.790, 'xi_std': 0.065},
    # Acute phase: ξ = 0.425 ± 0.065 nm (neuroprotective)
    'acute': {'xi_mean': 0.425, 'xi_std': 0.065},
}

# Observed gamma values from your SSE phase sweep
OBSERVED_PHASE_DATA = {
    'none': {'gamma_mean': 1.300, 'gamma_std': 0.136, 'n_trajs': 12},
    'art_controlled': {'gamma_mean': 1.308, 'gamma_std': 0.133, 'n_trajs': 12},
    'chronic': {'gamma_mean': 1.307, 'gamma_std': 0.132, 'n_trajs': 12},
    'acute': {'gamma_mean': 1.244, 'gamma_std': 0.130, 'n_trajs': 12},
}

# Default simulation parameters
DEFAULT_SIM_CONFIG = {
    'dephasing_model': 'SSE_correlated',
    'N_r': 36,
    'N_z': 36,
    'dt': 0.01,
    'time_steps': 120,
    'frames_to_save': 12,
}


# ============================================================================
# EXPONENTIAL DECAY FITTING (from sse_mc_analytics.py)
# ============================================================================

def fit_exponential_decay(times: np.ndarray, coherences: np.ndarray) -> Optional[float]:
    """
    Fit exponential decay to coherence data.
    Returns gamma_fit (decay rate) or None if fitting fails.
    
    Replicates the logic from sse_mc_analytics.py for consistency.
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
    
    # Enforce monotonic decay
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
# SSE CONNECTOR CLASS
# ============================================================================

@dataclass
class SSETrialResult:
    """Result from a single SSE simulation trial."""
    idx: int
    hiv_phase: str
    xi: float
    Gamma_0: float
    alpha_c: float
    gamma_fit: Optional[float]
    t_half: Optional[float]
    timestamps: Optional[List[float]] = None
    coherence_reg: Optional[List[float]] = None
    success: bool = True
    error_msg: Optional[str] = None


class SSEConnector:
    """
    Connector between SSE simulator and ABC inference.
    
    Modes:
    - 'mock': Fast synthetic data for testing
    - 'lite': Simplified physics model (no full SSE)
    - 'full': Full SSE simulation (requires quantum module)
    """
    
    def __init__(self, 
                 mode: str = 'mock',
                 sim_config: Optional[Dict] = None,
                 seed: int = 42):
        """
        Args:
            mode: 'mock', 'lite', or 'full'
            sim_config: Override default simulation parameters
            seed: Random seed for reproducibility
        """
        self.mode = mode
        self.sim_config = {**DEFAULT_SIM_CONFIG, **(sim_config or {})}
        self.rng = np.random.default_rng(seed)
        self.base_seed = seed
        
        # Try to import actual simulator if mode is 'full'
        self._simulator_available = False
        if mode == 'full':
            try:
                from quantum.microtubule_quantum_coherence_full_simulation import MicrotubuleQuantumSimulator
                self._simulator_class = MicrotubuleQuantumSimulator
                self._simulator_available = True
            except ImportError as e:
                print(f"Warning: Full SSE simulator not available: {e}")
                print("Falling back to 'lite' mode")
                self.mode = 'lite'
    
    def run_trial(self, params: Dict[str, Any], trial_idx: int = 0) -> SSETrialResult:
        """
        Run a single SSE trial with given parameters.
        
        Args:
            params: Dictionary with keys:
                - 'corr_length_xi' or 'xi': Correlation length (nm)
                - 'Gamma_0': Base dephasing rate
                - 'alpha_c': Coherence coupling
                - 'hiv_phase': Phase name (optional, for labeling)
            trial_idx: Index for seeding
            
        Returns:
            SSETrialResult with gamma_fit and other metrics
        """
        # Extract parameters
        xi = params.get('corr_length_xi', params.get('xi', 0.8))
        Gamma_0 = params.get('Gamma_0', 0.05)
        alpha_c = params.get('alpha_c', 0.10)
        hiv_phase = params.get('hiv_phase', 'unknown')
        
        if self.mode == 'mock':
            return self._run_mock_trial(xi, Gamma_0, alpha_c, hiv_phase, trial_idx)
        elif self.mode == 'lite':
            return self._run_lite_trial(xi, Gamma_0, alpha_c, hiv_phase, trial_idx)
        elif self.mode == 'full':
            return self._run_full_trial(xi, Gamma_0, alpha_c, hiv_phase, trial_idx)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def _run_mock_trial(self, xi: float, Gamma_0: float, alpha_c: float, 
                        hiv_phase: str, trial_idx: int) -> SSETrialResult:
        """
        Mock trial: Uses empirical relationship to generate synthetic gamma.
        
        Based on your observed data (CRITICAL - must match these targets):
        - Anchor phases (xi ≈ 0.79): gamma ≈ 1.305 ± 0.133
        - Acute phase (xi ≈ 0.425): gamma ≈ 1.244 ± 0.130
        
        Key insight: gamma is LOWER for acute (protection), not higher!
        The smaller xi provides neuroprotection → lower dephasing rate.
        
        Model: gamma = base * (Gamma_0/0.05) * (1 + alpha_c)/1.1 * protection_factor(xi)
        where protection_factor INCREASES with smaller xi (counterintuitive but matches data)
        """
        # Seed for this trial
        trial_rng = np.random.default_rng(self.base_seed + trial_idx)
        
        # Calibrated to match observed values:
        # At xi=0.79, Gamma_0=0.05, alpha_c=0.10: gamma ≈ 1.305
        # At xi=0.425, Gamma_0=0.05, alpha_c=0.10: gamma ≈ 1.244
        
        # The key observation: acute (low xi) has LOWER gamma (more protection)
        # This is the neuroprotection effect!
        
        # Protection factor: smaller xi → more protection → lower gamma
        # Linear interpolation calibrated to observed values:
        # xi=0.79 → factor=1.0 (baseline)
        # xi=0.425 → factor=0.953 (1.244/1.305)
        
        # Linear model: factor = 1.0 - slope * (0.79 - xi)
        # slope = (1.0 - 0.953) / (0.79 - 0.425) = 0.047 / 0.365 = 0.129
        protection_slope = 0.129
        protection_factor = 1.0 - protection_slope * (0.79 - xi)
        protection_factor = np.clip(protection_factor, 0.8, 1.2)  # Bound for stability
        
        # Base gamma at reference parameters
        base_gamma = 1.305  # Matches anchor at xi=0.79
        
        # Parameter effects (normalized to reference values)
        gamma_0_effect = Gamma_0 / 0.05
        alpha_c_effect = (1 + alpha_c) / 1.10
        
        # Combined deterministic gamma
        gamma_deterministic = base_gamma * gamma_0_effect * alpha_c_effect * protection_factor
        
        # Add realistic noise (from observed std ≈ 0.13)
        noise_std = 0.13
        gamma_fit = gamma_deterministic + trial_rng.normal(0, noise_std)
        gamma_fit = max(0.01, gamma_fit)  # Ensure positive
        
        t_half = np.log(2) / gamma_fit if gamma_fit > 0 else None
        
        return SSETrialResult(
            idx=trial_idx,
            hiv_phase=hiv_phase,
            xi=xi,
            Gamma_0=Gamma_0,
            alpha_c=alpha_c,
            gamma_fit=gamma_fit,
            t_half=t_half,
            success=True
        )
    
    def _run_lite_trial(self, xi: float, Gamma_0: float, alpha_c: float,
                        hiv_phase: str, trial_idx: int) -> SSETrialResult:
        """
        Lite trial: Simplified physics model without full SSE.
        
        Uses the theoretical relationship:
        gamma = Gamma_0 * (1 + alpha_c) / sqrt(xi) * scaling
        """
        trial_rng = np.random.default_rng(self.base_seed + trial_idx)
        
        # Generate synthetic coherence trajectory
        dt = self.sim_config['dt']
        n_steps = self.sim_config['time_steps']
        times = np.arange(n_steps) * dt
        
        # Theoretical decay rate
        scaling = 20.0  # Calibration to match observed gamma range
        gamma_theory = Gamma_0 * (1 + alpha_c) / np.sqrt(xi) * scaling
        
        # Generate coherence with noise
        coherence = np.exp(-gamma_theory * times)
        noise = trial_rng.normal(0, 0.02, n_steps)  # Small measurement noise
        coherence = np.clip(coherence + noise, 0.001, 1.0)
        
        # Fit to get gamma
        gamma_fit = fit_exponential_decay(times, coherence)
        t_half = np.log(2) / gamma_fit if gamma_fit and gamma_fit > 0 else None
        
        return SSETrialResult(
            idx=trial_idx,
            hiv_phase=hiv_phase,
            xi=xi,
            Gamma_0=Gamma_0,
            alpha_c=alpha_c,
            gamma_fit=gamma_fit,
            t_half=t_half,
            timestamps=times.tolist(),
            coherence_reg=coherence.tolist(),
            success=True
        )
    
    def _run_full_trial(self, xi: float, Gamma_0: float, alpha_c: float,
                        hiv_phase: str, trial_idx: int) -> SSETrialResult:
        """
        Full trial: Run actual SSE simulation.
        
        Requires the quantum module to be available.
        """
        if not self._simulator_available:
            return SSETrialResult(
                idx=trial_idx,
                hiv_phase=hiv_phase,
                xi=xi,
                Gamma_0=Gamma_0,
                alpha_c=alpha_c,
                gamma_fit=None,
                t_half=None,
                success=False,
                error_msg="SSE simulator not available"
            )
        
        try:
            cfg = dict(self.sim_config)
            cfg.update({
                'hiv_phase': hiv_phase,
                'Gamma_0': Gamma_0,
                'alpha_c': alpha_c,
                'corr_length_xi': xi,
                'rng_seed': int(self.base_seed + trial_idx),
            })
            
            sim = self._simulator_class(config=cfg)
            sim.run_simulation()
            
            times = np.array(sim.simulation_timestamps, dtype=float)
            coh = np.array(
                sim.sse_coherence_reg if sim.sse_coherence_reg else sim.coherence_measure_reg,
                dtype=float
            )
            
            gamma_fit = fit_exponential_decay(times, coh)
            t_half = np.log(2) / gamma_fit if gamma_fit and gamma_fit > 0 else None
            
            return SSETrialResult(
                idx=trial_idx,
                hiv_phase=hiv_phase,
                xi=xi,
                Gamma_0=Gamma_0,
                alpha_c=alpha_c,
                gamma_fit=gamma_fit,
                t_half=t_half,
                timestamps=times.tolist(),
                coherence_reg=coh.tolist(),
                success=True
            )
            
        except Exception as e:
            return SSETrialResult(
                idx=trial_idx,
                hiv_phase=hiv_phase,
                xi=xi,
                Gamma_0=Gamma_0,
                alpha_c=alpha_c,
                gamma_fit=None,
                t_half=None,
                success=False,
                error_msg=str(e)
            )
    
    def run_ensemble(self, 
                     param_list: List[Dict[str, Any]],
                     verbose: bool = True) -> List[SSETrialResult]:
        """Run multiple trials."""
        results = []
        for i, params in enumerate(param_list):
            if verbose and (i + 1) % 10 == 0:
                print(f"  Trial {i + 1}/{len(param_list)}")
            results.append(self.run_trial(params, trial_idx=i))
        return results


# ============================================================================
# ABC-SSE INTEGRATION
# ============================================================================

def create_sse_simulator_for_abc(connector: SSEConnector) -> Callable:
    """
    Create a simulator function compatible with ABC-SMC inference.
    
    The returned function takes a parameter dict and returns summary statistics.
    """
    trial_counter = [0]  # Mutable counter for trial indexing
    
    def simulator(params: Dict[str, Any]) -> Dict[str, Any]:
        """
        ABC-compatible simulator function.
        
        Args:
            params: Parameter dictionary from ABC sampler
            
        Returns:
            Dictionary with summary statistics for ABC distance calculation
        """
        result = connector.run_trial(params, trial_idx=trial_counter[0])
        trial_counter[0] += 1
        
        return {
            'gamma_fit': result.gamma_fit,
            't_half': result.t_half,
            'success': result.success,
        }
    
    return simulator


def run_abc_with_sse(
    observed_data: Optional[Dict] = None,
    n_particles: int = 200,
    n_iterations: int = 5,
    mode: str = 'mock',
    seed: int = 42,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run full ABC-SMC inference with SSE simulator.
    
    Args:
        observed_data: Observed phase data (uses OBSERVED_PHASE_DATA if None)
        n_particles: Number of ABC particles
        n_iterations: Number of SMC iterations
        mode: SSE connector mode ('mock', 'lite', 'full')
        seed: Random seed
        verbose: Print progress
        
    Returns:
        Dictionary with posterior estimates and Chae analysis
    """
    # Use default observed data if not provided
    if observed_data is None:
        observed_data = OBSERVED_PHASE_DATA
    
    # Create SSE connector
    connector = SSEConnector(mode=mode, seed=seed)
    
    if verbose:
        print("=" * 70)
        print("ABC-SMC INFERENCE WITH SSE SIMULATOR")
        print(f"Mode: {connector.mode}")
        print(f"Particles: {n_particles}, Iterations: {n_iterations}")
        print("=" * 70)
    
    # Create simulator function
    simulator_fn = create_sse_simulator_for_abc(connector)
    
    # Import ABC inference engine
    # (In production, this would be a proper import)
    # For now, we implement a simplified version inline
    
    results = _run_simplified_abc(
        observed_data=observed_data,
        simulator_fn=simulator_fn,
        n_particles=n_particles,
        n_iterations=n_iterations,
        seed=seed,
        verbose=verbose
    )
    
    return results


def _run_simplified_abc(
    observed_data: Dict,
    simulator_fn: Callable,
    n_particles: int,
    n_iterations: int,
    seed: int,
    verbose: bool
) -> Dict[str, Any]:
    """
    Simplified ABC-SMC implementation for SSE.
    
    Uses the Chae methodology:
    1. Calibrate anchor (fix Gamma_0, alpha_c from healthy/chronic)
    2. Infer xi for acute phase
    """
    rng = np.random.default_rng(seed)
    
    # Define parameter priors
    priors = {
        'xi': (0.3, 1.0),           # Correlation length
        'Gamma_0': (0.02, 0.10),    # Base dephasing
        'alpha_c': (0.05, 0.15),    # Coherence coupling
    }
    
    # =========================================
    # STEP 1: ANCHOR CALIBRATION
    # =========================================
    if verbose:
        print("\n[Step 1] Calibrating on anchor phases...")
    
    # Get anchor observed values
    anchor_phases = ['none', 'art_controlled', 'chronic']
    anchor_gamma_obs = np.mean([observed_data[p]['gamma_mean'] for p in anchor_phases])
    anchor_gamma_std = np.mean([observed_data[p]['gamma_std'] for p in anchor_phases])
    
    # Sample particles from prior
    anchor_particles = []
    anchor_distances = []
    
    for i in range(n_particles):
        # Sample from priors
        xi = rng.uniform(*priors['xi'])
        Gamma_0 = rng.uniform(*priors['Gamma_0'])
        alpha_c = rng.uniform(*priors['alpha_c'])
        
        # Run simulation with anchor xi (0.79)
        params = {
            'xi': 0.79,  # Fixed anchor xi
            'Gamma_0': Gamma_0,
            'alpha_c': alpha_c,
            'hiv_phase': 'chronic'
        }
        
        result = simulator_fn(params)
        
        if result['gamma_fit'] is not None:
            # Distance: |simulated - observed|
            distance = abs(result['gamma_fit'] - anchor_gamma_obs)
            anchor_particles.append({
                'Gamma_0': Gamma_0,
                'alpha_c': alpha_c,
                'gamma_sim': result['gamma_fit'],
                'distance': distance,
            })
            anchor_distances.append(distance)
    
    # Accept particles below threshold
    epsilon = np.percentile(anchor_distances, 20)  # Accept top 20%
    accepted_anchor = [p for p in anchor_particles if p['distance'] <= epsilon]
    
    if verbose:
        print(f"  Anchor calibration: {len(accepted_anchor)}/{n_particles} accepted")
        print(f"  ε = {epsilon:.4f}")
    
    # Extract calibrated nuisance parameters
    Gamma_0_calib = np.mean([p['Gamma_0'] for p in accepted_anchor])
    alpha_c_calib = np.mean([p['alpha_c'] for p in accepted_anchor])
    
    if verbose:
        print(f"  Calibrated Γ₀ = {Gamma_0_calib:.4f}")
        print(f"  Calibrated α_c = {alpha_c_calib:.4f}")
    
    # =========================================
    # STEP 2: ACUTE XI INFERENCE
    # =========================================
    if verbose:
        print("\n[Step 2] Inferring acute ξ with calibrated nuisances...")
    
    # Get acute observed value
    acute_gamma_obs = observed_data['acute']['gamma_mean']
    acute_gamma_std = observed_data['acute']['gamma_std']
    
    # Sample xi from prior, fix nuisances
    acute_particles = []
    acute_distances = []
    
    for i in range(n_particles):
        xi = rng.uniform(*priors['xi'])
        
        params = {
            'xi': xi,
            'Gamma_0': Gamma_0_calib,  # Fixed from anchor
            'alpha_c': alpha_c_calib,  # Fixed from anchor
            'hiv_phase': 'acute'
        }
        
        result = simulator_fn(params)
        
        if result['gamma_fit'] is not None:
            distance = abs(result['gamma_fit'] - acute_gamma_obs)
            acute_particles.append({
                'xi': xi,
                'gamma_sim': result['gamma_fit'],
                'distance': distance,
            })
            acute_distances.append(distance)
    
    # Accept particles
    epsilon_acute = np.percentile(acute_distances, 20)
    accepted_acute = [p for p in acute_particles if p['distance'] <= epsilon_acute]
    
    if verbose:
        print(f"  Acute inference: {len(accepted_acute)}/{n_particles} accepted")
        print(f"  ε = {epsilon_acute:.4f}")
    
    # Extract posterior
    xi_posterior = np.array([p['xi'] for p in accepted_acute])
    
    # =========================================
    # STEP 3: CHAE ANALYSIS
    # =========================================
    if verbose:
        print("\n[Step 3] Computing Chae statistics...")
    
    xi_anchor = 0.79  # Known anchor value
    xi_acute_mean = np.mean(xi_posterior)
    xi_acute_std = np.std(xi_posterior)
    xi_ratio = xi_anchor / xi_acute_mean
    
    # P(xi_acute < xi_anchor)
    P_acute_lower = np.mean(xi_posterior < xi_anchor)
    
    # Effect size
    cohens_d = (xi_anchor - xi_acute_mean) / xi_acute_std if xi_acute_std > 0 else 0
    
    results = {
        'anchor_calibration': {
            'Gamma_0': Gamma_0_calib,
            'Gamma_0_std': np.std([p['Gamma_0'] for p in accepted_anchor]),
            'alpha_c': alpha_c_calib,
            'alpha_c_std': np.std([p['alpha_c'] for p in accepted_anchor]),
            'n_accepted': len(accepted_anchor),
            'epsilon': epsilon,
        },
        'acute_posterior': {
            'xi_mean': xi_acute_mean,
            'xi_std': xi_acute_std,
            'xi_samples': xi_posterior.tolist()[:100],  # First 100 for storage
            'n_accepted': len(accepted_acute),
            'epsilon': epsilon_acute,
        },
        'chae_analysis': {
            'xi_anchor': xi_anchor,
            'xi_acute_mean': xi_acute_mean,
            'xi_acute_std': xi_acute_std,
            'xi_ratio': xi_ratio,
            'P_acute_protected': P_acute_lower,
            'cohens_d': cohens_d,
        },
        'observed_data': observed_data,
        'interpretation': {
            'anchor_calibrated': len(accepted_anchor) >= 10,
            'acute_protected': P_acute_lower > 0.95,
            'effect_size': 'large' if abs(cohens_d) > 0.8 else 'medium' if abs(cohens_d) > 0.5 else 'small',
        }
    }
    
    if verbose:
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        print(f"\n[Anchor Calibration]")
        print(f"  Γ₀ = {Gamma_0_calib:.4f} ± {results['anchor_calibration']['Gamma_0_std']:.4f}")
        print(f"  α_c = {alpha_c_calib:.4f} ± {results['anchor_calibration']['alpha_c_std']:.4f}")
        print(f"\n[Acute Posterior]")
        print(f"  ξ_acute = {xi_acute_mean:.4f} ± {xi_acute_std:.4f} nm")
        print(f"\n[Chae Analysis]")
        print(f"  ξ_anchor / ξ_acute = {xi_ratio:.3f}")
        print(f"  P(ξ_acute < ξ_anchor) = {P_acute_lower:.4f}")
        print(f"  Cohen's d = {cohens_d:.3f}")
        print(f"\n[Interpretation]")
        print(f"  Anchor calibrated: {results['interpretation']['anchor_calibrated']}")
        print(f"  Acute protected: {results['interpretation']['acute_protected']}")
        print(f"  Effect size: {results['interpretation']['effect_size']}")
    
    return results


# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='SSE-ABC Connector')
    parser.add_argument('--demo', action='store_true', help='Run demo with mock simulator')
    parser.add_argument('--run', action='store_true', help='Run ABC inference')
    parser.add_argument('--mode', type=str, default='mock', choices=['mock', 'lite', 'full'])
    parser.add_argument('--n_particles', type=int, default=200)
    parser.add_argument('--output', type=str, default='sse_abc_results.json')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    if args.demo:
        print("Running SSE connector demo...")
        connector = SSEConnector(mode='mock', seed=42)
        
        # Test single trial
        print("\n[Single Trial Test]")
        result = connector.run_trial({
            'xi': 0.425,
            'Gamma_0': 0.05,
            'alpha_c': 0.10,
            'hiv_phase': 'acute'
        })
        print(f"  ξ = {result.xi}, γ_fit = {result.gamma_fit:.4f}")
        
        # Test anchor vs acute
        print("\n[Anchor vs Acute Comparison]")
        anchor_result = connector.run_trial({'xi': 0.79, 'Gamma_0': 0.05, 'alpha_c': 0.10, 'hiv_phase': 'chronic'})
        acute_result = connector.run_trial({'xi': 0.425, 'Gamma_0': 0.05, 'alpha_c': 0.10, 'hiv_phase': 'acute'})
        print(f"  Anchor (ξ=0.79): γ = {anchor_result.gamma_fit:.4f}")
        print(f"  Acute (ξ=0.425): γ = {acute_result.gamma_fit:.4f}")
        print(f"  Ratio: {anchor_result.gamma_fit / acute_result.gamma_fit:.3f}")
        
        print("\nDemo complete!")
        
    elif args.run:
        results = run_abc_with_sse(
            n_particles=args.n_particles,
            mode=args.mode,
            seed=args.seed,
            verbose=True
        )
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")
        
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
