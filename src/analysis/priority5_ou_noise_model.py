"""
Ornstein-Uhlenbeck Noise Model for HIV Decoherence
===================================================
PRIORITY 5: Medium-high impact - adds temporal correlation to noise

Based on: Scientific Reports (2024) "Mimicking classical noise in ion channels 
          by quantum decoherence"
          
The OU process provides:
- Temporal correlation (memory) in noise
- Mean-reversion (biological homeostasis)
- Maps to quantum bath models (Spin-Boson)

Impact: More realistic dephasing dynamics with correlation time τ
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
from scipy import linalg, integrate
import json


@dataclass
class OUParameters:
    """Ornstein-Uhlenbeck process parameters."""
    theta: float      # Mean reversion rate (1/correlation time)
    mu: float         # Long-term mean
    sigma: float      # Volatility (noise amplitude)
    
    @property
    def correlation_time(self) -> float:
        """Correlation time τ = 1/θ."""
        return 1.0 / self.theta if self.theta > 0 else float('inf')
    
    @property
    def stationary_variance(self) -> float:
        """Stationary variance = σ²/(2θ)."""
        return self.sigma**2 / (2 * self.theta) if self.theta > 0 else float('inf')
    
    @property
    def stationary_std(self) -> float:
        """Stationary standard deviation."""
        return np.sqrt(self.stationary_variance)


class OrnsteinUhlenbeckProcess:
    """
    Ornstein-Uhlenbeck stochastic process.
    
    dX(t) = θ(μ - X(t))dt + σdW(t)
    
    where:
    - θ: mean reversion rate
    - μ: long-term mean
    - σ: volatility
    - W(t): Wiener process
    
    Solution:
    X(t) = X(0)e^{-θt} + μ(1 - e^{-θt}) + σ∫₀ᵗ e^{-θ(t-s)}dW(s)
    """
    
    def __init__(self, params: OUParameters, seed: int = 42):
        self.params = params
        self.rng = np.random.default_rng(seed)
        
    def simulate(self, 
                 X0: float,
                 t_final: float,
                 dt: float,
                 n_paths: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate OU process using exact discretization.
        
        Returns:
            times: (n_steps,) array
            paths: (n_paths, n_steps) array
        """
        theta = self.params.theta
        mu = self.params.mu
        sigma = self.params.sigma
        
        n_steps = int(t_final / dt) + 1
        times = np.linspace(0, t_final, n_steps)
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = X0
        
        # Exact discretization coefficients
        exp_theta_dt = np.exp(-theta * dt)
        
        if theta > 0:
            var_dt = (sigma**2 / (2 * theta)) * (1 - np.exp(-2 * theta * dt))
        else:
            var_dt = sigma**2 * dt
        
        std_dt = np.sqrt(var_dt)
        
        # Simulate
        for i in range(1, n_steps):
            # Exact update formula
            paths[:, i] = (paths[:, i-1] * exp_theta_dt + 
                          mu * (1 - exp_theta_dt) +
                          std_dt * self.rng.standard_normal(n_paths))
        
        return times, paths
    
    def correlation_function(self, tau: np.ndarray) -> np.ndarray:
        """
        Autocorrelation function C(τ) = <X(t)X(t+τ)> - μ².
        
        For OU: C(τ) = (σ²/2θ) * exp(-θ|τ|)
        """
        theta = self.params.theta
        sigma = self.params.sigma
        
        return (sigma**2 / (2 * theta)) * np.exp(-theta * np.abs(tau))
    
    def power_spectrum(self, omega: np.ndarray) -> np.ndarray:
        """
        Power spectral density S(ω) (Fourier transform of C(τ)).
        
        For OU: S(ω) = σ²/(θ² + ω²)
        """
        theta = self.params.theta
        sigma = self.params.sigma
        
        return sigma**2 / (theta**2 + omega**2)


class OUDephasingModel:
    """
    Quantum dephasing model with OU noise bath.
    
    The dephasing rate γ(t) becomes time-dependent:
    γ(t) = γ_0 * (1 + η(t))
    
    where η(t) follows an OU process.
    
    This captures:
    - Baseline dephasing (γ_0)
    - Fluctuating environment (OU noise)
    - Temporal correlations in bath
    """
    
    def __init__(self,
                 gamma_0: float = 0.05,           # Base dephasing rate
                 xi: float = 0.5,                  # Correlation length
                 ou_theta: float = 1.0,            # OU mean reversion (1/ps)
                 ou_sigma: float = 0.1,            # OU volatility
                 seed: int = 42):
        
        self.gamma_0 = gamma_0
        self.xi = xi
        
        # OU parameters for dephasing fluctuations
        self.ou_params = OUParameters(
            theta=ou_theta,
            mu=0.0,           # Mean fluctuation is zero
            sigma=ou_sigma
        )
        
        self.ou_process = OrnsteinUhlenbeckProcess(self.ou_params, seed)
        self.rng = np.random.default_rng(seed)
        
    def simulate_coherence_decay(self,
                                  t_final: float = 100.0,
                                  dt: float = 0.1,
                                  n_trials: int = 100) -> Dict[str, np.ndarray]:
        """
        Simulate coherence decay with OU-modulated dephasing.
        
        ρ_12(t) = ρ_12(0) * exp(-∫₀ᵗ γ(s) ds)
        
        where γ(t) = γ_0 * (1 + η(t)) / ξ
        """
        # Simulate OU paths for dephasing modulation
        times, ou_paths = self.ou_process.simulate(
            X0=0.0, t_final=t_final, dt=dt, n_paths=n_trials
        )
        
        # Compute time-dependent dephasing rate
        # γ(t) = γ_0 * (1 + η(t)) / ξ
        gamma_t = self.gamma_0 * (1 + ou_paths) / self.xi
        gamma_t = np.maximum(gamma_t, 0)  # Ensure non-negative
        
        # Integrate to get decay exponent
        # ∫₀ᵗ γ(s) ds ≈ cumulative sum * dt
        integral_gamma = np.cumsum(gamma_t, axis=1) * dt
        
        # Coherence decay
        coherence = np.exp(-integral_gamma)
        
        # Fit effective decay rate for each trial
        fitted_gammas = []
        for i in range(n_trials):
            # Fit exponential: coherence = exp(-γ_eff * t)
            # log(coherence) = -γ_eff * t
            log_coh = np.log(np.maximum(coherence[i], 1e-20))
            
            # Linear fit for γ_eff
            valid = coherence[i] > 1e-10
            if np.sum(valid) > 10:
                slope, _ = np.polyfit(times[valid], log_coh[valid], 1)
                fitted_gammas.append(-slope)
            else:
                fitted_gammas.append(self.gamma_0 / self.xi)
        
        return {
            'times': times,
            'coherence_mean': np.mean(coherence, axis=0),
            'coherence_std': np.std(coherence, axis=0),
            'coherence_trials': coherence,
            'gamma_t_mean': np.mean(gamma_t, axis=0),
            'gamma_t_std': np.std(gamma_t, axis=0),
            'fitted_gammas': np.array(fitted_gammas),
            'gamma_fit_mean': np.mean(fitted_gammas),
            'gamma_fit_std': np.std(fitted_gammas),
            't_half': np.log(2) / np.mean(fitted_gammas),
        }


class HIVPhaseOUModel:
    """
    Phase-specific HIV model with OU dephasing.
    
    Different phases have different:
    - Base correlation length (ξ)
    - OU parameters (correlation time, volatility)
    
    This captures that acute phase may have:
    - Different ξ (protection)
    - Different noise dynamics (inflammation-related)
    """
    
    # Phase-specific parameters from your manuscript
    PHASE_PARAMS = {
        'none': {
            'xi': 0.790,
            'ou_theta': 1.0,    # Fast fluctuations (healthy)
            'ou_sigma': 0.08,
        },
        'art_controlled': {
            'xi': 0.790,
            'ou_theta': 1.0,
            'ou_sigma': 0.08,
        },
        'chronic': {
            'xi': 0.790,
            'ou_theta': 0.8,    # Slightly slower
            'ou_sigma': 0.10,
        },
        'acute': {
            'xi': 0.425,        # Neuroprotective!
            'ou_theta': 0.5,    # Slower fluctuations
            'ou_sigma': 0.15,   # Higher volatility (inflammation)
        },
    }
    
    def __init__(self, 
                 gamma_0: float = 0.05,
                 seed: int = 42):
        self.gamma_0 = gamma_0
        self.seed = seed
        
    def simulate_phase(self,
                       phase: str,
                       t_final: float = 100.0,
                       dt: float = 0.1,
                       n_trials: int = 100) -> Dict[str, Any]:
        """
        Simulate dephasing for a specific HIV phase.
        """
        if phase not in self.PHASE_PARAMS:
            raise ValueError(f"Unknown phase: {phase}")
        
        params = self.PHASE_PARAMS[phase]
        
        model = OUDephasingModel(
            gamma_0=self.gamma_0,
            xi=params['xi'],
            ou_theta=params['ou_theta'],
            ou_sigma=params['ou_sigma'],
            seed=self.seed
        )
        
        results = model.simulate_coherence_decay(
            t_final=t_final, dt=dt, n_trials=n_trials
        )
        
        results['phase'] = phase
        results['xi'] = params['xi']
        results['ou_params'] = params
        
        return results
    
    def compare_phases(self,
                       phases: List[str] = None,
                       t_final: float = 100.0,
                       n_trials: int = 100) -> Dict[str, Any]:
        """
        Compare dephasing across phases (Chae-style analysis).
        """
        phases = phases or list(self.PHASE_PARAMS.keys())
        
        results = {}
        for phase in phases:
            print(f"  Simulating {phase}...")
            results[phase] = self.simulate_phase(
                phase, t_final=t_final, n_trials=n_trials
            )
        
        # Chae analysis: anchor vs anomaly
        anchor_phases = ['none', 'art_controlled', 'chronic']
        anchor_gammas = []
        for p in anchor_phases:
            if p in results:
                anchor_gammas.extend(results[p]['fitted_gammas'])
        
        acute_gammas = results.get('acute', {}).get('fitted_gammas', [])
        
        # Statistics
        anchor_mean = np.mean(anchor_gammas) if anchor_gammas else 0
        anchor_std = np.std(anchor_gammas) if anchor_gammas else 0
        acute_mean = np.mean(acute_gammas) if len(acute_gammas) > 0 else 0
        acute_std = np.std(acute_gammas) if len(acute_gammas) > 0 else 0
        
        # P(γ_acute < γ_anchor) via bootstrap
        n_boot = 10000
        rng = np.random.default_rng(self.seed)
        if len(anchor_gammas) > 0 and len(acute_gammas) > 0:
            anchor_draws = rng.choice(anchor_gammas, n_boot, replace=True)
            acute_draws = rng.choice(acute_gammas, n_boot, replace=True)
            p_acute_lower = np.mean(acute_draws < anchor_draws)
        else:
            p_acute_lower = 0.5
        
        # Effect size
        pooled_std = np.sqrt((anchor_std**2 + acute_std**2) / 2) if (anchor_std + acute_std) > 0 else 1
        cohens_d = (anchor_mean - acute_mean) / pooled_std
        
        return {
            'phase_results': {p: {
                'gamma_mean': r['gamma_fit_mean'],
                'gamma_std': r['gamma_fit_std'],
                't_half': r['t_half'],
                'xi': r['xi'],
            } for p, r in results.items()},
            'chae_analysis': {
                'anchor_gamma_mean': anchor_mean,
                'anchor_gamma_std': anchor_std,
                'acute_gamma_mean': acute_mean,
                'acute_gamma_std': acute_std,
                'gamma_ratio': anchor_mean / acute_mean if acute_mean > 0 else float('inf'),
                'xi_ratio': self.PHASE_PARAMS['chronic']['xi'] / self.PHASE_PARAMS['acute']['xi'],
                'P_acute_protected': p_acute_lower,
                'cohens_d': cohens_d,
            },
            'interpretation': {
                'acute_protected': p_acute_lower > 0.95,
                'direction_correct': acute_mean < anchor_mean,
                'effect_size': 'large' if abs(cohens_d) > 0.8 else 'medium' if abs(cohens_d) > 0.5 else 'small',
            },
            'full_results': results,
        }


class SpinBosonMapping:
    """
    Map OU noise model to Spin-Boson quantum model.
    
    The Spin-Boson model describes a two-level system coupled to a 
    bath of harmonic oscillators. The bath spectral density J(ω)
    determines the system-bath coupling.
    
    For OU noise with correlation time τ = 1/θ:
    J(ω) = (λ²/ω_c) * ω * exp(-ω/ω_c)  [Ohmic with cutoff]
    
    where ω_c ~ θ (bath cutoff frequency ~ OU rate)
    """
    
    @staticmethod
    def ou_to_spectral_density(ou_params: OUParameters,
                               lambda_coupling: float = 0.1) -> Callable:
        """
        Convert OU parameters to bath spectral density.
        
        Args:
            ou_params: OU process parameters
            lambda_coupling: System-bath coupling strength
            
        Returns:
            J(ω): Spectral density function
        """
        omega_c = ou_params.theta  # Cutoff frequency ~ mean reversion rate
        
        def J(omega):
            # Ohmic spectral density with exponential cutoff
            return (lambda_coupling**2 / omega_c) * omega * np.exp(-omega / omega_c)
        
        return J
    
    @staticmethod
    def spectral_density_to_dephasing(J: Callable,
                                       temperature: float = 310.0) -> float:
        """
        Calculate dephasing rate from spectral density.
        
        γ = (1/ℏ²) * ∫₀^∞ J(ω) * coth(ℏω/2kT) * dω
        
        At high T: coth(x) ≈ 1/x, so γ ∝ kT ∫ J(ω)/ω dω
        """
        k_B = 1.38e-23  # J/K
        hbar = 1.05e-34  # J·s
        
        kT = k_B * temperature
        
        # High-T approximation
        def integrand(omega):
            if omega < 1e-15:
                return 0
            return J(omega) * (kT / (hbar * omega))
        
        # Numerical integration
        from scipy.integrate import quad
        result, _ = quad(integrand, 1e-12, 100, limit=100)
        
        gamma = result / hbar**2
        
        return gamma


def demo_ou_dephasing():
    """Demonstrate OU dephasing model for HIV phases."""
    print("=" * 70)
    print("ORNSTEIN-UHLENBECK DEPHASING MODEL FOR HIV")
    print("=" * 70)
    
    # Create phase model
    model = HIVPhaseOUModel(gamma_0=0.05, seed=42)
    
    print("\n[1] Simulating all phases with OU noise...")
    results = model.compare_phases(n_trials=100)
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print("\n[PHASE-SPECIFIC RESULTS]")
    print(f"{'Phase':<20s} {'γ_mean':<12s} {'γ_std':<12s} {'t_half (ps)':<12s} {'ξ (nm)'}")
    print("-" * 68)
    for phase, data in results['phase_results'].items():
        print(f"{phase:<20s} {data['gamma_mean']:<12.4f} {data['gamma_std']:<12.4f} "
              f"{data['t_half']:<12.2f} {data['xi']}")
    
    print("\n[CHAE ANALYSIS]")
    chae = results['chae_analysis']
    print(f"  Anchor γ: {chae['anchor_gamma_mean']:.4f} ± {chae['anchor_gamma_std']:.4f}")
    print(f"  Acute γ:  {chae['acute_gamma_mean']:.4f} ± {chae['acute_gamma_std']:.4f}")
    print(f"  γ ratio (anchor/acute): {chae['gamma_ratio']:.3f}")
    print(f"  ξ ratio (chronic/acute): {chae['xi_ratio']:.3f}")
    print(f"  P(γ_acute < γ_anchor): {chae['P_acute_protected']:.4f}")
    print(f"  Cohen's d: {chae['cohens_d']:.3f}")
    
    print("\n[INTERPRETATION]")
    interp = results['interpretation']
    print(f"  Acute protected: {interp['acute_protected']}")
    print(f"  Direction correct: {interp['direction_correct']}")
    print(f"  Effect size: {interp['effect_size']}")
    
    # Single phase detailed analysis
    print("\n[2] Detailed acute phase analysis...")
    acute = results['full_results']['acute']
    
    print(f"  Coherence half-life: {acute['t_half']:.2f} ps")
    print(f"  OU correlation time: {1/acute['ou_params']['ou_theta']:.2f} ps")
    print(f"  γ(t) fluctuation range: {acute['gamma_t_mean'][50]:.4f} ± {acute['gamma_t_std'][50]:.4f}")
    
    # Save results
    # Convert numpy arrays for JSON
    def convert_for_json(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(v) for v in obj]
        return obj
    
    save_results = {
        'phase_results': results['phase_results'],
        'chae_analysis': results['chae_analysis'],
        'interpretation': results['interpretation'],
    }
    
    with open('ou_dephasing_results.json', 'w') as f:
        json.dump(convert_for_json(save_results), f, indent=2)
    
    print(f"\nResults saved to ou_dephasing_results.json")
    return results


if __name__ == "__main__":
    demo_ou_dephasing()
