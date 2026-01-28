"""
Approximate Bayesian Computation (ABC-SMC) for SSE Parameter Inference
======================================================================
PRIORITY 1: Highest impact - bypasses intractable likelihood for ξ estimation

Based on: Toni et al. (2009) J R Soc Interface
"ABC scheme for parameter inference and model selection in dynamical systems"

This replaces grid search with principled Bayesian inference for:
- Noise correlation length ξ
- Decoherence rate γ
- Phase-specific parameters

Impact: Provides posterior distributions, not point estimates
"""

import numpy as np
from typing import Dict, List, Tuple, Callable, Optional, Any
from dataclasses import dataclass
from scipy import stats
import json


@dataclass
class ABCParticle:
    """Single particle in ABC-SMC."""
    parameters: Dict[str, float]
    weight: float
    distance: float
    simulated_summary: Dict[str, float]


@dataclass
class ABCPosterior:
    """Posterior distribution from ABC-SMC."""
    particles: List[ABCParticle]
    acceptance_rate: float
    epsilon_final: float
    n_iterations: int
    
    def mean(self, param: str) -> float:
        weights = np.array([p.weight for p in self.particles])
        values = np.array([p.parameters[param] for p in self.particles])
        return np.average(values, weights=weights)
    
    def std(self, param: str) -> float:
        weights = np.array([p.weight for p in self.particles])
        values = np.array([p.parameters[param] for p in self.particles])
        mean = np.average(values, weights=weights)
        variance = np.average((values - mean)**2, weights=weights)
        return np.sqrt(variance)
    
    def hdi(self, param: str, prob: float = 0.95) -> Tuple[float, float]:
        """Highest density interval."""
        values = np.array([p.parameters[param] for p in self.particles])
        weights = np.array([p.weight for p in self.particles])
        # Weighted percentiles
        sorted_idx = np.argsort(values)
        values_sorted = values[sorted_idx]
        weights_sorted = weights[sorted_idx]
        cumsum = np.cumsum(weights_sorted)
        cumsum /= cumsum[-1]
        low_idx = np.searchsorted(cumsum, (1 - prob) / 2)
        high_idx = np.searchsorted(cumsum, 1 - (1 - prob) / 2)
        return (values_sorted[low_idx], values_sorted[high_idx])
    
    def to_dict(self) -> Dict[str, Any]:
        param_names = list(self.particles[0].parameters.keys())
        return {
            "n_particles": len(self.particles),
            "acceptance_rate": self.acceptance_rate,
            "epsilon_final": self.epsilon_final,
            "n_iterations": self.n_iterations,
            "posteriors": {
                param: {
                    "mean": self.mean(param),
                    "std": self.std(param),
                    "hdi_95": self.hdi(param, 0.95)
                }
                for param in param_names
            }
        }


class ABCSMCEngine:
    """
    ABC Sequential Monte Carlo for SSE parameter inference.
    
    Chae-style application:
    - Anchor regime (healthy/chronic): calibrate nuisance parameters
    - Anomaly regime (acute): infer ξ with calibrated nuisances
    """
    
    def __init__(self,
                 priors: Dict[str, Tuple[str, Dict]],
                 simulator: Callable,
                 observed_summary: Dict[str, float],
                 distance_fn: Optional[Callable] = None,
                 n_particles: int = 1000,
                 epsilon_schedule: Optional[List[float]] = None,
                 seed: int = 42):
        """
        Args:
            priors: Dict of {param_name: (distribution_type, params)}
                    e.g., {"xi": ("uniform", {"low": 0.3, "high": 1.0})}
            simulator: Function(params) -> summary_stats dict
            observed_summary: Summary statistics from real data
            distance_fn: Optional custom distance function
            n_particles: Number of particles to maintain
            epsilon_schedule: Decreasing tolerance schedule
        """
        self.priors = priors
        self.simulator = simulator
        self.observed_summary = observed_summary
        self.distance_fn = distance_fn or self._euclidean_distance
        self.n_particles = n_particles
        self.epsilon_schedule = epsilon_schedule or self._adaptive_schedule()
        self.rng = np.random.default_rng(seed)
        
    def _sample_prior(self, param_name: str) -> float:
        """Sample from prior distribution."""
        dist_type, params = self.priors[param_name]
        
        if dist_type == "uniform":
            return self.rng.uniform(params["low"], params["high"])
        elif dist_type == "normal":
            return self.rng.normal(params["mu"], params["sigma"])
        elif dist_type == "lognormal":
            return self.rng.lognormal(params["mu"], params["sigma"])
        elif dist_type == "beta":
            return self.rng.beta(params["a"], params["b"])
        else:
            raise ValueError(f"Unknown distribution: {dist_type}")
    
    def _prior_pdf(self, param_name: str, value: float) -> float:
        """Evaluate prior PDF."""
        dist_type, params = self.priors[param_name]
        
        if dist_type == "uniform":
            if params["low"] <= value <= params["high"]:
                return 1.0 / (params["high"] - params["low"])
            return 0.0
        elif dist_type == "normal":
            return stats.norm.pdf(value, params["mu"], params["sigma"])
        elif dist_type == "lognormal":
            if value <= 0:
                return 0.0
            return stats.lognorm.pdf(value, params["sigma"], scale=np.exp(params["mu"]))
        elif dist_type == "beta":
            if not (0 <= value <= 1):
                return 0.0
            return stats.beta.pdf(value, params["a"], params["b"])
        else:
            raise ValueError(f"Unknown distribution: {dist_type}")
    
    def _euclidean_distance(self, sim_summary: Dict[str, float], 
                            obs_summary: Dict[str, float]) -> float:
        """Normalized Euclidean distance between summary statistics."""
        total = 0.0
        for key in obs_summary:
            if key in sim_summary:
                obs_val = obs_summary[key]
                sim_val = sim_summary[key]
                # Normalize by observed value to make scale-invariant
                if abs(obs_val) > 1e-10:
                    total += ((sim_val - obs_val) / obs_val) ** 2
                else:
                    total += (sim_val - obs_val) ** 2
        return np.sqrt(total)
    
    def _adaptive_schedule(self, n_steps: int = 10) -> List[float]:
        """Generate adaptive epsilon schedule."""
        # Start with large tolerance, decrease geometrically
        return [np.inf] + [10.0 * (0.5 ** i) for i in range(n_steps)]
    
    def _perturb_particle(self, particle: ABCParticle, 
                          kernel_scale: float = 0.1) -> Dict[str, float]:
        """Perturb particle parameters using Gaussian kernel."""
        new_params = {}
        for param_name, value in particle.parameters.items():
            dist_type, prior_params = self.priors[param_name]
            
            # Scale perturbation by prior range
            if dist_type == "uniform":
                scale = (prior_params["high"] - prior_params["low"]) * kernel_scale
            else:
                scale = value * kernel_scale if value != 0 else kernel_scale
            
            new_value = self.rng.normal(value, scale)
            
            # Reflect at boundaries for uniform priors
            if dist_type == "uniform":
                low, high = prior_params["low"], prior_params["high"]
                while new_value < low or new_value > high:
                    if new_value < low:
                        new_value = 2 * low - new_value
                    if new_value > high:
                        new_value = 2 * high - new_value
            
            new_params[param_name] = new_value
        
        return new_params
    
    def _kernel_pdf(self, old_params: Dict[str, float], 
                    new_params: Dict[str, float],
                    kernel_scale: float = 0.1) -> float:
        """Evaluate transition kernel PDF."""
        pdf = 1.0
        for param_name in old_params:
            dist_type, prior_params = self.priors[param_name]
            
            if dist_type == "uniform":
                scale = (prior_params["high"] - prior_params["low"]) * kernel_scale
            else:
                old_val = old_params[param_name]
                scale = old_val * kernel_scale if old_val != 0 else kernel_scale
            
            pdf *= stats.norm.pdf(new_params[param_name], old_params[param_name], scale)
        
        return pdf
    
    def run(self, max_iterations: int = 20, 
            min_acceptance: float = 0.01,
            verbose: bool = True) -> ABCPosterior:
        """
        Run ABC-SMC algorithm.
        
        Returns:
            ABCPosterior with weighted particles approximating posterior
        """
        # Initialize from prior (t=0)
        if verbose:
            print("ABC-SMC: Initializing from prior...")
        
        particles = []
        n_attempts = 0
        epsilon = self.epsilon_schedule[0] if self.epsilon_schedule[0] != np.inf else 1e10
        
        while len(particles) < self.n_particles:
            n_attempts += 1
            
            # Sample from prior
            params = {name: self._sample_prior(name) for name in self.priors}
            
            # Simulate
            try:
                sim_summary = self.simulator(params)
            except Exception:
                continue
            
            # Accept all in first round (or use large epsilon)
            distance = self.distance_fn(sim_summary, self.observed_summary)
            
            if distance < epsilon or self.epsilon_schedule[0] == np.inf:
                particles.append(ABCParticle(
                    parameters=params,
                    weight=1.0 / self.n_particles,
                    distance=distance,
                    simulated_summary=sim_summary
                ))
        
        # Normalize weights
        total_weight = sum(p.weight for p in particles)
        for p in particles:
            p.weight /= total_weight
        
        if verbose:
            distances = [p.distance for p in particles]
            print(f"  Initial: {len(particles)} particles, "
                  f"distance range [{min(distances):.4f}, {max(distances):.4f}]")
        
        # SMC iterations
        for t, epsilon in enumerate(self.epsilon_schedule[1:], 1):
            if t > max_iterations:
                break
            
            if verbose:
                print(f"ABC-SMC iteration {t}, ε={epsilon:.4f}...")
            
            new_particles = []
            n_accepted = 0
            n_proposed = 0
            
            # Adaptive epsilon: use quantile of current distances
            current_distances = np.array([p.distance for p in particles])
            epsilon = np.percentile(current_distances, 50)  # Median
            
            while len(new_particles) < self.n_particles:
                n_proposed += 1
                
                if n_proposed > self.n_particles * 1000:
                    if verbose:
                        print(f"  Warning: acceptance rate too low, stopping early")
                    break
                
                # Sample particle proportional to weight
                weights = np.array([p.weight for p in particles])
                idx = self.rng.choice(len(particles), p=weights)
                old_particle = particles[idx]
                
                # Perturb
                new_params = self._perturb_particle(old_particle)
                
                # Check prior support
                prior_prob = 1.0
                for name, value in new_params.items():
                    prior_prob *= self._prior_pdf(name, value)
                if prior_prob == 0:
                    continue
                
                # Simulate
                try:
                    sim_summary = self.simulator(new_params)
                except Exception:
                    continue
                
                # Distance check
                distance = self.distance_fn(sim_summary, self.observed_summary)
                if distance >= epsilon:
                    continue
                
                # Calculate importance weight
                numerator = prior_prob
                denominator = sum(
                    p.weight * self._kernel_pdf(p.parameters, new_params)
                    for p in particles
                )
                
                if denominator > 0:
                    weight = numerator / denominator
                else:
                    weight = 0.0
                
                new_particles.append(ABCParticle(
                    parameters=new_params,
                    weight=weight,
                    distance=distance,
                    simulated_summary=sim_summary
                ))
                n_accepted += 1
            
            if len(new_particles) == 0:
                if verbose:
                    print(f"  No particles accepted at ε={epsilon:.4f}, using previous")
                break
            
            # Normalize weights
            total_weight = sum(p.weight for p in new_particles)
            for p in new_particles:
                p.weight /= total_weight
            
            particles = new_particles
            acceptance_rate = n_accepted / n_proposed if n_proposed > 0 else 0
            
            if verbose:
                distances = [p.distance for p in particles]
                print(f"  Accepted {len(particles)} particles, "
                      f"rate={acceptance_rate:.3f}, "
                      f"distance range [{min(distances):.4f}, {max(distances):.4f}]")
            
            if acceptance_rate < min_acceptance:
                if verbose:
                    print(f"  Acceptance rate below {min_acceptance}, stopping")
                break
        
        return ABCPosterior(
            particles=particles,
            acceptance_rate=acceptance_rate if 'acceptance_rate' in dir() else 1.0,
            epsilon_final=epsilon,
            n_iterations=t if 't' in dir() else 1
        )


# ============ SSE-SPECIFIC IMPLEMENTATION ============

class SSEABCInference:
    """
    ABC inference specifically for SSE noise decorrelation model.
    
    Chae-style workflow:
    1. Calibrate on anchor (healthy/chronic) to constrain nuisance params
    2. Infer ξ on anomaly (acute) with constrained nuisances
    """
    
    # Phase-specific priors from manuscript
    PHASE_XI_PRIORS = {
        'anchor': ('uniform', {'low': 0.6, 'high': 1.0}),   # healthy/chronic
        'acute': ('uniform', {'low': 0.3, 'high': 0.6}),    # acute (protected)
    }
    
    def __init__(self, 
                 observed_data: Dict[str, Dict[str, float]],
                 simulator_fn: Callable,
                 seed: int = 42):
        """
        Args:
            observed_data: {phase: {gamma_mean, gamma_std, t_half_mean, ...}}
            simulator_fn: Function(params) -> {gamma_fit, t_half, ...}
        """
        self.observed_data = observed_data
        self.simulator_fn = simulator_fn
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
    def _make_summary_stats(self, gamma_values: List[float]) -> Dict[str, float]:
        """Compute summary statistics from simulated γ values."""
        arr = np.array(gamma_values)
        return {
            'gamma_mean': np.mean(arr),
            'gamma_std': np.std(arr),
            'gamma_median': np.median(arr),
            'gamma_q25': np.percentile(arr, 25),
            'gamma_q75': np.percentile(arr, 75),
        }
    
    def calibrate_anchor(self, 
                         n_particles: int = 500,
                         n_sims_per_particle: int = 10) -> ABCPosterior:
        """
        Step 1: Calibrate nuisance parameters on anchor regime.
        
        This constrains Gamma_0, alpha_c, and anchor ξ.
        """
        # Pool anchor observations
        anchor_phases = ['none', 'art_controlled', 'chronic']
        anchor_gammas = []
        for phase in anchor_phases:
            if phase in self.observed_data:
                obs = self.observed_data[phase]
                # Simulate from observed distribution
                n = obs.get('n_trajs', 10)
                samples = self.rng.normal(obs['gamma_mean'], obs['gamma_std'], n)
                anchor_gammas.extend(samples)
        
        observed_summary = self._make_summary_stats(anchor_gammas)
        
        # Priors for anchor calibration
        priors = {
            'xi': self.PHASE_XI_PRIORS['anchor'],
            'Gamma_0': ('uniform', {'low': 0.02, 'high': 0.10}),
            'alpha_c': ('uniform', {'low': 0.05, 'high': 0.15}),
        }
        
        def simulator(params):
            gammas = []
            for _ in range(n_sims_per_particle):
                result = self.simulator_fn({
                    'corr_length_xi': params['xi'],
                    'Gamma_0': params['Gamma_0'],
                    'alpha_c': params['alpha_c'],
                    'hiv_phase': 'chronic',  # Use chronic as anchor representative
                })
                if result.get('gamma_fit') is not None:
                    gammas.append(result['gamma_fit'])
            
            if len(gammas) < 3:
                raise ValueError("Insufficient simulations")
            return self._make_summary_stats(gammas)
        
        engine = ABCSMCEngine(
            priors=priors,
            simulator=simulator,
            observed_summary=observed_summary,
            n_particles=n_particles,
            seed=self.seed
        )
        
        return engine.run(verbose=True)
    
    def infer_acute_xi(self,
                       anchor_posterior: ABCPosterior,
                       n_particles: int = 500,
                       n_sims_per_particle: int = 10) -> ABCPosterior:
        """
        Step 2: Infer acute ξ with nuisance parameters fixed from anchor.
        
        Key Chae insight: Constraining nuisances on anchor makes
        anomaly (acute) inference more robust.
        """
        if 'acute' not in self.observed_data:
            raise ValueError("No acute phase data")
        
        acute_obs = self.observed_data['acute']
        observed_summary = {
            'gamma_mean': acute_obs['gamma_mean'],
            'gamma_std': acute_obs['gamma_std'],
        }
        
        # Fix nuisance parameters at anchor posterior means
        fixed_Gamma_0 = anchor_posterior.mean('Gamma_0')
        fixed_alpha_c = anchor_posterior.mean('alpha_c')
        
        # Only infer ξ for acute
        priors = {
            'xi': self.PHASE_XI_PRIORS['acute'],
        }
        
        def simulator(params):
            gammas = []
            for _ in range(n_sims_per_particle):
                result = self.simulator_fn({
                    'corr_length_xi': params['xi'],
                    'Gamma_0': fixed_Gamma_0,  # Fixed from anchor
                    'alpha_c': fixed_alpha_c,  # Fixed from anchor
                    'hiv_phase': 'acute',
                })
                if result.get('gamma_fit') is not None:
                    gammas.append(result['gamma_fit'])
            
            if len(gammas) < 3:
                raise ValueError("Insufficient simulations")
            return self._make_summary_stats(gammas)
        
        engine = ABCSMCEngine(
            priors=priors,
            simulator=simulator,
            observed_summary=observed_summary,
            n_particles=n_particles,
            seed=self.seed + 1000  # Different seed for acute
        )
        
        return engine.run(verbose=True)
    
    def run_chae_inference(self, n_particles: int = 500) -> Dict[str, Any]:
        """
        Full Chae-style inference pipeline.
        
        Returns:
            {
                'anchor_posterior': {...},
                'acute_posterior': {...},
                'xi_comparison': {...},
                'P_acute_protected': float,
            }
        """
        print("=" * 60)
        print("CHAE-STYLE ABC INFERENCE FOR SSE MODEL")
        print("=" * 60)
        
        print("\n[STEP 1] Calibrating on anchor regime (healthy/chronic)...")
        anchor_post = self.calibrate_anchor(n_particles=n_particles)
        
        print("\n[STEP 2] Inferring acute ξ with constrained nuisances...")
        acute_post = self.infer_acute_xi(anchor_post, n_particles=n_particles)
        
        # Compare posteriors
        xi_anchor_mean = anchor_post.mean('xi')
        xi_anchor_std = anchor_post.std('xi')
        xi_acute_mean = acute_post.mean('xi')
        xi_acute_std = acute_post.std('xi')
        
        # P(ξ_acute < ξ_anchor) via Monte Carlo
        anchor_samples = [p.parameters['xi'] for p in anchor_post.particles]
        acute_samples = [p.parameters['xi'] for p in acute_post.particles]
        
        n_mc = 10000
        rng = np.random.default_rng(self.seed)
        anchor_draws = rng.choice(anchor_samples, n_mc, replace=True)
        acute_draws = rng.choice(acute_samples, n_mc, replace=True)
        p_protected = np.mean(acute_draws < anchor_draws)
        
        # Effect size
        pooled_std = np.sqrt((xi_anchor_std**2 + xi_acute_std**2) / 2)
        cohens_d = (xi_anchor_mean - xi_acute_mean) / pooled_std
        
        results = {
            'anchor_posterior': anchor_post.to_dict(),
            'acute_posterior': acute_post.to_dict(),
            'xi_comparison': {
                'xi_anchor_mean': xi_anchor_mean,
                'xi_anchor_std': xi_anchor_std,
                'xi_anchor_hdi95': anchor_post.hdi('xi'),
                'xi_acute_mean': xi_acute_mean,
                'xi_acute_std': xi_acute_std,
                'xi_acute_hdi95': acute_post.hdi('xi'),
                'xi_ratio': xi_anchor_mean / xi_acute_mean,
                'cohens_d': cohens_d,
            },
            'chae_metrics': {
                'P_acute_protected': p_protected,
                'anchor_calibrated': True,
                'nuisance_Gamma_0': anchor_post.mean('Gamma_0'),
                'nuisance_alpha_c': anchor_post.mean('alpha_c'),
            }
        }
        
        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)
        print(f"Anchor ξ: {xi_anchor_mean:.4f} ± {xi_anchor_std:.4f}")
        print(f"Acute ξ:  {xi_acute_mean:.4f} ± {xi_acute_std:.4f}")
        print(f"ξ ratio (anchor/acute): {xi_anchor_mean/xi_acute_mean:.3f}")
        print(f"Cohen's d: {cohens_d:.3f}")
        print(f"P(ξ_acute < ξ_anchor): {p_protected:.4f}")
        
        return results


# ============ STANDALONE DEMO ============

def demo_abc_smc():
    """Demonstrate ABC-SMC with synthetic data."""
    print("ABC-SMC Demo with Synthetic SSE Data")
    print("=" * 50)
    
    # Synthetic observed data (from your JSON)
    observed_data = {
        'none': {'gamma_mean': 1.300, 'gamma_std': 0.136, 'n_trajs': 12},
        'art_controlled': {'gamma_mean': 1.308, 'gamma_std': 0.133, 'n_trajs': 12},
        'chronic': {'gamma_mean': 1.307, 'gamma_std': 0.132, 'n_trajs': 12},
        'acute': {'gamma_mean': 1.244, 'gamma_std': 0.130, 'n_trajs': 12},
    }
    
    # Simple synthetic simulator (replace with actual SSE)
    def mock_simulator(params):
        rng = np.random.default_rng()
        xi = params.get('corr_length_xi', 0.8)
        G0 = params.get('Gamma_0', 0.05)
        alpha = params.get('alpha_c', 0.1)
        
        # Mock relationship: γ ∝ G0 * (1 + alpha) / sqrt(xi)
        gamma_base = G0 * (1 + alpha) / np.sqrt(xi) * 20  # Scale factor
        gamma_fit = rng.normal(gamma_base, 0.1)
        
        return {
            'gamma_fit': max(0.01, gamma_fit),
            't_half': np.log(2) / max(0.01, gamma_fit)
        }
    
    # Run inference
    inference = SSEABCInference(
        observed_data=observed_data,
        simulator_fn=mock_simulator,
        seed=42
    )
    
    results = inference.run_chae_inference(n_particles=200)
    
    # Save results
    with open('abc_smc_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to abc_smc_results.json")
    return results


if __name__ == "__main__":
    demo_abc_smc()
