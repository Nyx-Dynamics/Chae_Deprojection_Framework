#!/usr/bin/env python3
"""
Unified Configuration for Chae Deprojection Framework
======================================================

Calibrated parameters from:
- HIV Noise Decorrelation manuscript (ξ values)
- Algorithmic Bias Epidemiology cascade model

SSE (Stochastic Schrodinger Equation) configuration with
proper anchor calibration as per Chae methodology.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

# =============================================================================
# SSE PHASE SWEEP DATA (From step1_sse_data.py)
# =============================================================================

# Actual γ (decoherence rate) values from SSE phase sweep simulations
SSE_PHASE_DATA = {
    "none": {"gamma": 1.300, "gamma_sd": 0.136, "t_half": 0.538, "n": 12},
    "art_controlled": {"gamma": 1.308, "gamma_sd": 0.133, "t_half": 0.535, "n": 12},
    "chronic": {"gamma": 1.307, "gamma_sd": 0.132, "t_half": 0.535, "n": 12},
    "acute": {"gamma": 1.244, "gamma_sd": 0.130, "t_half": 0.563, "n": 12},
}

# KEY FINDING:
# - Anchor (none/ART/chronic): γ ≈ 1.305 (cluster together)
# - Anomaly (acute): γ = 1.244 (LOWER = more protected)
# - Direction is CORRECT per noise decorrelation hypothesis

# =============================================================================
# CHAE ANCHOR IDENTIFICATION (From step2_anchor_id.py)
# =============================================================================

ANCHOR_PHASES = ['none', 'art_controlled', 'chronic']  # "Newtonian regime"
ANOMALY_PHASE = 'acute'  # "MOND regime" - the anomaly to test

# Pooled anchor statistics
ANCHOR_GAMMA = 1.305  # Mean of [1.300, 1.308, 1.307]
ANCHOR_GAMMA_SD = 0.077  # Pooled SD
ANOMALY_GAMMA = 1.244
ANOMALY_GAMMA_SD = 0.130

# Effect sizes
DELTA_GAMMA = ANCHOR_GAMMA - ANOMALY_GAMMA  # = 0.061
GAMMA_RATIO = ANCHOR_GAMMA / ANOMALY_GAMMA  # = 1.049 (5% effect)

# =============================================================================
# SSE DEPHASING CONFIGURATION (Calibrated)
# =============================================================================

# Current SSE config (inferred from existing codebase):
SSE_CONFIG_DEFAULT = {
    'corr_length_xi': (0.4, 1.2),  # Range available
    'phase_effect': 'subtle',       # ~5% difference
}

# Recommended calibration from manuscript values:
SSE_CONFIG_CALIBRATED = {
    'corr_length_xi': {
        'acute': 0.425,    # From manuscript - anomaly regime
        'chronic': 0.790,  # From manuscript - partial anchor
        'anchor': 0.797,   # Healthy controls - full anchor
    },
    'calibrate_gamma_to_xi': True,  # Force SSE γ to track ξ
    # NEW: Calibrated γ values from SSE phase sweep
    'gamma': {
        'anchor': ANCHOR_GAMMA,      # 1.305
        'anchor_sd': ANCHOR_GAMMA_SD,  # 0.077
        'anomaly': ANOMALY_GAMMA,    # 1.244
        'anomaly_sd': ANOMALY_GAMMA_SD,  # 0.130
    },
}


@dataclass
class DephasingConfig:
    """SSE dephasing configuration with Chae-style anchor calibration"""

    # Correlation length ξ (nm) by HIV phase
    xi_acute: float = 0.425      # Anomaly regime (protection)
    xi_chronic: float = 0.790    # Partial anchor
    xi_healthy: float = 0.797    # Full anchor (reference)

    # Dephasing rate calibration
    calibrate_gamma_to_xi: bool = True
    gamma_base: float = 0.05     # Base dephasing rate

    # Model selection
    dephasing_model: str = 'SSE_correlated'  # 'none', 'SSE_local', 'SSE_correlated'

    # Monte Carlo settings
    n_mc_samples: int = 10000
    rng_seed: int = 42

    def get_xi_for_phase(self, phase: str) -> float:
        """Get calibrated ξ value for HIV phase"""
        xi_map = {
            'acute': self.xi_acute,
            'chronic': self.xi_chronic,
            'healthy': self.xi_healthy,
            'anchor': self.xi_healthy,  # Anchor = healthy
            'art_controlled': self.xi_chronic,  # ART ~ chronic
            'none': self.xi_healthy,
        }
        return xi_map.get(phase, self.xi_healthy)

    def get_gamma_for_xi(self, xi: float) -> float:
        """
        Compute dephasing rate γ calibrated to correlation length ξ.

        γ ∝ 1/ξ (shorter correlation -> faster dephasing)
        """
        if not self.calibrate_gamma_to_xi:
            return self.gamma_base

        # Calibrate γ relative to healthy anchor
        return self.gamma_base * (self.xi_healthy / xi)


# =============================================================================
# ALGORITHMIC BIAS CONFIGURATION (From JSON results)
# =============================================================================

@dataclass
class BiasConfig:
    """Algorithmic bias simulation configuration"""

    # Reference rates (from algorithmic_bias_barrier_results.json)
    reference_opportunity: float = 0.078

    # Simulation settings
    n_individuals: int = 100000
    n_simulations: int = 10000

    # Barrier model parameters
    baseline_integration_density: float = 0.20
    ai_integration_multiplier: float = 2.0
    critical_threshold: float = 0.40
    baseline_failure_probability: float = 0.05
    cross_system_propagation_rate: float = 0.90

    # Random state
    random_seed: int = 42


# =============================================================================
# UNIFIED DEPROJECTION CONFIGURATION
# =============================================================================

@dataclass
class UnifiedConfig:
    """Unified configuration for Chae deprojection framework"""

    # Domain-specific configs
    dephasing: DephasingConfig = field(default_factory=DephasingConfig)
    bias: BiasConfig = field(default_factory=BiasConfig)

    # Chae methodology settings
    use_anchor_calibration: bool = True
    ci_level: float = 0.95
    effect_size_threshold: float = 0.5  # Cohen's d

    # Monte Carlo settings
    n_mc_samples: int = 10000
    n_bootstrap: int = 1000

    # Bayesian inference (if PyMC available)
    n_chains: int = 4
    n_tune: int = 1000
    n_draws: int = 1500
    target_accept: float = 0.95


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_hiv_config() -> UnifiedConfig:
    """Get configuration optimized for HIV noise decorrelation"""
    config = UnifiedConfig()
    config.dephasing.calibrate_gamma_to_xi = True
    return config


def get_bias_config() -> UnifiedConfig:
    """Get configuration optimized for algorithmic bias analysis"""
    config = UnifiedConfig()
    config.bias.n_individuals = 100000
    return config


def get_default_config() -> UnifiedConfig:
    """Get default unified configuration"""
    return UnifiedConfig()


# =============================================================================
# PHASE MAPPINGS
# =============================================================================

HIV_PHASE_TO_XI = {
    'none': 0.797,
    'healthy': 0.797,
    'anchor': 0.797,
    'art_controlled': 0.790,
    'chronic': 0.790,
    'acute': 0.425,
    'anomaly': 0.425,
}

BIAS_REGIME_TO_MAGNITUDE = {
    'reference': 1.0,
    'anchor': 1.0,
    'flagged': 1000.0,  # From disparity_prior_mean
    'anomaly': 1000.0,
}


if __name__ == "__main__":
    # Demo configuration
    config = get_default_config()

    print("Unified Chae Deprojection Configuration")
    print("=" * 50)
    print()
    print("HIV Dephasing (SSE) Settings:")
    print(f"  ξ_acute:   {config.dephasing.xi_acute:.3f} nm")
    print(f"  ξ_chronic: {config.dephasing.xi_chronic:.3f} nm")
    print(f"  ξ_healthy: {config.dephasing.xi_healthy:.3f} nm")
    print(f"  γ_base:    {config.dephasing.gamma_base:.3f}")
    print(f"  Calibrate γ to ξ: {config.dephasing.calibrate_gamma_to_xi}")
    print()
    print("Algorithmic Bias Settings:")
    print(f"  Reference opportunity: {config.bias.reference_opportunity:.3f}")
    print(f"  N individuals: {config.bias.n_individuals:,}")
    print(f"  N simulations: {config.bias.n_simulations:,}")
    print()
    print("Monte Carlo Settings:")
    print(f"  N MC samples: {config.n_mc_samples:,}")
    print(f"  N bootstrap:  {config.n_bootstrap:,}")
    print(f"  CI level:     {config.ci_level:.0%}")
