"""
SSE Foundation Package
======================

Stochastic Schrödinger Equation (SSE) simulations that establish the 
mechanistic foundation for the noise-mediated neuroprotection hypothesis.

This package provides:
- Monte Carlo ensemble simulations (sse_mc_analytics)
- Results interpretation (sse_interpret)
- Phase-specific parameter definitions

Key Finding:
-----------
SSE simulations demonstrate that noise correlation length (ξ) modulates
quantum coherence decay rate (γ) in microtubule networks:

    Anchor phases (ξ ≈ 0.79 nm): γ ≈ 1.305 (baseline)
    Acute phase (ξ ≈ 0.425 nm): γ ≈ 1.244 (protection)

This relationship motivated the power-law protection factor:
    Π_ξ = (ξ_ref / ξ)^β_ξ

used in the hierarchical Bayesian clinical model.

Modules:
--------
- sse_mc_analytics: Monte Carlo ensemble runner and aggregation
- sse_interpret: Human-readable interpretation of results

See Also:
---------
- docs/SSE_FOUNDATION.md: Conceptual overview
- docs/SSE_TO_BAYESIAN_BRIDGE.md: Technical connection to clinical model
"""

from .sse_mc_analytics import (
    fit_exponential_decay,
    sample_params,
    run_trial,
    aggregate_trials,
    aggregate_by_phase,
    PHASE_XI_MAP,
)

from .sse_interpret import (
    interpret_run,
    interpret_phase_sweep,
    interpret_mc,
)

__all__ = [
    # MC Analytics
    'fit_exponential_decay',
    'sample_params', 
    'run_trial',
    'aggregate_trials',
    'aggregate_by_phase',
    'PHASE_XI_MAP',
    # Interpretation
    'interpret_run',
    'interpret_phase_sweep',
    'interpret_mc',
]

__version__ = '1.0.0'
