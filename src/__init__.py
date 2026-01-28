"""
Chae-Style Monte Carlo Deprojection Framework
==============================================

Integrates noise decorrelation and algorithmic bias Monte Carlo simulations
using Kyu-Hyun Chae's deprojection methodology.
"""

from .chae_deprojection import (
    DeprojectionConfig,
    DeprojectionResult,
    ChaeDeprojectionEngine,
    HIVNoiseDeprojection,
    AlgorithmicBiasDeprojection,
    run_hiv_noise_analysis,
    run_algorithmic_bias_analysis,
)

__version__ = "0.1.0"
__author__ = "A.C. Demidont / Nyx Dynamics LLC"

__all__ = [
    "DeprojectionConfig",
    "DeprojectionResult",
    "ChaeDeprojectionEngine",
    "HIVNoiseDeprojection",
    "AlgorithmicBiasDeprojection",
    "run_hiv_noise_analysis",
    "run_algorithmic_bias_analysis",
]
