#!/usr/bin/env python3
"""
Chae-Style Monte Carlo Deprojection Framework
==============================================

Adapted from Kyu-Hyun Chae's wide binary gravity analysis methodology
for application to:
1. HIV Noise Decorrelation (noise correlation length ξ inference)
2. Algorithmic Bias Epidemiology (bias magnitude inference)

KEY METHODOLOGICAL PRINCIPLES FROM CHAE (2023):
1. CALIBRATION ANCHOR: Use a regime where theory is well-understood to
   calibrate nuisance parameters before testing the anomalous regime
2. DISTRIBUTION COMPARISON: Compare observed vs predicted DISTRIBUTIONS,
   not point estimates
3. DEPROJECTION: Infer latent 3D reality from projected 2D observations
   via Monte Carlo marginalization over unknown projection factors
4. MULTI-METHOD CONVERGENCE: "Four twigs bound together" - multiple
   independent analyses that individually might bend but together are robust

MAPPING TO DOMAINS:
┌────────────────────┬─────────────────────────┬──────────────────────────┐
│ Chae Wide Binaries │ HIV Neuroprotection     │ Algorithmic Bias         │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ 2D sky projection  │ NAA/Cr ratios           │ Opportunity rates        │
│ 3D orbital reality │ Noise corr length ξ     │ True bias magnitude      │
│ Orbital inclination│ Bio variability factors │ Confounder distributions │
│ Newtonian anchor   │ Healthy/Chronic (ξ~0.8) │ Reference population     │
│ MOND anomaly       │ Acute protection (ξ~0.4)│ Flagged disparity        │
│ Hidden triples     │ Study heterogeneity     │ Unmeasured confounders   │
│ βξ scaling exponent│ Protection exponent     │ Disparity amplification  │
└────────────────────┴─────────────────────────┴──────────────────────────┘

Author: A.C. Demidont / Nyx Dynamics LLC
Date: January 2026
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable, Any
from scipy import stats
from scipy.special import logsumexp
import warnings

# Optional imports
try:
    import pymc as pm
    import arviz as az
    HAS_PYMC = True
except ImportError:
    HAS_PYMC = False
    warnings.warn("PyMC not available - Bayesian inference disabled")


# =============================================================================
# CORE DATA STRUCTURES
# =============================================================================

@dataclass
class DeprojectionConfig:
    """Configuration for Chae-style deprojection analysis"""

    # Monte Carlo settings
    n_mc_samples: int = 10000
    n_bootstrap: int = 1000
    random_seed: int = 42

    # Calibration settings
    use_anchor_calibration: bool = True
    anchor_regime_name: str = "anchor"
    anomaly_regime_name: str = "anomaly"

    # Statistical settings
    ci_level: float = 0.95
    effect_size_threshold: float = 0.5  # Cohen's d threshold

    # Convergence settings (for Bayesian)
    n_chains: int = 4
    n_tune: int = 1000
    n_draws: int = 1500
    target_accept: float = 0.95


@dataclass
class DeprojectionResult:
    """Results from deprojection analysis"""

    # Latent parameter estimates
    latent_anchor: float
    latent_anchor_sd: float
    latent_anchor_hdi: Tuple[float, float]

    latent_anomaly: float
    latent_anomaly_sd: float
    latent_anomaly_hdi: Tuple[float, float]

    # Effect measures
    effect_difference: float
    effect_ratio: float
    cohens_d: float
    probability_anomaly_less: float  # P(anomaly < anchor) for protection
    probability_anomaly_greater: float  # P(anomaly > anchor) for harm

    # Scaling exponent (if applicable)
    scaling_exponent: Optional[float] = None
    scaling_exponent_sd: Optional[float] = None
    scaling_exponent_hdi: Optional[Tuple[float, float]] = None

    # Distribution comparison
    ks_statistic: Optional[float] = None
    ks_pvalue: Optional[float] = None

    # Calibration diagnostics
    anchor_calibration_error: Optional[float] = None
    nuisance_parameters: Optional[Dict[str, float]] = None

    # Convergence diagnostics (Bayesian)
    r_hat_max: Optional[float] = None
    ess_min: Optional[int] = None
    divergences: Optional[int] = None


# =============================================================================
# ABSTRACT BASE CLASS
# =============================================================================

class ChaeDeprojectionEngine(ABC):
    """
    Abstract base class for Chae-style deprojection analysis.

    Subclass this for domain-specific implementations:
    - HIVNoiseDeprojection
    - AlgorithmicBiasDeprojection
    """

    def __init__(self, config: DeprojectionConfig = None):
        self.config = config or DeprojectionConfig()
        np.random.seed(self.config.random_seed)

        # Storage for calibrated nuisance parameters
        self._nuisance_params: Dict[str, float] = {}
        self._anchor_calibrated: bool = False

    # -------------------------------------------------------------------------
    # ABSTRACT METHODS - Must be implemented by subclasses
    # -------------------------------------------------------------------------

    @abstractmethod
    def define_anchor_regime(self) -> Dict[str, Any]:
        """
        Define the calibration anchor regime where theory is well-understood.

        For HIV: Healthy controls and/or chronic phase where ξ ≈ 0.79-0.80 nm
        For Bias: Reference population with normal algorithmic profile

        Returns:
            dict with 'data', 'expected_latent', 'tolerance'
        """
        pass

    @abstractmethod
    def define_anomaly_regime(self) -> Dict[str, Any]:
        """
        Define the anomalous regime to be tested.

        For HIV: Acute phase where protection is observed
        For Bias: Flagged population showing disparity

        Returns:
            dict with 'data', 'hypothesis' (e.g., 'lower' or 'higher')
        """
        pass

    @abstractmethod
    def sample_latent_population(
        self,
        regime: str,
        n_samples: int
    ) -> np.ndarray:
        """
        Sample from the prior/posterior distribution of latent parameter.

        For HIV: Sample ξ values for given phase
        For Bias: Sample true bias magnitudes
        """
        pass

    @abstractmethod
    def sample_projection_factors(
        self,
        n_samples: int
    ) -> Dict[str, np.ndarray]:
        """
        Sample unknown "projection" factors that relate latent to observed.

        For HIV: Biological variability, measurement timing, regional effects
        For Bias: Confounder distributions, selection factors

        Returns:
            dict of factor_name -> samples array
        """
        pass

    @abstractmethod
    def forward_model(
        self,
        latent_values: np.ndarray,
        projection_factors: Dict[str, np.ndarray],
        nuisance_params: Dict[str, float]
    ) -> np.ndarray:
        """
        Forward model: latent parameter -> predicted observations

        For HIV: ξ -> predicted NAA/Cr
        For Bias: bias magnitude -> predicted opportunity rate
        """
        pass

    @abstractmethod
    def compute_protection_factor(
        self,
        latent_anchor: float,
        latent_anomaly: float,
        scaling_exponent: float
    ) -> float:
        """
        Compute the protection/harm factor.

        For HIV: Π_ξ = (ξ_ref / ξ)^β_ξ
        For Bias: Disparity ratio
        """
        pass

    # -------------------------------------------------------------------------
    # CALIBRATION (Chae's Key Insight)
    # -------------------------------------------------------------------------

    def calibrate_on_anchor(
        self,
        observed_anchor: np.ndarray,
        initial_nuisance: Dict[str, float] = None
    ) -> Dict[str, float]:
        """
        Calibrate nuisance parameters on anchor regime.

        This is Chae's key insight: use a well-understood regime to
        constrain nuisance parameters (like hidden triple star rates)
        before testing the anomalous regime.
        """
        anchor_config = self.define_anchor_regime()
        expected_latent = anchor_config['expected_latent']
        tolerance = anchor_config.get('tolerance', 0.05)

        # Initialize nuisance parameters
        nuisance = initial_nuisance or self._get_default_nuisance()

        # Optimization: find nuisance params that make anchor regime match
        from scipy.optimize import minimize

        def calibration_objective(params_array):
            """Minimize discrepancy between predicted and observed in anchor"""
            nuisance_dict = self._array_to_nuisance(params_array)

            # Generate synthetic anchor population
            latent_samples = np.full(self.config.n_mc_samples, expected_latent)
            projection_factors = self.sample_projection_factors(self.config.n_mc_samples)
            predicted = self.forward_model(latent_samples, projection_factors, nuisance_dict)

            # Compare distributions
            observed_mean = np.mean(observed_anchor)
            predicted_mean = np.mean(predicted)
            observed_std = np.std(observed_anchor)
            predicted_std = np.std(predicted)

            # Loss: match mean and std
            loss = ((observed_mean - predicted_mean) / observed_std) ** 2
            loss += ((observed_std - predicted_std) / observed_std) ** 2

            return loss

        # Run optimization
        x0 = self._nuisance_to_array(nuisance)
        result = minimize(
            calibration_objective,
            x0,
            method='Nelder-Mead',
            options={'maxiter': 500}
        )

        self._nuisance_params = self._array_to_nuisance(result.x)
        self._anchor_calibrated = True

        # Compute calibration error
        latent_samples = np.full(self.config.n_mc_samples, expected_latent)
        projection_factors = self.sample_projection_factors(self.config.n_mc_samples)
        predicted = self.forward_model(latent_samples, projection_factors, self._nuisance_params)
        calibration_error = abs(np.mean(predicted) - np.mean(observed_anchor)) / np.mean(observed_anchor)

        print(f"Anchor calibration complete. Error: {calibration_error:.2%}")

        return self._nuisance_params

    def _get_default_nuisance(self) -> Dict[str, float]:
        """Override in subclass for domain-specific defaults"""
        return {'sigma_obs': 0.1}

    def _nuisance_to_array(self, nuisance: Dict[str, float]) -> np.ndarray:
        """Convert nuisance dict to array for optimization"""
        return np.array(list(nuisance.values()))

    def _array_to_nuisance(self, arr: np.ndarray) -> Dict[str, float]:
        """Convert array back to nuisance dict"""
        keys = list(self._get_default_nuisance().keys())
        return {k: float(v) for k, v in zip(keys, arr)}

    # -------------------------------------------------------------------------
    # DISTRIBUTION COMPARISON (Core Chae Method)
    # -------------------------------------------------------------------------

    def compare_distributions(
        self,
        observed_data: np.ndarray,
        regime: str,
        latent_grid: np.ndarray = None
    ) -> Dict[str, Any]:
        """
        Compare observed distribution against forward-modeled predictions.

        This is the core of Chae's approach: instead of point estimation,
        compare full distributions.
        """
        if not self._anchor_calibrated and self.config.use_anchor_calibration:
            raise ValueError("Must calibrate on anchor regime first")

        results = {}

        # Generate predictions for a grid of latent values
        if latent_grid is None:
            latent_grid = np.linspace(0.2, 1.2, 50)

        likelihoods = []
        for latent_val in latent_grid:
            latent_samples = np.full(self.config.n_mc_samples, latent_val)
            projection_factors = self.sample_projection_factors(self.config.n_mc_samples)
            predicted = self.forward_model(
                latent_samples,
                projection_factors,
                self._nuisance_params
            )

            # Compute likelihood of observed data given this latent value
            # Using kernel density estimation
            kde = stats.gaussian_kde(predicted)
            log_likelihood = np.sum(np.log(kde(observed_data) + 1e-10))
            likelihoods.append(log_likelihood)

        likelihoods = np.array(likelihoods)

        # Normalize to posterior (assuming flat prior)
        log_posterior = likelihoods - logsumexp(likelihoods)
        posterior = np.exp(log_posterior)

        # Extract summary statistics
        results['latent_grid'] = latent_grid
        results['posterior'] = posterior
        results['map_estimate'] = latent_grid[np.argmax(posterior)]
        results['posterior_mean'] = np.sum(latent_grid * posterior) / np.sum(posterior)

        # Compute HDI
        cumsum = np.cumsum(posterior) / np.sum(posterior)
        lower_idx = np.searchsorted(cumsum, (1 - self.config.ci_level) / 2)
        upper_idx = np.searchsorted(cumsum, 1 - (1 - self.config.ci_level) / 2)
        results['hdi'] = (latent_grid[lower_idx], latent_grid[upper_idx])

        return results

    # -------------------------------------------------------------------------
    # FULL DEPROJECTION ANALYSIS
    # -------------------------------------------------------------------------

    def run_deprojection(
        self,
        observed_anchor: np.ndarray,
        observed_anomaly: np.ndarray,
        estimate_scaling: bool = True
    ) -> DeprojectionResult:
        """
        Run full Chae-style deprojection analysis.

        Steps:
        1. Calibrate nuisance parameters on anchor regime
        2. Infer latent parameter distribution for anchor (validation)
        3. Infer latent parameter distribution for anomaly (test)
        4. Compare distributions and compute effect sizes
        5. Optionally estimate scaling exponent
        """

        # Step 1: Calibrate on anchor
        print("Step 1: Calibrating on anchor regime...")
        self.calibrate_on_anchor(observed_anchor)

        # Step 2: Validate on anchor
        print("Step 2: Validating anchor inference...")
        anchor_results = self.compare_distributions(
            observed_anchor,
            self.config.anchor_regime_name
        )

        # Step 3: Test anomaly regime
        print("Step 3: Inferring anomaly regime...")
        anomaly_results = self.compare_distributions(
            observed_anomaly,
            self.config.anomaly_regime_name
        )

        # Step 4: Compute effect measures
        print("Step 4: Computing effect measures...")

        # Sample from posteriors for effect calculation
        anchor_samples = np.random.choice(
            anchor_results['latent_grid'],
            size=self.config.n_bootstrap,
            p=anchor_results['posterior'] / anchor_results['posterior'].sum()
        )
        anomaly_samples = np.random.choice(
            anomaly_results['latent_grid'],
            size=self.config.n_bootstrap,
            p=anomaly_results['posterior'] / anomaly_results['posterior'].sum()
        )

        effect_diff = anchor_results['posterior_mean'] - anomaly_results['posterior_mean']
        effect_ratio = anchor_results['posterior_mean'] / anomaly_results['posterior_mean']

        # Cohen's d
        pooled_sd = np.sqrt(
            (np.var(anchor_samples) + np.var(anomaly_samples)) / 2
        )
        cohens_d = effect_diff / pooled_sd if pooled_sd > 0 else 0

        # Probability comparisons
        prob_anomaly_less = np.mean(anomaly_samples < anchor_samples)
        prob_anomaly_greater = np.mean(anomaly_samples > anchor_samples)

        # KS test on predicted distributions
        ks_stat, ks_pval = stats.ks_2samp(anchor_samples, anomaly_samples)

        # Step 5: Estimate scaling exponent (if applicable)
        scaling_exp = None
        scaling_sd = None
        scaling_hdi = None

        if estimate_scaling:
            print("Step 5: Estimating scaling exponent...")
            scaling_results = self._estimate_scaling_exponent(
                anchor_results['posterior_mean'],
                anomaly_results['posterior_mean'],
                observed_anchor,
                observed_anomaly
            )
            scaling_exp = scaling_results.get('exponent')
            scaling_sd = scaling_results.get('sd')
            scaling_hdi = scaling_results.get('hdi')

        # Compile results
        result = DeprojectionResult(
            latent_anchor=anchor_results['posterior_mean'],
            latent_anchor_sd=np.std(anchor_samples),
            latent_anchor_hdi=anchor_results['hdi'],

            latent_anomaly=anomaly_results['posterior_mean'],
            latent_anomaly_sd=np.std(anomaly_samples),
            latent_anomaly_hdi=anomaly_results['hdi'],

            effect_difference=effect_diff,
            effect_ratio=effect_ratio,
            cohens_d=cohens_d,
            probability_anomaly_less=prob_anomaly_less,
            probability_anomaly_greater=prob_anomaly_greater,

            scaling_exponent=scaling_exp,
            scaling_exponent_sd=scaling_sd,
            scaling_exponent_hdi=scaling_hdi,

            ks_statistic=ks_stat,
            ks_pvalue=ks_pval,

            anchor_calibration_error=None,  # TODO
            nuisance_parameters=self._nuisance_params,
        )

        return result

    def _estimate_scaling_exponent(
        self,
        latent_anchor: float,
        latent_anomaly: float,
        observed_anchor: np.ndarray,
        observed_anomaly: np.ndarray
    ) -> Dict[str, Any]:
        """
        Estimate the scaling exponent β.

        For HIV: Π_ξ = (ξ_ref / ξ)^β
        """
        # Simple approach: compute observed outcome ratio and solve for β
        anchor_mean = np.mean(observed_anchor)
        anomaly_mean = np.mean(observed_anomaly)

        if latent_anchor <= 0 or latent_anomaly <= 0:
            return {'exponent': None, 'sd': None, 'hdi': None}

        latent_ratio = latent_anchor / latent_anomaly
        outcome_ratio = anomaly_mean / anchor_mean  # Protection in anomaly

        if latent_ratio <= 0 or outcome_ratio <= 0:
            return {'exponent': None, 'sd': None, 'hdi': None}

        # β = log(outcome_ratio) / log(latent_ratio)
        beta = np.log(outcome_ratio) / np.log(latent_ratio)

        # Bootstrap for uncertainty
        betas = []
        for _ in range(self.config.n_bootstrap):
            a_boot = np.random.choice(observed_anchor, size=len(observed_anchor), replace=True)
            b_boot = np.random.choice(observed_anomaly, size=len(observed_anomaly), replace=True)
            ratio = np.mean(b_boot) / np.mean(a_boot)
            if ratio > 0:
                betas.append(np.log(ratio) / np.log(latent_ratio))

        betas = np.array(betas)

        return {
            'exponent': beta,
            'sd': np.std(betas),
            'hdi': (np.percentile(betas, 2.5), np.percentile(betas, 97.5))
        }


# =============================================================================
# HIV NOISE DECORRELATION IMPLEMENTATION
# =============================================================================

class HIVNoiseDeprojection(ChaeDeprojectionEngine):
    """
    Chae-style deprojection for HIV noise correlation length inference.

    Mapping:
    - Latent: ξ (noise correlation length, nm)
    - Observed: NAA/Cr ratios from MRS
    - Anchor: Healthy controls + chronic (ξ ≈ 0.79 nm)
    - Anomaly: Acute phase (ξ ≈ 0.43 nm, protection)
    - Projection factors: Regional variability, measurement timing, study effects
    """

    def __init__(
        self,
        config: DeprojectionConfig = None,
        naa_base: float = 1.12,
        xi_ref: float = 0.79,
        beta_xi_prior_mean: float = 2.3,
        beta_xi_prior_sd: float = 0.5
    ):
        super().__init__(config)
        self.naa_base = naa_base
        self.xi_ref = xi_ref
        self.beta_xi_prior_mean = beta_xi_prior_mean
        self.beta_xi_prior_sd = beta_xi_prior_sd

    def define_anchor_regime(self) -> Dict[str, Any]:
        """Healthy/chronic phase as Newtonian anchor"""
        return {
            'name': 'healthy_chronic',
            'expected_latent': 0.79,  # nm
            'tolerance': 0.05,
            'description': 'Healthy controls and chronic HIV (stable ξ ≈ 0.79 nm)'
        }

    def define_anomaly_regime(self) -> Dict[str, Any]:
        """Acute phase as MOND-like anomaly"""
        return {
            'name': 'acute',
            'hypothesis': 'lower',  # ξ_acute < ξ_chronic
            'description': 'Acute HIV with paradoxical neuroprotection'
        }

    def sample_latent_population(
        self,
        regime: str,
        n_samples: int
    ) -> np.ndarray:
        """Sample ξ values from prior"""
        if regime in ['healthy', 'chronic', 'anchor']:
            # Anchor: ξ ~ N(0.79, 0.05)
            return np.random.normal(0.79, 0.05, n_samples)
        elif regime == 'acute':
            # Anomaly: ξ ~ N(0.43, 0.07) based on posterior
            return np.random.normal(0.43, 0.07, n_samples)
        else:
            # Uninformative prior
            return np.random.uniform(0.3, 1.0, n_samples)

    def sample_projection_factors(
        self,
        n_samples: int
    ) -> Dict[str, np.ndarray]:
        """Sample biological variability factors"""
        return {
            'regional_effect': np.random.normal(1.0, 0.05, n_samples),
            'measurement_noise': np.random.normal(0, 0.08, n_samples),
            'study_effect': np.random.choice([0.98, 1.0, 1.02], n_samples),
        }

    def forward_model(
        self,
        latent_values: np.ndarray,  # ξ
        projection_factors: Dict[str, np.ndarray],
        nuisance_params: Dict[str, float]
    ) -> np.ndarray:
        """
        Forward model: ξ -> NAA/Cr

        NAA = NAA_base * (ξ_ref / ξ)^β * regional * measurement_noise
        """
        beta = nuisance_params.get('beta_xi', self.beta_xi_prior_mean)
        sigma = nuisance_params.get('sigma_obs', 0.1)

        # Protection factor
        protection = (self.xi_ref / latent_values) ** beta

        # Apply projection factors
        regional = projection_factors['regional_effect']
        measurement = projection_factors['measurement_noise']
        study = projection_factors['study_effect']

        # Predicted NAA/Cr
        naa_predicted = self.naa_base * protection * regional * study
        naa_predicted += measurement

        return naa_predicted

    def compute_protection_factor(
        self,
        latent_anchor: float,
        latent_anomaly: float,
        scaling_exponent: float
    ) -> float:
        """Compute Π_ξ = (ξ_ref / ξ_anomaly)^β / (ξ_ref / ξ_anchor)^β"""
        if scaling_exponent is None:
            scaling_exponent = self.beta_xi_prior_mean
        return (latent_anchor / latent_anomaly) ** scaling_exponent

    def _get_default_nuisance(self) -> Dict[str, float]:
        return {
            'beta_xi': self.beta_xi_prior_mean,
            'sigma_obs': 0.1,
            'regional_sd': 0.05
        }


# =============================================================================
# ALGORITHMIC BIAS IMPLEMENTATION
# =============================================================================

class AlgorithmicBiasDeprojection(ChaeDeprojectionEngine):
    """
    Chae-style deprojection for algorithmic bias magnitude inference.

    Mapping:
    - Latent: True bias magnitude (disparity factor)
    - Observed: Opportunity rates / cascade completion rates
    - Anchor: Reference population (normal algorithmic profile)
    - Anomaly: Flagged population (algorithmic discrimination)
    - Projection factors: Confounders, selection effects
    """

    def __init__(
        self,
        config: DeprojectionConfig = None,
        reference_opportunity: float = 0.078,  # From JSON results
        disparity_prior_mean: float = 1000,
        disparity_prior_sd: float = 500
    ):
        super().__init__(config)
        self.reference_opportunity = reference_opportunity
        self.disparity_prior_mean = disparity_prior_mean
        self.disparity_prior_sd = disparity_prior_sd

    def define_anchor_regime(self) -> Dict[str, Any]:
        """Reference population as Newtonian anchor"""
        return {
            'name': 'reference',
            'expected_latent': 1.0,  # No bias
            'tolerance': 0.1,
            'description': 'Reference population with normal algorithmic profile'
        }

    def define_anomaly_regime(self) -> Dict[str, Any]:
        """Flagged population as anomaly"""
        return {
            'name': 'flagged',
            'hypothesis': 'higher',  # Bias magnitude higher than reference
            'description': 'Algorithmically flagged population showing disparity'
        }

    def sample_latent_population(
        self,
        regime: str,
        n_samples: int
    ) -> np.ndarray:
        """Sample bias magnitude from prior"""
        if regime in ['reference', 'anchor']:
            # No bias: magnitude ~ 1
            return np.random.normal(1.0, 0.1, n_samples)
        elif regime == 'flagged':
            # High bias: log-normal to ensure positive
            return np.random.lognormal(
                np.log(self.disparity_prior_mean),
                0.5,
                n_samples
            )
        else:
            return np.random.lognormal(3, 1, n_samples)

    def sample_projection_factors(
        self,
        n_samples: int
    ) -> Dict[str, np.ndarray]:
        """Sample confounder distributions"""
        return {
            'unmeasured_confounder': np.random.normal(1.0, 0.1, n_samples),
            'selection_bias': np.random.beta(2, 5, n_samples),
            'measurement_error': np.random.normal(0, 0.02, n_samples),
        }

    def forward_model(
        self,
        latent_values: np.ndarray,  # Bias magnitude
        projection_factors: Dict[str, np.ndarray],
        nuisance_params: Dict[str, float]
    ) -> np.ndarray:
        """
        Forward model: bias magnitude -> opportunity rate

        Opportunity = reference_rate / (bias_magnitude * confounders)
        """
        confounder = projection_factors['unmeasured_confounder']
        selection = projection_factors['selection_bias']
        noise = projection_factors['measurement_error']

        base_rate = nuisance_params.get('base_rate', self.reference_opportunity)

        # Opportunity decreases with bias magnitude
        opportunity = base_rate / (latent_values * confounder)
        opportunity *= (1 - selection * 0.5)  # Selection reduces opportunity
        opportunity += noise

        # Clamp to valid range
        opportunity = np.clip(opportunity, 0, 1)

        return opportunity

    def compute_protection_factor(
        self,
        latent_anchor: float,
        latent_anomaly: float,
        scaling_exponent: float
    ) -> float:
        """Compute disparity ratio"""
        if scaling_exponent is None:
            scaling_exponent = 1.0
        return (latent_anomaly / latent_anchor) ** scaling_exponent

    def _get_default_nuisance(self) -> Dict[str, float]:
        return {
            'base_rate': self.reference_opportunity,
            'confounder_strength': 0.1,
            'selection_strength': 0.2
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def run_hiv_noise_analysis(
    acute_naa: np.ndarray,
    chronic_naa: np.ndarray,
    healthy_naa: np.ndarray = None,
    config: DeprojectionConfig = None
) -> DeprojectionResult:
    """
    Convenience function for HIV noise decorrelation analysis.

    Args:
        acute_naa: NAA/Cr values for acute HIV patients
        chronic_naa: NAA/Cr values for chronic HIV patients
        healthy_naa: NAA/Cr values for healthy controls (optional)
        config: Analysis configuration

    Returns:
        DeprojectionResult with ξ estimates and effect sizes
    """
    engine = HIVNoiseDeprojection(config)

    # Use chronic (or chronic + healthy) as anchor
    if healthy_naa is not None:
        anchor_data = np.concatenate([chronic_naa, healthy_naa])
    else:
        anchor_data = chronic_naa

    return engine.run_deprojection(
        observed_anchor=anchor_data,
        observed_anomaly=acute_naa,
        estimate_scaling=True
    )


def run_algorithmic_bias_analysis(
    reference_rates: np.ndarray,
    flagged_rates: np.ndarray,
    config: DeprojectionConfig = None
) -> DeprojectionResult:
    """
    Convenience function for algorithmic bias analysis.

    Args:
        reference_rates: Opportunity rates for reference population
        flagged_rates: Opportunity rates for flagged population
        config: Analysis configuration

    Returns:
        DeprojectionResult with bias magnitude estimates
    """
    engine = AlgorithmicBiasDeprojection(config)

    return engine.run_deprojection(
        observed_anchor=reference_rates,
        observed_anomaly=flagged_rates,
        estimate_scaling=True
    )


# =============================================================================
# MAIN / DEMO
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("CHAE-STYLE MONTE CARLO DEPROJECTION FRAMEWORK")
    print("Adapted from Kyu-Hyun Chae (2023) Wide Binary Analysis")
    print("=" * 80)
    print()

    # Demo with synthetic data
    print("Demo: HIV Noise Decorrelation Analysis")
    print("-" * 40)

    # Synthetic data matching manuscript values
    np.random.seed(42)
    acute_naa = np.random.normal(1.28, 0.15, 50)  # Higher NAA (protected)
    chronic_naa = np.random.normal(1.05, 0.12, 50)  # Lower NAA
    healthy_naa = np.random.normal(1.10, 0.10, 30)  # Baseline

    config = DeprojectionConfig(n_mc_samples=5000, n_bootstrap=500)

    print("Running analysis...")
    result = run_hiv_noise_analysis(
        acute_naa=acute_naa,
        chronic_naa=chronic_naa,
        healthy_naa=healthy_naa,
        config=config
    )

    print()
    print("RESULTS:")
    print(f"  Anchor (chronic/healthy) ξ: {result.latent_anchor:.3f} ± {result.latent_anchor_sd:.3f} nm")
    print(f"  Anomaly (acute) ξ:          {result.latent_anomaly:.3f} ± {result.latent_anomaly_sd:.3f} nm")
    print(f"  Effect difference:          {result.effect_difference:.3f} nm")
    print(f"  Cohen's d:                  {result.cohens_d:.2f}")
    print(f"  P(ξ_acute < ξ_chronic):     {result.probability_anomaly_less:.3f}")

    if result.scaling_exponent:
        print(f"  Scaling exponent β:         {result.scaling_exponent:.2f} ± {result.scaling_exponent_sd:.2f}")

    print()
    print("=" * 80)
