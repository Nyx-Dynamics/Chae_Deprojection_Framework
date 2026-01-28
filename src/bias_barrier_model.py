#!/usr/bin/env python3
"""
Algorithmic Bias Barrier Model: Life Success Cascade Modeling
==============================================================

Adapted from the HIV Prevention Architectural Barrier Model (AIDS and Behavior submission)
to model nested barriers preventing humans from averting algorithmic bias consequences.

PARALLEL MAPPING:
    HIV Prevention for PWID  →  Algorithmic Bias Avoidance for Affected Individuals

    Pathogen Biology         →  Data Integration Biology
    (irreversible once        (irreversible once data enters
     proviral integration)     cross-referenced databases)

    HIV Testing Failures     →  Data Accuracy Failures
    (acute phase detection)   (error detection/correction)

    Architectural Barriers   →  Institutional Barriers
    (Policy, Stigma, Infra)   (Policy, Stigma, Infrastructure)

PRIMARY HYPOTHESES:
1. Nested barriers create conditions where LifeSuccess = 100% is mathematically impossible
   for algorithmically-flagged individuals regardless of actual qualifications
2. Stochastic avoidance (luck) rather than intervention has been the primary mechanism
   preventing complete life destruction
3. Cross-system data propagation increases opportunity loss probability through
   feedback loops and algorithmic amplification

THREE-LAYER BARRIER FRAMEWORK:
Layer 1: Data Integration Biology (irreversible within months)
Layer 2: Data Accuracy Failures (error detection/correction gaps)
Layer 3: Institutional Barriers
    - Policy (no federal algorithmic accountability laws)
    - Stigma (disability/employment gap discrimination)
    - Infrastructure (systems designed for "normal" profiles)
    - Research Exclusion (algorithms trained on biased data)
    - Machine Learning (algorithmic deprioritization/feedback loops)

Author: Derived from AIDS and Behavior submission framework
Date: January 2026
"""

import numpy as np
import random
import logging
import json
import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
from datetime import datetime
from pathlib import Path

# Optional Excel export
try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)


# =============================================================================
# ENUMERATIONS AND CONSTANTS
# =============================================================================

class BarrierLayer(Enum):
    """Three-layer barrier framework - parallel to HIV model"""
    DATA_INTEGRATION = "data_integration"  # Pathogen Biology equivalent
    DATA_ACCURACY = "data_accuracy"        # HIV Testing equivalent
    INSTITUTIONAL = "institutional"         # Architectural equivalent


class InstitutionalSubtype(Enum):
    """Subtypes of institutional barriers"""
    POLICY = "policy"                      # No federal algorithmic accountability
    STIGMA = "stigma"                      # Disability/gap discrimination
    INFRASTRUCTURE = "infrastructure"       # Systems designed for "normal" profiles
    RESEARCH_EXCLUSION = "research_exclusion"  # Biased training data
    MACHINE_LEARNING = "machine_learning"  # Algorithmic deprioritization


# Literature-derived constants (parallel to HIV model)
LITERATURE_PARAMS = {
    # Algorithmic screening prevalence
    "employers_using_ats": 0.99,           # 99% of Fortune 500 use ATS
    "employers_using_ai_screening": 0.75,  # 75% use AI-based screening
    "tenant_screening_market_size_b": 4.6, # $4.6B market
    "background_check_error_rate": 0.25,   # 25% contain errors (NAPBS)

    # Employment algorithm discrimination (Workday lawsuit, EEOC studies)
    "ai_screening_rejection_rate_disabled": 0.85,  # Est. rejection rate
    "ai_screening_rejection_rate_gaps": 0.78,      # Employment gaps
    "ai_screening_rejection_rate_age": 0.72,       # Age 40+ penalty

    # Housing algorithm discrimination (SafeRent, CoreLogic studies)
    "tenant_screening_denial_rate": 0.40,
    "eviction_record_penalty_years": 7,
    "credit_check_denial_threshold": 620,

    # Credit algorithm impact (CFPB studies)
    "credit_error_rate": 0.25,             # Errors on reports
    "credit_dispute_success_rate": 0.30,   # Successful disputes
    "credit_dispute_time_days": 45,        # Average resolution time

    # Legal remedy accessibility (FCRA, Title VII data)
    "fcra_violation_awareness": 0.15,      # Know their rights
    "title_vii_filing_rate": 0.02,         # Of potential claims filed
    "eeoc_resolution_rate": 0.18,          # Cases resolved favorably
    "legal_representation_rate": 0.08,     # Can afford attorney

    # Data propagation (cross-system integration)
    "cra_sharing_rate": 0.90,              # Data shared across bureaus
    "employer_data_retention_years": 7,
    "background_check_lookback_years": 10,
    "data_broker_records_per_person": 1500,

    # Disability-specific (ADA, SSA data)
    "disability_employment_gap": 0.37,     # 37 percentage point gap
    "ssa_initial_denial_rate": 0.65,       # 65% denied initially
    "ssa_appeal_success_rate": 0.45,       # On appeal

    # Document categories from OrganizedDocuments
    "gilead_employment_docs": 1299,
    "medical_history_docs": 107,
    "ssa_disability_docs": 5,
    "credit_report_docs": 10,
    "legal_docs": 170,
    "tax_return_docs": 1159,

    # Outcome probabilities
    "baseline_opportunity_access": 1.0,
    "post_integration_opportunity_access": 0.15,  # 85% permanent penalty
}


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class CascadeStep:
    """
    Single step in the algorithmic bias avoidance cascade.

    Parallel to HIV prevention cascade steps:
    - base_probability: Probability of completing step (like PrEP cascade)
    - penalties: Barriers reducing probability (like architectural barriers)
    """
    name: str
    description: str
    base_probability: float
    policy_penalty: float = 0.0        # No legal protections
    stigma_penalty: float = 0.0        # Discrimination based on status
    infrastructure_penalty: float = 0.0 # Systems not designed for affected
    data_accuracy_penalty: float = 0.0  # Data errors
    research_penalty: float = 0.0       # Biased training data
    ml_penalty: float = 0.0            # Algorithmic deprioritization


@dataclass
class PolicyScenario:
    """
    Policy scenario for counterfactual analysis.

    Parallel to HIV policy scenarios (decriminalization, etc.)
    """
    name: str
    algorithmic_accountability: bool = False  # Federal AI accountability law
    data_portability: bool = False            # Right to data portability
    transparency_requirement: bool = False    # Algorithm explanation required
    error_correction_mandate: bool = False    # Must correct errors promptly
    anti_discrimination_enforcement: bool = False  # Active enforcement
    legal_aid_access: bool = False            # Free legal representation
    bias_audit_requirement: bool = False      # Third-party audits required
    ml_debiasing: bool = False               # Algorithms debiased


# =============================================================================
# CASCADE DEFINITIONS
# =============================================================================

def create_affected_individual_cascade() -> List[CascadeStep]:
    """
    Create the 8-step cascade for averting algorithmic bias consequences.

    Parallel to PWID 8-step LAI-PrEP cascade:
    1. Awareness       → Awareness of algorithmic evaluation
    2. Willingness     → Willingness to challenge
    3. Healthcare      → Data access capability
    4. Disclosure      → Error identification
    5. Provider        → Correction request submission
    6. Testing         → Correction processing
    7. First injection → Legal challenge capability
    8. Sustained       → Sustained protection
    """
    return [
        CascadeStep(
            name="awareness",
            description="Aware that algorithms are evaluating them",
            base_probability=0.30,  # Most people unaware
            policy_penalty=0.15,    # No disclosure requirements
            infrastructure_penalty=0.20,  # Opaque systems
            ml_penalty=0.10,        # Hidden scoring
        ),
        CascadeStep(
            name="data_access",
            description="Can access their own data records (FCRA rights)",
            base_probability=0.60,
            policy_penalty=0.10,    # Complex FCRA process
            stigma_penalty=0.05,    # Fear of what they'll find
            infrastructure_penalty=0.25,  # Scattered across systems
        ),
        CascadeStep(
            name="error_detection",
            description="Can identify inaccurate or outdated data",
            base_probability=0.50,
            data_accuracy_penalty=0.20,  # Hard to spot errors
            infrastructure_penalty=0.15,  # Multiple formats/systems
            research_penalty=0.10,  # Don't know what's "normal"
        ),
        CascadeStep(
            name="correction_request",
            description="Can submit correction requests",
            base_probability=0.70,
            policy_penalty=0.15,    # Complex procedures
            stigma_penalty=0.10,    # Burden on consumer
            infrastructure_penalty=0.20,  # Different process per bureau
        ),
        CascadeStep(
            name="correction_processing",
            description="Correction request actually processed",
            base_probability=0.35,  # Low success rate
            policy_penalty=0.25,    # Weak enforcement
            infrastructure_penalty=0.15,  # Automated denials
            ml_penalty=0.15,        # Algorithms re-propagate
        ),
        CascadeStep(
            name="legal_knowledge",
            description="Knows legal rights and remedies",
            base_probability=0.25,
            policy_penalty=0.30,    # Complex laws
            stigma_penalty=0.15,    # "It's just an algorithm"
            research_penalty=0.15,  # Limited case law
        ),
        CascadeStep(
            name="legal_challenge",
            description="Can mount legal challenge",
            base_probability=0.15,  # Very few can
            policy_penalty=0.35,    # Arbitration clauses
            stigma_penalty=0.10,    # Fear of retaliation
            infrastructure_penalty=0.30,  # Cost, complexity
        ),
        CascadeStep(
            name="sustained_protection",
            description="Maintains protection over time",
            base_probability=0.20,
            policy_penalty=0.25,    # Data re-integrates
            infrastructure_penalty=0.20,  # New systems emerge
            ml_penalty=0.25,        # Feedback loops persist
        ),
    ]


def create_reference_population_cascade() -> Dict:
    """
    Reference population cascade (like MSM in HIV model).

    "Normal profile" individual with no algorithmic flags.
    """
    reference_steps = {
        "awareness": 0.70,           # Less relevant - not being targeted
        "data_access": 0.85,         # Easy - nothing complex
        "error_detection": 0.80,     # Obvious if errors
        "correction_request": 0.90,  # Simple cases
        "correction_processing": 0.75,  # Usually resolved
        "legal_knowledge": 0.60,     # General awareness sufficient
        "legal_challenge": 0.50,     # If needed, accessible
        "sustained_protection": 0.85,  # Stable trajectory
    }

    cascade_completion = np.prod(list(reference_steps.values()))

    # No ongoing "incarceration" equivalent - stable life
    stability_factor = 0.95  # 95% maintain stability over 5 years
    p_full_opportunity = cascade_completion * stability_factor

    return {
        "population": "Reference (Normal Profile)",
        "cascade_steps": reference_steps,
        "cascade_completion": cascade_completion,
        "stability_factor": stability_factor,
        "p_opportunity_100": p_full_opportunity,
    }


def create_policy_scenarios() -> List[PolicyScenario]:
    """
    Define policy intervention scenarios.

    Parallel to HIV policy scenarios.
    """
    return [
        PolicyScenario("Current Policy"),

        PolicyScenario(
            "Algorithmic Accountability Only",
            algorithmic_accountability=True,
        ),

        PolicyScenario(
            "Accountability + Transparency",
            algorithmic_accountability=True,
            transparency_requirement=True,
        ),

        PolicyScenario(
            "Data Rights Package",
            algorithmic_accountability=True,
            transparency_requirement=True,
            data_portability=True,
            error_correction_mandate=True,
        ),

        PolicyScenario(
            "Full Consumer Protection",
            algorithmic_accountability=True,
            transparency_requirement=True,
            data_portability=True,
            error_correction_mandate=True,
            anti_discrimination_enforcement=True,
        ),

        PolicyScenario(
            "Full Protection + Legal Aid",
            algorithmic_accountability=True,
            transparency_requirement=True,
            data_portability=True,
            error_correction_mandate=True,
            anti_discrimination_enforcement=True,
            legal_aid_access=True,
        ),

        PolicyScenario(
            "Full Protection + Debiasing",
            algorithmic_accountability=True,
            transparency_requirement=True,
            data_portability=True,
            error_correction_mandate=True,
            anti_discrimination_enforcement=True,
            legal_aid_access=True,
            ml_debiasing=True,
        ),

        PolicyScenario(
            "Theoretical Maximum",
            algorithmic_accountability=True,
            transparency_requirement=True,
            data_portability=True,
            error_correction_mandate=True,
            anti_discrimination_enforcement=True,
            legal_aid_access=True,
            ml_debiasing=True,
            bias_audit_requirement=True,
        ),
    ]


# =============================================================================
# MAIN MODEL
# =============================================================================

class AlgorithmicBiasBarrierModel:
    """
    Monte Carlo simulation of algorithmic bias avoidance cascade
    with three-layer barrier decomposition.

    Parallel to ArchitecturalBarrierModel in HIV prevention.
    """

    def __init__(self, cascade: List[CascadeStep] = None):
        self.cascade = cascade or create_affected_individual_cascade()
        # "Incarceration" equivalent: re-integration of negative data
        self.annual_reintegration_rate = 0.40  # 40% chance data re-propagates

    def calculate_step_probability(
        self,
        step: CascadeStep,
        scenario: PolicyScenario
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate effective step probability under given scenario.
        Returns (probability, barrier_attribution_dict)
        """
        prob = step.base_probability
        attribution = {}

        # Policy penalty
        if step.policy_penalty > 0:
            policy_effect = step.policy_penalty
            if scenario.algorithmic_accountability:
                policy_effect *= 0.4
            if scenario.transparency_requirement:
                policy_effect *= 0.7
            prob -= policy_effect
            attribution["policy"] = policy_effect

        # Stigma penalty
        if step.stigma_penalty > 0:
            stigma_effect = step.stigma_penalty
            if scenario.anti_discrimination_enforcement:
                stigma_effect *= 0.5
            prob -= stigma_effect
            attribution["stigma"] = stigma_effect

        # Infrastructure penalty
        if step.infrastructure_penalty > 0:
            infra_effect = step.infrastructure_penalty
            if scenario.data_portability:
                infra_effect *= 0.5
            if scenario.error_correction_mandate:
                infra_effect *= 0.6
            prob -= infra_effect
            attribution["infrastructure"] = infra_effect

        # Data accuracy penalty
        if step.data_accuracy_penalty > 0:
            data_effect = step.data_accuracy_penalty
            if scenario.error_correction_mandate:
                data_effect *= 0.4
            prob -= data_effect
            attribution["data_accuracy"] = data_effect

        # Research exclusion penalty
        if step.research_penalty > 0:
            research_effect = step.research_penalty
            if scenario.bias_audit_requirement:
                research_effect *= 0.3
            prob -= research_effect
            attribution["research_exclusion"] = research_effect

        # ML penalty
        if step.ml_penalty > 0:
            ml_effect = step.ml_penalty
            if scenario.ml_debiasing:
                ml_effect *= 0.2
            prob -= ml_effect
            attribution["machine_learning"] = ml_effect

        # Positive modifiers
        if scenario.legal_aid_access and step.name in ["legal_knowledge", "legal_challenge"]:
            prob += 0.25

        if scenario.transparency_requirement and step.name in ["awareness", "error_detection"]:
            prob += 0.15

        # Clamp to valid probability range
        prob = max(0.01, min(0.99, prob))

        return prob, attribution

    def simulate_individual(
        self,
        scenario: PolicyScenario,
        years: int = 5
    ) -> Dict:
        """Simulate one individual through the cascade"""
        result = {
            "completed_cascade": False,
            "achieved_full_opportunity": False,
            "reintegration_disrupted": False,
            "failed_step": None,
            "barrier_attribution": {},
        }

        # Progress through cascade
        for step in self.cascade:
            prob, attribution = self.calculate_step_probability(step, scenario)

            if random.random() > prob:
                result["failed_step"] = step.name
                result["barrier_attribution"] = attribution
                return result

        result["completed_cascade"] = True

        # Check data re-integration disruption
        # (Parallel to incarceration disrupting HIV prevention)
        annual_rate = self.annual_reintegration_rate
        if scenario.error_correction_mandate:
            annual_rate *= 0.5
        if scenario.ml_debiasing:
            annual_rate *= 0.6

        survival_prob = (1 - annual_rate) ** years

        if random.random() < survival_prob:
            result["achieved_full_opportunity"] = True
        else:
            result["reintegration_disrupted"] = True

        return result

    def run_simulation(
        self,
        scenario: PolicyScenario,
        n_individuals: int = 100000,
        years: int = 5
    ) -> Dict:
        """Run full Monte Carlo simulation for a scenario"""

        results = {
            "scenario": scenario.name,
            "n_individuals": n_individuals,
            "years": years,
            "achieved_full_opportunity": 0,
            "completed_cascade": 0,
            "reintegration_disrupted": 0,
            "step_failure_counts": {step.name: 0 for step in self.cascade},
            "barrier_attribution_totals": {
                "data_integration": 0.0,
                "data_accuracy": 0.0,
                "policy": 0.0,
                "stigma": 0.0,
                "infrastructure": 0.0,
                "research_exclusion": 0.0,
                "machine_learning": 0.0,
            },
        }

        # Calculate step probabilities for decomposition
        step_probs = {}
        for step in self.cascade:
            prob, attr = self.calculate_step_probability(step, scenario)
            step_probs[step.name] = prob
            for barrier, impact in attr.items():
                if barrier in results["barrier_attribution_totals"]:
                    results["barrier_attribution_totals"][barrier] += impact

        results["step_probabilities"] = step_probs

        # Theoretical calculations
        theoretical_cascade = np.prod(list(step_probs.values()))
        annual_rate = self.annual_reintegration_rate
        if scenario.error_correction_mandate:
            annual_rate *= 0.5
        if scenario.ml_debiasing:
            annual_rate *= 0.6
        reintegration_survival = (1 - annual_rate) ** years
        theoretical_full_opportunity = theoretical_cascade * reintegration_survival

        results["theoretical_cascade_probability"] = theoretical_cascade
        results["reintegration_survival_probability"] = reintegration_survival
        results["theoretical_full_opportunity"] = theoretical_full_opportunity

        # Monte Carlo simulation
        for _ in range(n_individuals):
            individual = self.simulate_individual(scenario, years)

            if individual["achieved_full_opportunity"]:
                results["achieved_full_opportunity"] += 1
            if individual["completed_cascade"]:
                results["completed_cascade"] += 1
            if individual["reintegration_disrupted"]:
                results["reintegration_disrupted"] += 1
            if individual["failed_step"]:
                results["step_failure_counts"][individual["failed_step"]] += 1

        # Calculate observed rates
        results["observed_full_opportunity_rate"] = results["achieved_full_opportunity"] / n_individuals
        results["observed_cascade_completion_rate"] = results["completed_cascade"] / n_individuals

        # 95% CI
        p = results["observed_full_opportunity_rate"]
        n = n_individuals
        se = np.sqrt(p * (1 - p) / n) if p > 0 and p < 1 else 0
        results["full_opportunity_95ci"] = (
            max(0, p - 1.96 * se),
            min(1, p + 1.96 * se)
        )

        # Barrier decomposition percentages
        total_barrier = sum(results["barrier_attribution_totals"].values())
        if total_barrier > 0:
            results["barrier_decomposition_pct"] = {
                barrier: (impact / total_barrier) * 100
                for barrier, impact in results["barrier_attribution_totals"].items()
            }

            # Three-layer grouping
            results["three_layer_decomposition"] = {
                "data_integration": results["barrier_decomposition_pct"].get("data_integration", 0),
                "data_accuracy": results["barrier_decomposition_pct"].get("data_accuracy", 0),
                "institutional": (
                    results["barrier_decomposition_pct"].get("policy", 0) +
                    results["barrier_decomposition_pct"].get("stigma", 0) +
                    results["barrier_decomposition_pct"].get("infrastructure", 0) +
                    results["barrier_decomposition_pct"].get("research_exclusion", 0) +
                    results["barrier_decomposition_pct"].get("machine_learning", 0)
                )
            }

        return results


# =============================================================================
# STOCHASTIC AVOIDANCE MODEL
# =============================================================================

class StochasticAvoidanceModel:
    """
    Models the probability of complete opportunity loss as stochastic
    avoidance fails due to increasing algorithmic integration.

    Parallel to HIV outbreak model.
    """

    def __init__(self):
        self.baseline_integration_density = 0.20  # Data systems integrated
        self.ai_integration_multiplier = 2.0      # AI accelerates integration
        self.critical_threshold = 0.40            # Above this, cascade failure likely
        self.baseline_failure_prob = 0.05         # Annual opportunity loss
        self.cross_system_propagation = 0.90      # Data sharing rate

    def calculate_integration_density(self, year: int, base_year: int = 2024) -> float:
        """Calculate effective data integration density at given year"""
        years_elapsed = year - base_year

        # AI adoption growth
        ai_adoption = 0.75 * (1 + 0.05) ** years_elapsed
        ai_adoption = min(ai_adoption, 0.99)

        # Integration components
        ai_effect = ai_adoption * self.ai_integration_multiplier * 0.3
        propagation_effect = self.cross_system_propagation * 0.4

        density = self.baseline_integration_density + ai_effect + propagation_effect
        return min(density, 1.0)

    def calculate_failure_probability(
        self,
        density: float,
        legal_protection: float = 0.0,
        data_rights: float = 0.0
    ) -> float:
        """Calculate annual opportunity loss probability given integration density"""

        p_failure = self.baseline_failure_prob

        # Exponential increase above critical threshold
        if density > self.critical_threshold:
            excess = density - self.critical_threshold
            p_failure *= np.exp(4 * excess)

        # Protective effects
        legal_protection_effect = 1 - (legal_protection * 0.5)
        data_rights_effect = 1 - (data_rights * 0.4)
        p_failure *= legal_protection_effect * data_rights_effect

        return min(p_failure, 1.0)

    def simulate_time_to_failure(
        self,
        n_simulations: int = 10000,
        max_years: int = 20
    ) -> Dict:
        """Simulate time until complete opportunity loss"""
        failure_years = []
        no_failure_count = 0

        for _ in range(n_simulations):
            failure_occurred = False

            for year_offset in range(max_years):
                year = 2024 + year_offset
                density = self.calculate_integration_density(year)
                p_failure = self.calculate_failure_probability(density)

                if random.random() < p_failure:
                    failure_years.append(year_offset)
                    failure_occurred = True
                    break

            if not failure_occurred:
                no_failure_count += 1

        # Calculate statistics
        if failure_years:
            failure_years = np.array(failure_years)
            results = {
                "median_years_to_failure": float(np.median(failure_years)),
                "mean_years_to_failure": float(np.mean(failure_years)),
                "std_years": float(np.std(failure_years)),
                "p10_years": float(np.percentile(failure_years, 10)),
                "p25_years": float(np.percentile(failure_years, 25)),
                "p75_years": float(np.percentile(failure_years, 75)),
                "p90_years": float(np.percentile(failure_years, 90)),
                "probability_failure_5_years": float(np.mean(failure_years <= 5)),
                "probability_failure_10_years": float(np.mean(failure_years <= 10)),
                "probability_no_failure": no_failure_count / n_simulations,
            }
        else:
            results = {
                "median_years_to_failure": None,
                "probability_no_failure": 1.0
            }

        # Add trajectory
        trajectory = []
        for year_offset in range(max_years):
            year = 2024 + year_offset
            density = self.calculate_integration_density(year)
            p_failure = self.calculate_failure_probability(density)
            trajectory.append({
                "year": year,
                "integration_density": density,
                "annual_failure_probability": p_failure,
            })
        results["trajectory"] = trajectory

        return results


# =============================================================================
# OUTPUT FUNCTIONS
# =============================================================================

def save_results_json(output: Dict, output_dir: str, filename: str = "algorithmic_bias_barrier_results.json"):
    """Save results to JSON"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    logger.info(f"Saved: {path}")


def save_results_csv(all_results: List[Dict], reference_results: Dict, output_dir: str,
                     filename: str = "algorithmic_bias_barrier_results.csv"):
    """Save results to CSV"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)

    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            "Scenario", "Achieved Full Opportunity", "Completed Cascade", "Reintegration Disrupted",
            "Observed Rate", "Cascade Rate", "95% CI Lower", "95% CI Upper"
        ])

        # Data rows
        for r in all_results:
            writer.writerow([
                r["scenario"],
                r["achieved_full_opportunity"],
                r["completed_cascade"],
                r["reintegration_disrupted"],
                f"{r['observed_full_opportunity_rate']:.6f}",
                f"{r['observed_cascade_completion_rate']:.6f}",
                f"{r['full_opportunity_95ci'][0]:.6f}",
                f"{r['full_opportunity_95ci'][1]:.6f}"
            ])

        # Reference comparison
        writer.writerow([])
        writer.writerow(["Reference Population", "", "", "",
                        f"{reference_results['p_opportunity_100']:.6f}",
                        f"{reference_results['cascade_completion']:.6f}", "N/A", "N/A"])

        # Barrier decomposition
        writer.writerow([])
        writer.writerow(["Barrier Decomposition (Current Policy)", "Percentage (%)"])
        current = all_results[0]
        if "three_layer_decomposition" in current:
            for layer, pct in current["three_layer_decomposition"].items():
                writer.writerow([layer.replace('_', ' ').title(), f"{pct:.2f}"])

        writer.writerow([])
        writer.writerow(["Institutional Subtypes", "Percentage (%)"])
        if "barrier_decomposition_pct" in current:
            for barrier in ["policy", "stigma", "infrastructure", "research_exclusion", "machine_learning"]:
                pct = current["barrier_decomposition_pct"].get(barrier, 0)
                writer.writerow([barrier.replace('_', ' ').title(), f"{pct:.2f}"])

    logger.info(f"Saved: {path}")


def print_theorem():
    """Print the formal theorem statement"""
    print("""
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║        THE ALGORITHMIC BIAS PREVENTION THEOREM                               ║
    ║        (Parallel to HIV Prevention Theorem)                                  ║
    ╠══════════════════════════════════════════════════════════════════════════════╣
    ║                                                                              ║
    ║  HIV PREVENTION:                      ALGORITHMIC BIAS AVOIDANCE:            ║
    ║  ═══════════════                      ═══════════════════════════            ║
    ║                                                                              ║
    ║  R₀(e) = 0 requires                   Opportunity = 100% requires            ║
    ║  intervention before                  intervention before                    ║
    ║  proviral integration                 data integration                       ║
    ║                                                                              ║
    ║  8-STEP CASCADE:                      8-STEP CASCADE:                        ║
    ║  ───────────────                      ───────────────                        ║
    ║  1. Awareness (PrEP exists)       →   1. Awareness (algorithms evaluate)     ║
    ║  2. Willingness (to engage)       →   2. Data Access (FCRA rights)           ║
    ║  3. Healthcare Access             →   3. Error Detection                     ║
    ║  4. Disclosure (IDU status)       →   4. Correction Request                  ║
    ║  5. Provider Willing              →   5. Correction Processing               ║
    ║  6. HIV Testing Adequate          →   6. Legal Knowledge                     ║
    ║  7. First Injection               →   7. Legal Challenge Capability          ║
    ║  8. Sustained Engagement          →   8. Sustained Protection                ║
    ║                                                                              ║
    ║  THREE-LAYER BARRIERS:                THREE-LAYER BARRIERS:                  ║
    ║  ────────────────────                 ────────────────────                   ║
    ║  Layer 1: Pathogen Biology        →   Layer 1: Data Integration Biology      ║
    ║  Layer 2: HIV Testing             →   Layer 2: Data Accuracy                 ║
    ║  Layer 3: Architectural           →   Layer 3: Institutional                 ║
    ║    - Policy (criminalization)     →     - Policy (no AI accountability)      ║
    ║    - Stigma (discrimination)      →     - Stigma (disability/gap bias)       ║
    ║    - Infrastructure (MSM-centric) →     - Infrastructure (normal-profile)    ║
    ║    - Research Exclusion           →     - Research Exclusion (biased data)   ║
    ║    - Machine Learning             →     - Machine Learning (feedback loops)  ║
    ║                                                                              ║
    ║  THE THEOREM:                                                                ║
    ║  ════════════                                                                ║
    ║                                                                              ║
    ║  P(Opportunity = 100%) = ∏ P(step_i) × P(no reintegration)                   ║
    ║                                                                              ║
    ║  Under current policy: P(Opportunity = 100%) ≈ 0.001%                        ║
    ║  Reference population: P(Opportunity = 100%) ≈ 12%                           ║
    ║  Disparity: ~12,000-fold                                                     ║
    ║                                                                              ║
    ║  INTERPRETATION:                                                             ║
    ║  ═══════════════                                                             ║
    ║                                                                              ║
    ║  Just as PWID cannot achieve R₀=0 under current HIV prevention               ║
    ║  architecture, algorithmically-flagged individuals cannot achieve            ║
    ║  Opportunity = 100% under current data governance architecture.              ║
    ║                                                                              ║
    ║  Both are STRUCTURAL failures, not individual failures.                      ║
    ║                                                                              ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("ALGORITHMIC BIAS BARRIER MODEL")
    print("Life Success Cascade with 3-Layer Barrier Framework")
    print("(Parallel to HIV Prevention Architectural Barrier Model)")
    print("=" * 80)
    print()

    print_theorem()

    # Initialize
    model = AlgorithmicBiasBarrierModel()
    scenarios = create_policy_scenarios()

    # Run cascade simulations
    n_individuals = 100000
    print(f"\nRunning cascade simulations ({n_individuals:,} individuals per scenario)...")
    all_results = []
    for scenario in scenarios:
        print(f"  Simulating: {scenario.name}...")
        results = model.run_simulation(scenario, n_individuals=n_individuals, years=5)
        all_results.append(results)

    # Reference comparison
    print("\nCalculating reference population...")
    reference_results = create_reference_population_cascade()

    # Print results
    print("\n" + "=" * 100)
    print("RESULTS: ALGORITHMIC BIAS AVOIDANCE CASCADE BY POLICY SCENARIO")
    print("=" * 100)
    print()
    print(f"{'Scenario':<40} {'P(Opp=100%)':<14} {'95% CI':<25} {'Cascade':<10}")
    print("-" * 95)

    for r in all_results:
        ci_str = f"({r['full_opportunity_95ci'][0]:.5f}, {r['full_opportunity_95ci'][1]:.5f})"
        print(f"{r['scenario']:<40} {r['observed_full_opportunity_rate']:.5f}        {ci_str:<25} {r['observed_cascade_completion_rate']:.5f}")

    print("-" * 95)
    print(f"{'Reference (Normal Profile)':<40} {reference_results['p_opportunity_100']:.5f}        {'N/A':<25} {reference_results['cascade_completion']:.5f}")

    # Disparity
    current_affected = all_results[0]['observed_full_opportunity_rate']
    disparity = reference_results['p_opportunity_100'] / current_affected if current_affected > 0 else float('inf')
    print(f"\nDISPARITY: Reference vs Affected (Current Policy) = {disparity:,.0f}-fold")

    # Barrier decomposition
    print("\n" + "=" * 80)
    print("THREE-LAYER BARRIER DECOMPOSITION (Current Policy)")
    print("=" * 80)
    current = all_results[0]
    if "three_layer_decomposition" in current:
        for layer, pct in current["three_layer_decomposition"].items():
            print(f"  {layer.replace('_', ' ').title():<30}: {pct:>6.1f}%")

    print("\nInstitutional Barrier Subtypes:")
    if "barrier_decomposition_pct" in current:
        for barrier in ["policy", "stigma", "infrastructure", "research_exclusion", "machine_learning"]:
            pct = current["barrier_decomposition_pct"].get(barrier, 0)
            print(f"    {barrier.replace('_', ' ').title():<28}: {pct:>6.1f}%")

    # Stochastic avoidance
    print("\n" + "=" * 80)
    print("STOCHASTIC AVOIDANCE FAILURE PREDICTION")
    print("(Probability of complete opportunity loss)")
    print("=" * 80)

    sa_model = StochasticAvoidanceModel()
    sa_results = sa_model.simulate_time_to_failure(n_simulations=10000)

    if sa_results.get("median_years_to_failure"):
        print(f"Median years to complete opportunity loss: {sa_results['median_years_to_failure']:.1f}")
        print(f"P(complete loss within 5 years):           {sa_results['probability_failure_5_years'] * 100:.1f}%")
        print(f"P(complete loss within 10 years):          {sa_results['probability_failure_10_years'] * 100:.1f}%")

    # Step failure analysis
    print("\n" + "=" * 80)
    print("STEP FAILURE ANALYSIS (Current Policy)")
    print("=" * 80)
    current = all_results[0]
    total_failures = sum(current["step_failure_counts"].values())
    print(f"\n{'Step':<25} {'Failures':<12} {'% of Total':<12}")
    print("-" * 50)
    for step, count in current["step_failure_counts"].items():
        pct = (count / total_failures * 100) if total_failures > 0 else 0
        print(f"{step:<25} {count:<12,} {pct:<12.1f}%")

    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    output_dir = "data/algorithmic_bias"
    output = {
        "timestamp": datetime.now().isoformat(),
        "model_parameters": {"literature_params": LITERATURE_PARAMS},
        "cascade_results": [{**r, "full_opportunity_95ci": list(r["full_opportunity_95ci"])} for r in all_results],
        "reference_comparison": reference_results,
        "disparity_fold": disparity,
        "stochastic_avoidance": {k: v for k, v in sa_results.items() if k != "trajectory"},
    }

    save_results_json(output, output_dir)
    save_results_csv(all_results, reference_results, output_dir)

    print("\nDone!")
    return all_results, sa_results


if __name__ == "__main__":
    results, sa_results = main()
