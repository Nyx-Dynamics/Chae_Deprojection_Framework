"""
Counterfactual Fairness Estimation
==================================
PRIORITY 4: High impact for bias model - quantifies "what if" scenarios

Based on: Kusner et al. (2017) "Counterfactual Fairness"
          Zhang & Bareinboim (2018) "Fairness in Decision-Making"

Implements:
- Counterfactual outcome estimation
- Individual fairness metrics  
- Group fairness comparison
- Policy counterfactuals

Impact: Answers "What would happen if protected status changed?"
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
import json
from scipy import stats


class FairnessMetric(Enum):
    """Types of fairness metrics."""
    DEMOGRAPHIC_PARITY = "demographic_parity"
    EQUALIZED_ODDS = "equalized_odds"
    COUNTERFACTUAL_FAIRNESS = "counterfactual_fairness"
    INDIVIDUAL_FAIRNESS = "individual_fairness"


@dataclass
class Individual:
    """Individual with features and outcomes."""
    id: str
    protected_attr: int          # 0 = reference, 1 = flagged
    features: Dict[str, float]   # Non-protected features
    outcome: float               # Actual outcome (opportunity)
    counterfactual_outcome: Optional[float] = None  # Outcome under different A


@dataclass
class CounterfactualResult:
    """Result of counterfactual analysis."""
    individual_id: str
    factual_protected: int
    factual_outcome: float
    counterfactual_protected: int
    counterfactual_outcome: float
    individual_cf_gap: float     # |Y - Y_cf|
    unfair: bool                 # CF gap > threshold


@dataclass
class GroupFairnessMetrics:
    """Group-level fairness metrics."""
    demographic_parity_gap: float  # P(Y=1|A=0) - P(Y=1|A=1)
    equalized_odds_gap: float      # Max gap in TPR/FPR across groups
    counterfactual_fairness_gap: float  # Avg |Y - Y_cf|
    disparate_impact_ratio: float  # P(Y=1|A=1) / P(Y=1|A=0)


class StructuralCausalModel:
    """
    Structural Causal Model for counterfactual estimation.
    
    Standard Fairness Model:
    U → A, U → Y
    A → M → Y
    A → Y (possibly)
    
    where:
    - A: Protected attribute
    - M: Mediators (barriers in your model)
    - Y: Outcome
    - U: Unobserved confounders
    """
    
    def __init__(self,
                 structural_equations: Dict[str, Callable],
                 noise_distributions: Dict[str, Callable],
                 seed: int = 42):
        """
        Args:
            structural_equations: {var: f(parents, noise)}
            noise_distributions: {var: noise_sampler()}
        """
        self.structural_equations = structural_equations
        self.noise_distributions = noise_distributions
        self.rng = np.random.default_rng(seed)
        
    def sample_noise(self, n: int = 1) -> Dict[str, np.ndarray]:
        """Sample exogenous noise variables."""
        return {
            var: self.noise_distributions[var](n, self.rng)
            for var in self.noise_distributions
        }
    
    def forward(self, noise: Dict[str, np.ndarray], 
                interventions: Optional[Dict[str, float]] = None) -> Dict[str, np.ndarray]:
        """
        Forward pass through SCM.
        
        Args:
            noise: Exogenous noise samples
            interventions: do(var=value) interventions
        """
        interventions = interventions or {}
        values = {}
        
        # Topological order (simplified - assume specific order)
        order = ['U_ses', 'A', 'M_policy', 'M_infrastructure', 'M_ml', 'M_stigma', 'Y']
        
        for var in order:
            if var in interventions:
                # Intervention: set value directly
                n = len(list(noise.values())[0])
                values[var] = np.full(n, interventions[var])
            elif var in self.structural_equations:
                # Compute from structural equation
                values[var] = self.structural_equations[var](values, noise)
            elif var in noise:
                # Exogenous variable
                values[var] = noise[var]
        
        return values
    
    def counterfactual(self, 
                       observed: Dict[str, float],
                       intervention: Dict[str, float],
                       n_samples: int = 100) -> Dict[str, float]:
        """
        Three-step counterfactual computation (Pearl):
        1. Abduction: Infer noise from observations
        2. Action: Apply intervention
        3. Prediction: Compute counterfactual
        
        Uses Monte Carlo for uncertainty.
        """
        cf_outcomes = []
        
        for _ in range(n_samples):
            # Step 1: Abduction - infer noise that would produce observed values
            inferred_noise = self._abduct_noise(observed)
            
            # Step 2 & 3: Action and Prediction
            cf_values = self.forward(
                noise={k: np.array([v]) for k, v in inferred_noise.items()},
                interventions=intervention
            )
            
            cf_outcomes.append({k: v[0] if isinstance(v, np.ndarray) else v 
                               for k, v in cf_values.items()})
        
        # Average over samples
        result = {}
        for key in cf_outcomes[0]:
            values = [cf[key] for cf in cf_outcomes]
            result[key] = np.mean(values)
            result[f'{key}_std'] = np.std(values)
        
        return result
    
    def _abduct_noise(self, observed: Dict[str, float]) -> Dict[str, float]:
        """
        Abduction step: Infer noise from observations.
        """
        noise = {}
        
        for var in self.noise_distributions:
            if var == 'U_ses':
                # Infer SES from observed barriers (proxy)
                if 'M_infrastructure' in observed:
                    noise[var] = -observed['M_infrastructure'] * 2 + self.rng.normal(0, 0.1)
                else:
                    noise[var] = self.rng.normal(0, 0.5)
            else:
                # Sample from prior with small variance
                noise[var] = self.noise_distributions[var](1, self.rng)[0] * 0.5
        
        return noise


class AlgorithmicBiasSCM(StructuralCausalModel):
    """
    SCM specialized for algorithmic bias cascade.
    
    Structure:
    U_ses ~ N(0, 1)
    A = f(U_ses) + noise  [protected status]
    M_i = g_i(A, U_ses) + noise_i  [barrier mediators]
    Y = h(A, M, U_ses) + noise_y  [outcome]
    """
    
    # Barrier effect sizes from your model
    BARRIER_EFFECTS = {
        'policy': 0.356,
        'infrastructure': 0.333,
        'ml_bias': 0.115,
        'stigma': 0.092,
    }
    
    def __init__(self,
                 reference_opportunity: float = 0.078,
                 flagged_opportunity: float = 0.00001,
                 seed: int = 42):
        
        self.reference_opportunity = reference_opportunity
        self.flagged_opportunity = flagged_opportunity
        
        # Define structural equations
        structural_equations = {
            'A': self._eq_A,
            'M_policy': self._eq_M_policy,
            'M_infrastructure': self._eq_M_infrastructure,
            'M_ml': self._eq_M_ml,
            'M_stigma': self._eq_M_stigma,
            'Y': self._eq_Y,
        }
        
        # Define noise distributions
        noise_distributions = {
            'U_ses': lambda n, rng: rng.normal(0, 1, n),
            'U_a': lambda n, rng: rng.normal(0, 0.1, n),
            'U_policy': lambda n, rng: rng.normal(0, 0.05, n),
            'U_infra': lambda n, rng: rng.normal(0, 0.05, n),
            'U_ml': lambda n, rng: rng.normal(0, 0.05, n),
            'U_stigma': lambda n, rng: rng.normal(0, 0.05, n),
            'U_y': lambda n, rng: rng.normal(0, 0.01, n),
        }
        
        super().__init__(structural_equations, noise_distributions, seed)
    
    def _eq_A(self, values: Dict, noise: Dict) -> np.ndarray:
        """Protected attribute equation."""
        u_ses = noise['U_ses']
        u_a = noise['U_a']
        # Higher SES -> less likely to be flagged
        prob = 1 / (1 + np.exp(-(0.5 - u_ses * 0.3 + u_a)))
        return (prob > 0.5).astype(float)
    
    def _eq_M_policy(self, values: Dict, noise: Dict) -> np.ndarray:
        """Policy barrier: higher for flagged (A=1)"""
        A = values['A']
        u = noise['U_policy']
        return self.BARRIER_EFFECTS['policy'] * A + 0.02 * (1 - A) + u
    
    def _eq_M_infrastructure(self, values: Dict, noise: Dict) -> np.ndarray:
        """Infrastructure barrier - also affected by SES"""
        A = values['A']
        u_ses = noise['U_ses']
        u = noise['U_infra']
        return self.BARRIER_EFFECTS['infrastructure'] * A - 0.05 * u_ses + u
    
    def _eq_M_ml(self, values: Dict, noise: Dict) -> np.ndarray:
        """ML bias barrier"""
        A = values['A']
        u = noise['U_ml']
        return self.BARRIER_EFFECTS['ml_bias'] * A + 0.01 * (1 - A) + u
    
    def _eq_M_stigma(self, values: Dict, noise: Dict) -> np.ndarray:
        """Stigma barrier"""
        A = values['A']
        u = noise['U_stigma']
        return self.BARRIER_EFFECTS['stigma'] * A + u
    
    def _eq_Y(self, values: Dict, noise: Dict) -> np.ndarray:
        """Outcome equation: opportunity rate"""
        A = values['A']
        M_policy = values['M_policy']
        M_infra = values['M_infrastructure']
        M_ml = values['M_ml']
        M_stigma = values['M_stigma']
        u_y = noise['U_y']
        
        # Total barrier effect
        total_barrier = M_policy + M_infra + M_ml + M_stigma
        total_barrier = np.clip(total_barrier, 0, 0.9999)
        
        # Outcome
        Y = self.reference_opportunity * (1 - total_barrier) + u_y
        return np.clip(Y, 0, 1)


class CounterfactualFairnessAnalyzer:
    """
    Analyze counterfactual fairness for algorithmic bias model.
    """
    
    def __init__(self, scm: StructuralCausalModel, seed: int = 42):
        self.scm = scm
        self.rng = np.random.default_rng(seed)
        
    def generate_population(self, n: int) -> List[Individual]:
        """Generate synthetic population."""
        noise = self.scm.sample_noise(n)
        values = self.scm.forward(noise)
        
        individuals = []
        for i in range(n):
            ind = Individual(
                id=f"ind_{i:05d}",
                protected_attr=int(values['A'][i]),
                features={
                    'M_policy': float(values['M_policy'][i]),
                    'M_infrastructure': float(values['M_infrastructure'][i]),
                    'M_ml': float(values['M_ml'][i]),
                    'M_stigma': float(values['M_stigma'][i]),
                },
                outcome=float(values['Y'][i])
            )
            individuals.append(ind)
        
        return individuals
    
    def compute_counterfactual(self, individual: Individual,
                               n_mc_samples: int = 50) -> CounterfactualResult:
        """
        Compute counterfactual outcome for individual.
        
        "What would this individual's outcome be if their protected
        attribute were different?"
        """
        # Current state
        observed = {
            'A': individual.protected_attr,
            'Y': individual.outcome,
            **individual.features
        }
        
        # Counterfactual intervention: flip protected attribute
        cf_A = 1 - individual.protected_attr
        cf_values = self.scm.counterfactual(observed, {'A': cf_A}, n_samples=n_mc_samples)
        
        cf_outcome = cf_values.get('Y', individual.outcome)
        cf_gap = abs(individual.outcome - cf_outcome)
        
        return CounterfactualResult(
            individual_id=individual.id,
            factual_protected=individual.protected_attr,
            factual_outcome=individual.outcome,
            counterfactual_protected=int(cf_A),
            counterfactual_outcome=cf_outcome,
            individual_cf_gap=cf_gap,
            unfair=cf_gap > 0.01  # Threshold for unfairness
        )
    
    def analyze_population(self, individuals: List[Individual],
                           verbose: bool = True) -> Dict[str, Any]:
        """
        Full counterfactual fairness analysis on population.
        """
        if verbose:
            print("Computing counterfactuals for population...")
        
        # Compute counterfactuals for all
        cf_results = []
        for i, ind in enumerate(individuals):
            cf_results.append(self.compute_counterfactual(ind))
            if verbose and (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(individuals)}")
        
        # Group by protected attribute
        reference = [ind for ind in individuals if ind.protected_attr == 0]
        flagged = [ind for ind in individuals if ind.protected_attr == 1]
        
        # Group statistics
        ref_outcomes = [ind.outcome for ind in reference]
        flag_outcomes = [ind.outcome for ind in flagged]
        
        # Handle empty groups
        mean_ref = np.mean(ref_outcomes) if ref_outcomes else 0
        mean_flag = np.mean(flag_outcomes) if flag_outcomes else 0
        
        # Fairness metrics
        demographic_parity_gap = mean_ref - mean_flag
        disparate_impact = mean_flag / mean_ref if mean_ref > 0 else 0
        
        # Counterfactual fairness gap
        cf_gaps = [r.individual_cf_gap for r in cf_results]
        avg_cf_gap = np.mean(cf_gaps)
        
        # Count unfair individuals
        n_unfair = sum(1 for r in cf_results if r.unfair)
        
        # Chae-style analysis: potential gain for flagged if treated as reference
        cf_flag_to_ref = [r for r in cf_results if r.factual_protected == 1]
        if cf_flag_to_ref:
            potential_gains = [r.counterfactual_outcome - r.factual_outcome 
                             for r in cf_flag_to_ref]
            avg_potential_gain = np.mean(potential_gains)
            gain_fold = (np.mean([r.counterfactual_outcome for r in cf_flag_to_ref]) / 
                        np.mean([r.factual_outcome for r in cf_flag_to_ref])
                        if np.mean([r.factual_outcome for r in cf_flag_to_ref]) > 0 else float('inf'))
        else:
            avg_potential_gain = 0
            gain_fold = 1
        
        return {
            'population_stats': {
                'n_total': len(individuals),
                'n_reference': len(reference),
                'n_flagged': len(flagged),
                'mean_outcome_reference': mean_ref,
                'mean_outcome_flagged': mean_flag,
                'std_outcome_reference': np.std(ref_outcomes) if ref_outcomes else 0,
                'std_outcome_flagged': np.std(flag_outcomes) if flag_outcomes else 0,
            },
            'group_fairness': {
                'demographic_parity_gap': demographic_parity_gap,
                'disparate_impact_ratio': disparate_impact,
                'gap_as_pct_of_reference': demographic_parity_gap / mean_ref * 100 if mean_ref > 0 else 0,
            },
            'counterfactual_fairness': {
                'avg_individual_cf_gap': avg_cf_gap,
                'max_individual_cf_gap': max(cf_gaps) if cf_gaps else 0,
                'n_unfair_individuals': n_unfair,
                'pct_unfair': n_unfair / len(individuals) * 100 if individuals else 0,
            },
            'chae_counterfactual_analysis': {
                'avg_potential_gain_for_flagged': avg_potential_gain,
                'potential_improvement_fold': gain_fold,
                'interpretation': (
                    f"If flagged individuals were treated as reference, "
                    f"their outcomes would improve by {avg_potential_gain:.4f} on average "
                    f"({gain_fold:.1f}x improvement)"
                ),
            },
            'individual_results_sample': [
                {
                    'id': r.individual_id,
                    'factual_A': r.factual_protected,
                    'factual_Y': r.factual_outcome,
                    'cf_Y': r.counterfactual_outcome,
                    'cf_gap': r.individual_cf_gap,
                    'unfair': r.unfair,
                }
                for r in cf_results[:10]  # First 10 as sample
            ]
        }
    
    def policy_counterfactual(self, 
                              individuals: List[Individual],
                              policy_intervention: Dict[str, float]) -> Dict[str, Any]:
        """
        Analyze effect of policy intervention.
        
        E.g., "What if we reduced policy barrier by 50%?"
        
        Args:
            policy_intervention: {barrier_name: new_value}
        """
        # Run counterfactual with policy change
        results_before = []
        results_after = []
        
        for ind in individuals:
            # Before intervention
            results_before.append(ind.outcome)
            
            # After intervention - modify barriers
            observed = {
                'A': ind.protected_attr,
                'Y': ind.outcome,
                **ind.features
            }
            
            # Apply policy intervention
            cf_values = self.scm.counterfactual(observed, policy_intervention)
            results_after.append(cf_values.get('Y', ind.outcome))
        
        # Analyze by group
        flagged_idx = [i for i, ind in enumerate(individuals) if ind.protected_attr == 1]
        reference_idx = [i for i, ind in enumerate(individuals) if ind.protected_attr == 0]
        
        return {
            'intervention': policy_intervention,
            'overall': {
                'mean_before': np.mean(results_before),
                'mean_after': np.mean(results_after),
                'improvement': np.mean(results_after) - np.mean(results_before),
            },
            'flagged_group': {
                'mean_before': np.mean([results_before[i] for i in flagged_idx]) if flagged_idx else 0,
                'mean_after': np.mean([results_after[i] for i in flagged_idx]) if flagged_idx else 0,
                'improvement': (np.mean([results_after[i] for i in flagged_idx]) - 
                              np.mean([results_before[i] for i in flagged_idx])) if flagged_idx else 0,
            },
            'reference_group': {
                'mean_before': np.mean([results_before[i] for i in reference_idx]) if reference_idx else 0,
                'mean_after': np.mean([results_after[i] for i in reference_idx]) if reference_idx else 0,
            },
            'disparity_change': {
                'gap_before': (np.mean([results_before[i] for i in reference_idx]) - 
                              np.mean([results_before[i] for i in flagged_idx])) if flagged_idx and reference_idx else 0,
                'gap_after': (np.mean([results_after[i] for i in reference_idx]) - 
                             np.mean([results_after[i] for i in flagged_idx])) if flagged_idx and reference_idx else 0,
            }
        }


def demo_counterfactual_fairness():
    """Demonstrate counterfactual fairness analysis."""
    print("=" * 70)
    print("COUNTERFACTUAL FAIRNESS ANALYSIS")
    print("=" * 70)
    
    # Create SCM
    scm = AlgorithmicBiasSCM(
        reference_opportunity=0.078,
        flagged_opportunity=0.00001,
        seed=42
    )
    
    # Create analyzer
    analyzer = CounterfactualFairnessAnalyzer(scm, seed=42)
    
    # Generate population
    print("\n[1] Generating synthetic population...")
    population = analyzer.generate_population(n=500)
    
    n_ref = sum(1 for p in population if p.protected_attr == 0)
    n_flag = sum(1 for p in population if p.protected_attr == 1)
    print(f"  Generated {len(population)} individuals: {n_ref} reference, {n_flag} flagged")
    
    # Analyze population
    print("\n[2] Analyzing counterfactual fairness...")
    results = analyzer.analyze_population(population, verbose=True)
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print("\n[POPULATION STATISTICS]")
    stats = results['population_stats']
    print(f"  Reference: n={stats['n_reference']}, mean outcome={stats['mean_outcome_reference']:.4f}")
    print(f"  Flagged:   n={stats['n_flagged']}, mean outcome={stats['mean_outcome_flagged']:.4f}")
    
    print("\n[GROUP FAIRNESS METRICS]")
    gf = results['group_fairness']
    print(f"  Demographic parity gap: {gf['demographic_parity_gap']:.4f}")
    print(f"  Disparate impact ratio: {gf['disparate_impact_ratio']:.4f}")
    print(f"  Gap as % of reference:  {gf['gap_as_pct_of_reference']:.1f}%")
    
    print("\n[COUNTERFACTUAL FAIRNESS]")
    cf = results['counterfactual_fairness']
    print(f"  Avg individual CF gap: {cf['avg_individual_cf_gap']:.4f}")
    print(f"  Max individual CF gap: {cf['max_individual_cf_gap']:.4f}")
    print(f"  % unfair individuals:  {cf['pct_unfair']:.1f}%")
    
    print("\n[CHAE-STYLE COUNTERFACTUAL ANALYSIS]")
    chae = results['chae_counterfactual_analysis']
    print(f"  {chae['interpretation']}")
    
    # Policy intervention analysis
    print("\n[3] Testing policy interventions...")
    
    interventions = [
        {'M_policy': 0.05},  # Reduce policy barrier
        {'M_ml': 0.02},      # Reduce ML bias
        {'M_policy': 0.05, 'M_infrastructure': 0.05},  # Combined
    ]
    
    for interv in interventions:
        result = analyzer.policy_counterfactual(population, interv)
        print(f"\n  Intervention: {interv}")
        print(f"    Flagged improvement: {result['flagged_group']['improvement']:.4f}")
        print(f"    Disparity change: {result['disparity_change']['gap_before']:.4f} → "
              f"{result['disparity_change']['gap_after']:.4f}")
    
    # Save results
    with open('counterfactual_fairness_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n\nResults saved to counterfactual_fairness_results.json")
    return results


if __name__ == "__main__":
    demo_counterfactual_fairness()
