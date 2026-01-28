# Step-by-Step Instructions: Running the Enhancement Modules

## Complete Guide for HIV Noise Decorrelation & Algorithmic Bias Models

---

## Table of Contents
1. [Prerequisites & Setup](#1-prerequisites--setup)
2. [Running Priority 1: ABC-SMC Inference](#2-running-priority-1-abc-smc-inference)
3. [Running Priority 2: Causal Path Decomposition](#3-running-priority-2-causal-path-decomposition)
4. [Running Priority 3: Sobol Sensitivity Analysis](#4-running-priority-3-sobol-sensitivity-analysis)
5. [Running Priority 4: Counterfactual Fairness](#5-running-priority-4-counterfactual-fairness)
6. [Running Priority 5: OU Noise Model](#6-running-priority-5-ou-noise-model)
7. [Running Priority 6: Integrated Framework](#7-running-priority-6-integrated-framework)
8. [Integration with Your Existing Project](#8-integration-with-your-existing-project)
9. [Interpreting Results](#9-interpreting-results)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Prerequisites & Setup

### 1.1 System Requirements
```
- Python 3.9+ (you have this from MITx courses)
- 4GB RAM minimum (8GB recommended for large simulations)
- ~100MB disk space for results
```

### 1.2 Create Project Directory
```bash
# Option A: In your existing PyCharm project
cd ~/PycharmProjects/HIV_Noise_Decorrelation
mkdir -p src/enhancements
cd src/enhancements

# Option B: Standalone directory
mkdir -p ~/enhancement_modules
cd ~/enhancement_modules
```

### 1.3 Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Mac/Linux
# OR: venv\Scripts\activate  # On Windows

# Install required packages
pip install numpy scipy pandas matplotlib seaborn

# Optional but recommended
pip install tqdm  # Progress bars
pip install pytest  # Testing
```

### 1.4 Download the Module Files
Copy all priority files to your working directory:
```
enhancement_modules/
├── priority1_abc_smc_inference.py
├── priority2_causal_path_decomposition.py
├── priority3_sobol_sensitivity.py
├── priority4_counterfactual_fairness.py
├── priority5_ou_noise_model.py
├── priority6_integrated_framework.py
├── LITERATURE_SEARCH_RESULTS.md
└── ENHANCEMENT_MODULES_SUMMARY.md
```

### 1.5 Verify Installation
```bash
python -c "import numpy; import scipy; print('Ready!')"
```

---

## 2. Running Priority 1: ABC-SMC Inference

### What It Does
- Estimates posterior distributions for ξ (correlation length)
- Uses Chae-style anchor calibration (healthy/chronic → acute)
- Bypasses intractable likelihood in your SSE model

### 2.1 Quick Demo Run
```bash
cd ~/enhancement_modules
python priority1_abc_smc_inference.py
```

**Expected output:**
```
ABC-SMC Demo with Synthetic SSE Data
==================================================
ABC-SMC: Initializing from prior...
  Initial: 200 particles, distance range [0.0234, 0.8912]
ABC-SMC iteration 1, ε=0.5000...
  Accepted 200 particles, rate=0.142, distance range [0.0189, 0.4891]
...
Results saved to abc_smc_results.json
```

### 2.2 Custom Run with Your Data
```python
# Create file: run_abc_custom.py

from priority1_abc_smc_inference import SSEABCInference
import json

# Your observed data from SSE simulations
observed_data = {
    'none': {'gamma_mean': 1.300, 'gamma_std': 0.136, 'n_trajs': 12},
    'art_controlled': {'gamma_mean': 1.308, 'gamma_std': 0.133, 'n_trajs': 12},
    'chronic': {'gamma_mean': 1.307, 'gamma_std': 0.132, 'n_trajs': 12},
    'acute': {'gamma_mean': 1.244, 'gamma_std': 0.130, 'n_trajs': 12},
}

# Define your simulator function (connects to your SSE code)
def my_sse_simulator(params):
    """
    Replace this with your actual SSE simulation call.
    
    Input: params dict with 'corr_length_xi', 'Gamma_0', 'alpha_c', 'hiv_phase'
    Output: dict with 'gamma_fit', 't_half', etc.
    """
    # PLACEHOLDER - Replace with actual SSE call:
    # from your_sse_module import run_trial
    # result = run_trial(**params)
    # return result
    
    # Mock for testing:
    import numpy as np
    xi = params.get('corr_length_xi', 0.8)
    gamma = 0.05 * (1 + 0.1) / np.sqrt(xi) * 20
    return {'gamma_fit': gamma + np.random.normal(0, 0.1)}

# Run inference
inference = SSEABCInference(
    observed_data=observed_data,
    simulator_fn=my_sse_simulator,
    seed=42
)

results = inference.run_chae_inference(n_particles=500)

# Save results
with open('my_abc_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

print("\n=== KEY RESULTS ===")
print(f"Anchor ξ: {results['xi_comparison']['xi_anchor_mean']:.4f} ± {results['xi_comparison']['xi_anchor_std']:.4f}")
print(f"Acute ξ:  {results['xi_comparison']['xi_acute_mean']:.4f} ± {results['xi_comparison']['xi_acute_std']:.4f}")
print(f"P(acute protected): {results['chae_metrics']['P_acute_protected']:.4f}")
```

Run it:
```bash
python run_abc_custom.py
```

### 2.3 Connect to Your Actual SSE Code
```python
# In run_abc_custom.py, replace the mock simulator with:

import sys
sys.path.append('/path/to/your/sse/code')
from microtubule_quantum_coherence_full_simulation import SSESimulation

def my_sse_simulator(params):
    """Real SSE simulator."""
    sim = SSESimulation(
        corr_length_xi=params['corr_length_xi'],
        Gamma_0=params['Gamma_0'],
        alpha_c=params['alpha_c'],
    )
    result = sim.run_single_trajectory()
    return {
        'gamma_fit': result.gamma,
        't_half': result.t_half,
    }
```

---

## 3. Running Priority 2: Causal Path Decomposition

### What It Does
- Maps your 8-layer barrier cascade to a causal DAG
- Decomposes total disparity into barrier-specific contributions
- Identifies direct vs indirect discrimination

### 3.1 Quick Demo Run
```bash
python priority2_causal_path_decomposition.py
```

**Expected output:**
```
============================================================
CAUSAL PATH DECOMPOSITION FOR ALGORITHMIC BIAS
============================================================

[SUMMARY]
Reference opportunity: 0.0780
Flagged opportunity:   0.000010
Disparity fold:        7800x

[BARRIER RANKING BY CAUSAL CONTRIBUTION]
  policy              :  35.6%
  infrastructure      :  33.3%
  ml_bias             :  11.5%
  stigma              :   9.2%
  research_exclusion  :   5.7%
  data_accuracy       :   4.6%

[INTERVENTION ANALYSIS]
  Remove [policy]:
    → 35.6% disparity reduction
    → 2.8x improvement for flagged
...
```

### 3.2 Custom Run with Your Barrier Weights
```python
# Create file: run_causal_custom.py

from priority2_causal_path_decomposition import AlgorithmicBiasCausalModel

# Your custom barrier weights (from your model output)
class MyBiasModel(AlgorithmicBiasCausalModel):
    BARRIER_WEIGHTS = {
        'data_integration': 0.000,    # From your cascade
        'data_accuracy': 0.046,
        'policy': 0.356,
        'infrastructure': 0.333,
        'ml_bias': 0.115,
        'stigma': 0.092,
        'research_exclusion': 0.057,
    }

# Create model with your actual opportunity rates
model = MyBiasModel(
    reference_opportunity=0.078,    # 7.8% from your Chae anchor
    flagged_opportunity=0.00001     # Near-zero from your model
)

# Run full analysis
results = model.full_analysis()

# Print intervention analysis
print("\n=== INTERVENTION PRIORITIES ===")
for interv in results['intervention_analysis']:
    barriers = ', '.join(interv['intervention'])
    print(f"\nRemove [{barriers}]:")
    print(f"  Disparity reduction: {interv['relative_improvement']*100:.1f}%")
    print(f"  Flagged improvement: {interv['fold_improvement']:.1f}x")
```

Run it:
```bash
python run_causal_custom.py
```

---

## 4. Running Priority 3: Sobol Sensitivity Analysis

### What It Does
- Decomposes output variance by input parameter
- S1 = first-order (individual parameter effect)
- ST = total-order (parameter + all interactions)

### 4.1 Quick Demo Run
```bash
python priority3_sobol_sensitivity.py
```

**Expected output:**
```
============================================================
SOBOL SENSITIVITY ANALYSIS: HIV NOISE DECORRELATION
============================================================
Sobol Analysis: 5 parameters, 256 base samples
Total model evaluations: 3072

Evaluating A samples...
  Evaluated 100/256 samples...
...

[FIRST-ORDER INDICES (S1)]
  Param         S1        95% CI
  xi            0.412    [0.298, 0.521]
  Gamma_0       0.234    [0.142, 0.341]
  ...

[INTERPRETATION]
  Most influential parameter: xi
  → Prioritize measuring/calibrating xi
```

### 4.2 Custom Run for Your Model
```python
# Create file: run_sobol_custom.py

from priority3_sobol_sensitivity import SobolAnalyzer
import numpy as np

# Define your parameter ranges
parameter_ranges = {
    'xi': (0.3, 1.0),           # Correlation length range
    'Gamma_0': (0.02, 0.10),    # Base dephasing
    'alpha_c': (0.05, 0.15),    # Coherence coupling
    'T_K': (300, 320),          # Temperature
}

# Define your model function (scalar output)
def my_model(params):
    """
    Your model that returns a scalar output.
    Replace with actual SSE call.
    """
    xi = params['xi']
    G0 = params['Gamma_0']
    alpha = params['alpha_c']
    T = params['T_K']
    
    # Your physics equation here
    gamma = G0 * (1 + alpha) / np.sqrt(xi) * (T / 310)
    return np.log10(gamma)  # Log for stability

# Run Sobol analysis
analyzer = SobolAnalyzer(
    parameter_ranges=parameter_ranges,
    model_fn=my_model,
    n_samples=512,  # Increase for more precision
    seed=42
)

indices = analyzer.compute_indices(verbose=True)

# Print ranking
print("\n=== PARAMETER RANKING ===")
for param, st in indices.rank_by_total():
    s1 = indices.S1[param]
    interaction = st - s1
    print(f"{param:15s}: ST={st:.3f}, S1={s1:.3f}, Interaction={interaction:.3f}")
```

Run it:
```bash
python run_sobol_custom.py
```

---

## 5. Running Priority 4: Counterfactual Fairness

### What It Does
- Creates structural causal model (SCM) for your cascade
- Estimates counterfactual outcomes using Pearl's 3-step process
- Answers: "What if flagged individuals were treated as reference?"

### 5.1 Quick Demo Run
```bash
python priority4_counterfactual_fairness.py
```

**Expected output:**
```
======================================================================
COUNTERFACTUAL FAIRNESS ANALYSIS
======================================================================

[1] Generating synthetic population...
  Generated 500 individuals: 247 reference, 253 flagged

[2] Analyzing counterfactual fairness...
  Processed 100/500
  ...

[POPULATION STATISTICS]
  Reference: n=247, mean outcome=0.0782
  Flagged:   n=253, mean outcome=0.0012

[COUNTERFACTUAL FAIRNESS]
  Avg individual CF gap: 0.0654
  % unfair individuals:  89.2%

[CHAE-STYLE COUNTERFACTUAL ANALYSIS]
  If flagged individuals were treated as reference, their outcomes 
  would improve by 0.0642 on average (53.5x improvement)
```

### 5.2 Custom Run with Policy Interventions
```python
# Create file: run_counterfactual_custom.py

from priority4_counterfactual_fairness import (
    AlgorithmicBiasSCM, 
    CounterfactualFairnessAnalyzer
)

# Create SCM with your parameters
scm = AlgorithmicBiasSCM(
    reference_opportunity=0.078,
    flagged_opportunity=0.00001,
    seed=42
)

# Create analyzer
analyzer = CounterfactualFairnessAnalyzer(scm, seed=42)

# Generate population
population = analyzer.generate_population(n=1000)

# Run analysis
results = analyzer.analyze_population(population, verbose=True)

# Test specific policy interventions
print("\n=== POLICY INTERVENTION ANALYSIS ===")

interventions = [
    {'M_policy': 0.05},                    # Reduce policy barrier to 5%
    {'M_ml': 0.02},                        # Reduce ML bias to 2%
    {'M_policy': 0.05, 'M_infrastructure': 0.05},  # Combined
    {'M_policy': 0.0, 'M_ml': 0.0, 'M_infrastructure': 0.0},  # Remove all
]

for interv in interventions:
    result = analyzer.policy_counterfactual(population, interv)
    print(f"\nIntervention: {interv}")
    print(f"  Flagged improvement: {result['flagged_group']['improvement']:.4f}")
    print(f"  New disparity gap: {result['disparity_change']['gap_after']:.4f}")
```

Run it:
```bash
python run_counterfactual_custom.py
```

---

## 6. Running Priority 5: OU Noise Model

### What It Does
- Adds Ornstein-Uhlenbeck temporal correlation to dephasing
- Maps to quantum bath (Spin-Boson) model
- More realistic noise dynamics for acute vs chronic phases

### 6.1 Quick Demo Run
```bash
python priority5_ou_noise_model.py
```

**Expected output:**
```
======================================================================
ORNSTEIN-UHLENBECK DEPHASING MODEL FOR HIV
======================================================================

[1] Simulating all phases with OU noise...
  Simulating none...
  Simulating art_controlled...
  Simulating chronic...
  Simulating acute...

[PHASE-SPECIFIC RESULTS]
Phase                γ_mean       γ_std        t_half (ps)  ξ (nm)
--------------------------------------------------------------------
none                 0.0633       0.0051       10.95        0.79
art_controlled       0.0633       0.0051       10.95        0.79
chronic              0.0633       0.0064       10.95        0.79
acute                0.1176       0.0177       5.89         0.425

[CHAE ANALYSIS]
  Anchor γ: 0.0633 ± 0.0055
  Acute γ:  0.1176 ± 0.0177
  γ ratio (anchor/acute): 0.538
  P(γ_acute < γ_anchor): 0.0012
  Cohen's d: -4.123
```

### 6.2 Custom Run with Your Phase Parameters
```python
# Create file: run_ou_custom.py

from priority5_ou_noise_model import HIVPhaseOUModel, OUDephasingModel
import numpy as np

# Customize phase parameters
class MyPhaseModel(HIVPhaseOUModel):
    PHASE_PARAMS = {
        'healthy': {
            'xi': 0.790,
            'ou_theta': 1.0,    # Fast fluctuations
            'ou_sigma': 0.08,
        },
        'chronic': {
            'xi': 0.790,
            'ou_theta': 0.8,
            'ou_sigma': 0.10,
        },
        'acute': {
            'xi': 0.425,        # YOUR VALUE from manuscript
            'ou_theta': 0.5,    # Slower fluctuations (inflammation)
            'ou_sigma': 0.15,   # Higher volatility
        },
    }

# Run comparison
model = MyPhaseModel(gamma_0=0.05, seed=42)
results = model.compare_phases(
    phases=['healthy', 'chronic', 'acute'],
    t_final=100.0,
    n_trials=200
)

# Extract key metrics
print("\n=== CHAE-STYLE COMPARISON ===")
chae = results['chae_analysis']
print(f"Anchor γ: {chae['anchor_gamma_mean']:.4f} ± {chae['anchor_gamma_std']:.4f}")
print(f"Acute γ:  {chae['acute_gamma_mean']:.4f} ± {chae['acute_gamma_std']:.4f}")
print(f"ξ ratio (chronic/acute): {chae['xi_ratio']:.3f}")
print(f"P(γ_acute < γ_anchor): {chae['P_acute_protected']:.4f}")
print(f"Cohen's d: {chae['cohens_d']:.3f}")

# Interpretation
if chae['P_acute_protected'] > 0.95:
    print("\n✓ ACUTE PHASE SHOWS SIGNIFICANT PROTECTION")
else:
    print(f"\n⚠ P = {chae['P_acute_protected']:.3f} - consider more trials")
```

Run it:
```bash
python run_ou_custom.py
```

---

## 7. Running Priority 6: Integrated Framework

### What It Does
- Combines ALL enhancement methods
- Unified Chae-Causal-Quantum analysis
- Generates comprehensive results for manuscript

### 7.1 Quick Demo Run
```bash
python priority6_integrated_framework.py
```

**Expected output:**
```
================================================================================
  INTEGRATED CHAE-CAUSAL-QUANTUM FRAMEWORK DEMONSTRATION
================================================================================

────────────────────────────────────────────────────────────────────────────────
  MODEL 1: HIV NOISE DECORRELATION
────────────────────────────────────────────────────────────────────────────────
...
[Key Finding]
  anchor: γ stable across ['none', 'art_controlled', 'chronic']
  anomaly: γ reduced in acute (neuroprotection)
  mechanism: Reduced correlation length ξ → enhanced quantum coherence

────────────────────────────────────────────────────────────────────────────────
  MODEL 2: ALGORITHMIC BIAS EPIDEMIOLOGY
────────────────────────────────────────────────────────────────────────────────
...
[Key Finding]
  anchor: Reference population (7.8% success) - Chae calibration point
  anomaly: Flagged population (0.001% success) - disparity detection
  mechanism: Multi-layer barrier cascade
```

### 7.2 Custom Full Analysis
```python
# Create file: run_full_analysis.py

from priority6_integrated_framework import ChaeCausalFramework, ModelType, ChaeAnchorConfig

# ============ HIV MODEL ============
print("=" * 70)
print("HIV NOISE DECORRELATION ANALYSIS")
print("=" * 70)

# Custom config with your parameters
hiv_config = ChaeAnchorConfig(
    anchor_regimes=['none', 'art_controlled', 'chronic'],
    anomaly_regime='acute',
    anchor_param_ranges={
        'xi': (0.6, 1.0),
        'Gamma_0': (0.02, 0.10),
        'alpha_c': (0.05, 0.15),
    },
    anomaly_param_ranges={
        'xi': (0.3, 0.6),  # Your acute range
    },
    calibration_targets={
        'gamma_mean': 1.305,
        'gamma_std': 0.077,
    }
)

# Your observed data
hiv_data = {
    'none': {'gamma_mean': 1.300, 'gamma_std': 0.136},
    'art_controlled': {'gamma_mean': 1.308, 'gamma_std': 0.133},
    'chronic': {'gamma_mean': 1.307, 'gamma_std': 0.132},
    'acute': {'gamma_mean': 1.244, 'gamma_std': 0.130},
}

hiv_framework = ChaeCausalFramework(
    model_type=ModelType.HIV_DECORRELATION,
    config=hiv_config,
    seed=42
)

hiv_results = hiv_framework.run_full_analysis(
    observed_data=hiv_data,
    verbose=True
)

hiv_framework.save_results('hiv_full_analysis.json')

# ============ BIAS MODEL ============
print("\n" + "=" * 70)
print("ALGORITHMIC BIAS ANALYSIS")
print("=" * 70)

bias_config = ChaeAnchorConfig(
    anchor_regimes=['reference_population'],
    anomaly_regime='flagged_population',
    anchor_param_ranges={
        'base_opportunity': (0.05, 0.10),
    },
    anomaly_param_ranges={
        'policy_barrier': (0.2, 0.5),
        'infrastructure_barrier': (0.2, 0.5),
        'ml_bias_barrier': (0.05, 0.20),
    },
    calibration_targets={
        'opportunity': 0.078,
    }
)

bias_data = {
    'reference_population': {'opportunity': 0.078},
    'flagged_population': {'opportunity': 0.00001},
}

bias_framework = ChaeCausalFramework(
    model_type=ModelType.ALGORITHMIC_BIAS,
    config=bias_config,
    seed=42
)

bias_results = bias_framework.run_full_analysis(
    observed_data=bias_data,
    verbose=True
)

bias_framework.save_results('bias_full_analysis.json')

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print("\nOutput files:")
print("  - hiv_full_analysis.json")
print("  - bias_full_analysis.json")
```

Run it:
```bash
python run_full_analysis.py
```

---

## 8. Integration with Your Existing Project

### 8.1 PyCharm Project Structure
```
HIV_Noise_Decorrelation/
├── src/
│   ├── core/
│   │   ├── sse_mc_analytics.py          # Your existing SSE code
│   │   ├── sse_mc_analytics_patched.py  # Patched version
│   │   └── chae_deprojection.py         # Your deprojection engine
│   ├── enhancements/                     # NEW: Add these modules
│   │   ├── __init__.py
│   │   ├── abc_inference.py             # From priority1
│   │   ├── causal_decomposition.py      # From priority2
│   │   ├── sobol_sensitivity.py         # From priority3
│   │   ├── counterfactual.py            # From priority4
│   │   ├── ou_noise.py                  # From priority5
│   │   └── integrated_framework.py      # From priority6
│   └── analysis/
│       └── frequentist_tests.py         # Your existing stats
├── configs/
├── data/
├── tests/
├── Makefile
└── requirements.txt
```

### 8.2 Create `__init__.py`
```python
# src/enhancements/__init__.py

from .abc_inference import ABCSMCEngine, SSEABCInference
from .causal_decomposition import AlgorithmicBiasCausalModel, PathDecomposition
from .sobol_sensitivity import SobolAnalyzer, SensitivityHeatMap
from .counterfactual import CounterfactualFairnessAnalyzer, AlgorithmicBiasSCM
from .ou_noise import HIVPhaseOUModel, OUDephasingModel
from .integrated_framework import ChaeCausalFramework, ModelType

__all__ = [
    'ABCSMCEngine', 'SSEABCInference',
    'AlgorithmicBiasCausalModel', 'PathDecomposition',
    'SobolAnalyzer', 'SensitivityHeatMap',
    'CounterfactualFairnessAnalyzer', 'AlgorithmicBiasSCM',
    'HIVPhaseOUModel', 'OUDephasingModel',
    'ChaeCausalFramework', 'ModelType',
]
```

### 8.3 Add to Makefile
```makefile
# Add these targets to your existing Makefile

# Enhancement analyses
abc-inference:
	python -m src.enhancements.abc_inference

causal-decomposition:
	python -m src.enhancements.causal_decomposition

sobol-analysis:
	python -m src.enhancements.sobol_sensitivity

counterfactual:
	python -m src.enhancements.counterfactual

ou-dephasing:
	python -m src.enhancements.ou_noise

full-enhancement:
	python -m src.enhancements.integrated_framework

# Run all enhancements
enhancements: abc-inference causal-decomposition sobol-analysis counterfactual ou-dephasing
	@echo "All enhancements complete"
```

### 8.4 Connect to Your SSE Simulator
```python
# src/enhancements/sse_connector.py

import sys
sys.path.append('..')
from core.sse_mc_analytics_patched import run_trial

def sse_simulator_for_abc(params):
    """
    Wrapper to connect ABC inference to your SSE code.
    """
    result = run_trial(
        corr_length_xi=params.get('corr_length_xi', 0.8),
        Gamma_0=params.get('Gamma_0', 0.05),
        alpha_c=params.get('alpha_c', 0.1),
        hiv_phase=params.get('hiv_phase', 'chronic'),
        seed=params.get('seed', None),
    )
    
    return {
        'gamma_fit': result['gamma_fit'],
        't_half': result['t_half'],
        'coherence_final': result.get('coherence_final', None),
    }
```

---

## 9. Interpreting Results

### 9.1 ABC Results Interpretation
```python
# Load results
import json
with open('abc_smc_results.json') as f:
    results = json.load(f)

# Key metrics to report
print("=== FOR MANUSCRIPT ===")
print(f"Anchor ξ posterior: {results['xi_comparison']['xi_anchor_mean']:.3f} "
      f"(95% HDI: {results['anchor_posterior']['posteriors']['xi']['hdi_95']})")
print(f"Acute ξ posterior: {results['xi_comparison']['xi_acute_mean']:.3f}")
print(f"ξ ratio: {results['xi_comparison']['xi_ratio']:.2f}")
print(f"P(ξ_acute < ξ_anchor): {results['chae_metrics']['P_acute_protected']:.4f}")

# Interpretation
if results['chae_metrics']['P_acute_protected'] > 0.99:
    print("→ Strong evidence for acute phase neuroprotection (P > 99%)")
elif results['chae_metrics']['P_acute_protected'] > 0.95:
    print("→ Significant evidence for acute phase neuroprotection (P > 95%)")
```

### 9.2 Causal Decomposition Interpretation
```python
with open('causal_decomposition_results.json') as f:
    results = json.load(f)

print("=== BARRIER CONTRIBUTIONS ===")
for barrier, effect in results['barrier_ranking'][:3]:
    pct = effect / results['path_decomposition']['total_effect'] * 100
    print(f"{barrier}: {pct:.1f}% of total disparity")

print("\n=== RECOMMENDED INTERVENTIONS ===")
# Prioritize by impact
for interv in results['intervention_analysis']:
    if interv['relative_improvement'] > 0.5:
        print(f"HIGH PRIORITY: Remove {interv['intervention']}")
        print(f"  → {interv['relative_improvement']*100:.0f}% disparity reduction")
```

### 9.3 Sobol Interpretation
```python
with open('sobol_analysis_results.json') as f:
    results = json.load(f)

print("=== PARAMETER PRIORITIES FOR CALIBRATION ===")
for param, st in results['hiv_model']['ranking'][:3]:
    print(f"1. {param} (ST = {st:.3f})")
    print(f"   → Allocate experimental effort to measuring {param}")
```

---

## 10. Troubleshooting

### 10.1 Common Issues

**Issue: `ModuleNotFoundError: No module named 'scipy'`**
```bash
pip install scipy
```

**Issue: `MemoryError` during ABC with many particles**
```python
# Reduce n_particles
results = inference.run_chae_inference(n_particles=200)  # Instead of 1000
```

**Issue: ABC acceptance rate too low**
```python
# Widen priors
anchor_param_ranges = {
    'xi': (0.4, 1.2),  # Wider range
    ...
}
```

**Issue: Sobol indices don't sum to 1**
- This is normal! Total-order indices can sum > 1 due to interactions
- First-order indices should sum ≤ 1

**Issue: OU simulation is slow**
```python
# Reduce time or trials
results = model.simulate_phase(
    phase='acute',
    t_final=50.0,    # Shorter simulation
    n_trials=50      # Fewer trials
)
```

### 10.2 Validation Checks
```python
# Check ABC calibration
assert results['chae_metrics']['anchor_calibrated'] == True, "Anchor calibration failed!"

# Check Sobol indices
assert all(0 <= s <= 1 for s in indices.S1.values()), "Invalid S1 indices"

# Check counterfactual
assert results['counterfactual_fairness']['avg_individual_cf_gap'] >= 0, "Negative CF gap!"
```

### 10.3 Getting Help
1. Check the `LITERATURE_SEARCH_RESULTS.md` for method references
2. Review `ENHANCEMENT_MODULES_SUMMARY.md` for quick API reference
3. Run module with `--help` (if implemented)
4. Check scipy/numpy documentation for underlying functions

---

## Quick Reference: One-Line Commands

```bash
# Run everything
python priority6_integrated_framework.py

# Run individual modules
python priority1_abc_smc_inference.py
python priority2_causal_path_decomposition.py
python priority3_sobol_sensitivity.py
python priority4_counterfactual_fairness.py
python priority5_ou_noise_model.py

# Run with PyCharm project structure
cd ~/PycharmProjects/HIV_Noise_Decorrelation
make enhancements
```

---

*Last updated: January 28, 2026*
