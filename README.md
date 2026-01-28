# Chae Deprojection Framework

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![PyMC](https://img.shields.io/badge/PyMC-5.12-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Causal Inference Extensions for Noise Decorrelation Analysis**

## Overview

This framework extends the [HIV Noise Neuroprotection](https://github.com/Nyx-Dynamics/noise_decorrelation_hiv) analysis by integrating Kyu-Hyun Chae's astrophysical deprojection methodology with causal inference techniques. The framework enables:

1. **ABC-SMC Inference** - Approximate Bayesian Computation for simulator-based models
2. **Causal Path Decomposition** - Quantify intervention effects through causal DAGs
3. **Sobol Sensitivity Analysis** - Variance-based global sensitivity indices
4. **Counterfactual Fairness** - Pearl's 3-step counterfactual framework
5. **OU Noise Models** - Ornstein-Uhlenbeck process for quantum dephasing dynamics
6. **Integrated Framework** - Unified Chae-Causal-Quantum pipeline

## The Chae Methodology

Adapted from Kyu-Hyun Chae's work distinguishing internal from external acceleration in astrophysical systems, this framework uses an **anchor-anomaly paradigm**:

- **Anchor Population**: Reference group with known/calibrated parameters
- **Anomaly Population**: Target group where signal of interest may exist
- **Nuisance Parameters**: Fixed from anchor calibration to isolate signal

### Application to HIV Neuroprotection

| Phase | Role | Interpretation |
|-------|------|----------------|
| Healthy/ART-controlled/Chronic | Anchor | Calibration reference (consistent behavior) |
| Acute HIV | Anomaly | Signal of interest (neuroprotection) |

### Application to Algorithmic Fairness

| Population | Role | Interpretation |
|------------|------|----------------|
| Reference group | Anchor | Baseline opportunity rate |
| Flagged group | Anomaly | Disparity to be decomposed |

## Key Results (Demo)

| Model | Key Metric | Value | Interpretation |
|-------|-----------|-------|----------------|
| **HIV** | ξ_anchor / ξ_acute | 1.76× | Acute phase shows reduced correlation length |
| **HIV** | Sobol top param | ξ (ST=0.90) | Correlation length drives 90% of variance |
| **Bias** | CF improvement | 66× | Counterfactual opportunity gain |
| **Bias** | Top barriers | Policy (35.6%), Infrastructure (33.3%) | Combined = 69% of disparity |

## Repository Structure

```
Chae_Deprojection_Framework/
├── src/
│   ├── analysis/
│   │   ├── priority1_abc_smc_inference.py      # ABC-SMC posterior estimation
│   │   ├── priority2_causal_path_decomposition.py  # Causal DAG analysis
│   │   ├── priority3_sobol_sensitivity.py      # Sobol indices (S1, ST, S2)
│   │   ├── priority4_counterfactual_fairness.py    # Pearl's counterfactuals
│   │   ├── priority5_ou_noise_model.py         # OU dephasing dynamics
│   │   └── priority6_integrated_framework.py   # Unified pipeline
│   ├── enhancements/
│   │   ├── sse_integration.py                  # SSE-ABC integration
│   │   └── sse_abc_connector.py                # Simulator connector
│   ├── core/
│   │   ├── chae_deprojector.py                 # Core deprojection logic
│   │   └── quantum_noise_model.py              # Quantum bath coupling
│   ├── models/
│   │   ├── hiv_model.py                        # HIV noise decorrelation
│   │   └── bias_model.py                       # Algorithmic fairness
│   └── utils/
│       ├── data_loader.py
│       └── visualization.py
├── quantum/
│   └── sse/                                    # SSE Foundation Code
│       ├── sse_mc_analytics.py                 # Monte Carlo ensemble runner
│       ├── sse_interpret.py                    # Results interpretation
│       └── __init__.py
├── datafiles/
│   └── sse_foundation/                         # SSE Foundation Data
│       ├── phase_interpretation.json           # Phase-specific γ values
│       ├── xi_gamma_calibration.json           # ξ → γ mapping
│       └── sse_phase_sweep_summary.json        # Raw simulation results
├── data/
│   ├── hiv/                                    # HIV MRS data
│   └── bias/                                   # Fairness datasets
├── docs/
│   ├── SSE_FOUNDATION.md                       # SSE mechanistic basis
│   ├── SSE_TO_BAYESIAN_BRIDGE.md               # Technical bridge
│   ├── ENHANCEMENT_MODULES_SUMMARY.md          # Module overview
│   ├── STEP_BY_STEP_INSTRUCTIONS.md            # User guide
│   └── DEMO_RESULTS_INTERPRETATION.md          # Results analysis
├── scripts/
│   └── reproduce_sse_foundation.sh             # Foundation verification
├── results/
│   └── sse_interpretation/                     # Generated interpretation
├── tests/
├── config/
│   └── default_config.yaml
├── requirements.txt
├── LICENSE
└── README.md
```

## SSE Foundation (Mechanistic Basis)

The hierarchical Bayesian model is built upon a **mechanistic foundation** established
through Stochastic Schrödinger Equation (SSE) simulations of microtubule quantum
coherence dynamics.

### Why This Matters

The protection factor Π_ξ = (ξ_ref/ξ)^β_ξ is not an arbitrary functional form—it
emerges from the physics of noise-coupled quantum systems. The SSE simulations
demonstrate that:

1. **Noise correlation length (ξ) modulates coherence decay rate (γ)**
2. **Shorter ξ → lower γ → enhanced coherence preservation**
3. **The relationship is superlinear (β > 1)**

### Foundation Data

| Phase | ξ (nm) | γ_fit | Role |
|-------|--------|-------|------|
| none (healthy) | 0.790 | 1.300 ± 0.136 | Anchor |
| art_controlled | 0.790 | 1.308 ± 0.133 | Anchor |
| chronic | 0.790 | 1.307 ± 0.132 | Anchor |
| **acute** | **0.425** | **1.244 ± 0.130** | **Anomaly** |

**Key Finding**: Anchor phases cluster (CV < 1%), while acute shows 4.7% γ reduction
(protection direction).

### Connection to Clinical Model

```
SSE Simulations                    Clinical Bayesian Model
───────────────                    ───────────────────────
ξ_anchor = 0.79 nm        →        Prior: log(ξ_chronic) ~ N(log(0.80), 0.15)
ξ_acute = 0.425 nm        →        Prior: log(ξ_acute) ~ N(log(0.61), 0.15)
γ_anchor/γ_acute = 1.049  →        Superlinear β_ξ prior

                          ↓

              Posterior Inference
              ───────────────────
              ξ_acute = 0.425 ± 0.065 nm  ✓
              ξ_chronic = 0.790 ± 0.065 nm  ✓
              β_ξ = 2.33 ± 0.51  ✓
              P(ξ_acute < ξ_chronic) > 99.9%  ✓
```

### Reproduce SSE Foundation

```bash
# Verify foundation (uses pre-computed data)
./scripts/reproduce_sse_foundation.sh

# Full reproduction (requires MicrotubuleQuantumSimulator)
./scripts/reproduce_sse_foundation.sh --full
```

For details, see [docs/SSE_FOUNDATION.md](docs/SSE_FOUNDATION.md) and
[docs/SSE_TO_BAYESIAN_BRIDGE.md](docs/SSE_TO_BAYESIAN_BRIDGE.md).

## Quick Start

### Installation

```bash
git clone https://github.com/Nyx-Dynamics/noise_decorrelation_hiv.git
cd Chae_Deprojection_Framework
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Integrated Demo

```python
from src.analysis.priority6_integrated_framework import ChaeCausalFramework

# Initialize framework
framework = ChaeCausalFramework(random_seed=42)

# Run HIV analysis
hiv_results = framework.run_full_hiv_analysis()

# Run Bias analysis
bias_results = framework.run_full_bias_analysis()

# Synthesize conclusions
framework.synthesize_chae_conclusions()
```

### Run from Command Line

```bash
cd src/analysis
python priority6_integrated_framework.py
```

## Module Details

### Priority 1: ABC-SMC Inference

Approximate Bayesian Computation with Sequential Monte Carlo for likelihood-free inference.

```python
from src.analysis.priority1_abc_smc_inference import ABCSMC

abc = ABCSMC(model=my_simulator, priors=prior_dict)
posteriors = abc.run(observed_data, epsilon_schedule=[1.0, 0.5, 0.1])
```

**Key Features:**
- Sequential population refinement
- Adaptive epsilon scheduling
- Perturbation kernels for particle evolution

### Priority 2: Causal Path Decomposition

Decompose total effects through causal DAG pathways.

```python
from src.analysis.priority2_causal_path_decomposition import CausalPathDecomposer

decomposer = CausalPathDecomposer(dag=causal_dag)
path_effects = decomposer.decompose(treatment='flagged', outcome='opportunity')
```

**Barrier Cascade (Algorithmic Fairness):**
1. Data Collection Accuracy (4.6%)
2. Research Exclusion (5.7%)
3. Stigma (9.2%)
4. ML Bias (11.5%)
5. Infrastructure (33.3%)
6. Policy (35.6%)

### Priority 3: Sobol Sensitivity Analysis

Global variance-based sensitivity indices.

```python
from src.analysis.priority3_sobol_sensitivity import SobolAnalyzer

analyzer = SobolAnalyzer(model_func, param_bounds)
indices = analyzer.analyze(n_samples=1024)
# Returns: S1 (first-order), ST (total-order), S2 (second-order interactions)
```

### Priority 4: Counterfactual Fairness

Pearl's 3-step counterfactual framework.

```python
from src.analysis.priority4_counterfactual_fairness import CounterfactualFairnessAnalyzer

analyzer = CounterfactualFairnessAnalyzer(scm=structural_causal_model)
cf_outcomes = analyzer.compute_counterfactual(
    factual_treatment='flagged',
    counterfactual_treatment='reference'
)
```

**Steps:**
1. **Abduction**: Infer latent noise variables U
2. **Action**: Set treatment to counterfactual value
3. **Prediction**: Propagate through SCM

### Priority 5: OU Noise Model

Ornstein-Uhlenbeck process for dephasing dynamics.

```python
from src.analysis.priority5_ou_noise_model import HIVPhaseOUModel

ou_model = HIVPhaseOUModel()
dephasing = ou_model.compute_dephasing(
    xi=0.425,  # nm
    tau_c=2.0,  # ps
    T=310  # K
)
```

### Priority 6: Integrated Framework

Unified pipeline combining all modules.

```python
from src.analysis.priority6_integrated_framework import ChaeCausalFramework

framework = ChaeCausalFramework()
results = framework.run_full_hiv_analysis()
# Includes: ABC posteriors, Sobol indices, Counterfactuals, OU dynamics
```

## Parameter Estimates (HIV Model)

| Parameter | Anchor | Acute | Ratio |
|-----------|--------|-------|-------|
| ξ (nm) | 0.798 ± 0.115 | 0.454 ± 0.086 | 1.76× |
| Γ₀ | 0.060 ± 0.024 | (fixed) | — |
| α_c | 0.100 ± 0.029 | (fixed) | — |

## Related Work

This framework builds upon:

- **Chae (2020-2024)**: Astrophysical deprojection methodology for isolating internal vs external accelerations
- **HIV Noise Neuroprotection**: Bayesian analysis of neurometabolic preservation ([GitHub](https://github.com/Nyx-Dynamics/noise_decorrelation_hiv))
- **Pearl (2009)**: Structural causal models and counterfactual reasoning
- **Sobol (1993)**: Global sensitivity analysis

## Citation

```bibtex
@software{chae_deprojection_framework,
  author = {Demidont, A.C.},
  title = {Chae Deprojection Framework: Causal Inference Extensions for Noise Decorrelation},
  year = {2026},
  url = {https://github.com/Nyx-Dynamics/noise_decorrelation_hiv}
}

@article{demidont2026noise,
  author = {Demidont, A.C.},
  title = {Environmental Noise Structure Predicts Neurometabolic Preservation in HIV Infection},
  journal = {Nature Communications},
  year = {2026},
  status = {in-review}
}
```

## License

MIT License - See [LICENSE](LICENSE) for details.

## Contact

**A.C. Demidont, DO**
Nyx Dynamics, LLC
Email: acdemidont@nyxdynamics.org

---

*"The Chae methodology transforms observational data into causal insights by isolating signals from confounding through anchor calibration."*
