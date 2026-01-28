# Enhancement Modules Summary
## Chae-Causal-Quantum Framework for HIV and Algorithmic Bias Models

---

## Module Priority Ranking by Impact Potential

| Priority | Module | Impact | Model | Key Innovation |
|----------|--------|--------|-------|----------------|
| **1** | ABC-SMC Inference | ⭐⭐⭐⭐⭐ | Both | Bypasses intractable likelihood, provides posteriors |
| **2** | Causal Path Decomposition | ⭐⭐⭐⭐⭐ | Bias | Identifies which barriers drive disparity |
| **3** | Sobol Sensitivity | ⭐⭐⭐⭐ | Both | Prioritizes parameters for calibration |
| **4** | Counterfactual Fairness | ⭐⭐⭐⭐ | Bias | Quantifies "what if" intervention effects |
| **5** | OU Noise Model | ⭐⭐⭐ | HIV | Adds temporal correlation to dephasing |
| **6** | Integrated Framework | ⭐⭐⭐⭐⭐ | Both | Unifies all methods with Chae methodology |

---

## Module Details

### Priority 1: `priority1_abc_smc_inference.py`
**ABC Sequential Monte Carlo for Parameter Inference**

```python
# Key classes
ABCSMCEngine          # Generic ABC-SMC sampler
SSEABCInference       # SSE-specific implementation
ABCPosterior          # Results container with statistics

# Chae-style workflow
inference.calibrate_anchor()    # Step 1: Calibrate on healthy/chronic
inference.infer_acute_xi()      # Step 2: Infer acute ξ with fixed nuisances
```

**Why highest priority:**
- Your SSE model has no closed-form likelihood
- ABC provides full posterior distributions, not point estimates
- Chae anchor-calibration naturally maps to ABC's constraint mechanism

---

### Priority 2: `priority2_causal_path_decomposition.py`
**Causal Fairness Path Analysis**

```python
# Key classes
CausalFairnessDAG            # DAG representation
AlgorithmicBiasCausalModel   # 8-layer cascade as causal graph
PathDecomposition            # Direct/indirect/spurious effects

# Key methods
model.decompose_disparity()           # Path-specific effects
model.counterfactual_fairness_gap()   # CF gap estimation
model.intervention_analysis(['policy', 'ml_bias'])  # Test interventions
```

**Why high priority:**
- Maps your 8-layer cascade to formal causal structure
- Identifies actionable intervention points
- Provides legal framework (disparate treatment vs impact)

---

### Priority 3: `priority3_sobol_sensitivity.py`
**Global Sensitivity Analysis**

```python
# Key classes
SobolAnalyzer          # Saltelli sampling + Sobol indices
SensitivityHeatMap     # Temporal sensitivity across layers

# Key outputs
S1 indices             # First-order (individual parameter)
ST indices             # Total-order (parameter + interactions)
S2 indices             # Second-order (pairwise interactions)
```

**Applications:**
- HIV: Which of ξ, Γ₀, α_c drives most uncertainty?
- Bias: Which barrier multiplier most affects outcome?

---

### Priority 4: `priority4_counterfactual_fairness.py`
**Counterfactual Outcome Estimation**

```python
# Key classes
StructuralCausalModel         # Generic SCM with Pearl semantics
AlgorithmicBiasSCM           # Your cascade as SCM
CounterfactualFairnessAnalyzer  # Population-level analysis

# Pearl's three-step process
scm.counterfactual(observed, intervention)
# 1. Abduction: Infer noise from observations
# 2. Action: Apply do(A=a')
# 3. Prediction: Compute Y_{A←a'}
```

**Key outputs:**
- Individual CF gaps: |Y - Y_cf|
- Population CF metrics
- Policy intervention analysis

---

### Priority 5: `priority5_ou_noise_model.py`
**Ornstein-Uhlenbeck Dephasing Dynamics**

```python
# Key classes
OrnsteinUhlenbeckProcess    # OU simulation
OUDephasingModel            # OU-modulated γ(t)
HIVPhaseOUModel             # Phase-specific OU parameters
SpinBosonMapping            # Map to quantum bath theory

# OU process
dX(t) = θ(μ - X(t))dt + σdW(t)
# - θ: mean reversion rate (1/correlation time)
# - μ: long-term mean
# - σ: volatility
```

**HIV-specific parameters:**
| Phase | ξ (nm) | θ (1/ps) | σ |
|-------|--------|----------|---|
| Anchor | 0.790 | 1.0 | 0.08 |
| Acute | 0.425 | 0.5 | 0.15 |

---

### Priority 6: `priority6_integrated_framework.py`
**Unified Chae-Causal-Quantum Framework**

```python
# Main class
ChaeCausalFramework(model_type, config, seed)

# Unified workflow
framework.run_abc_inference(observed_data)
framework.run_causal_decomposition()
framework.run_sobol_analysis()
framework.run_counterfactual_analysis()
framework.run_ou_dephasing()  # HIV only
framework.synthesize_chae_analysis()

# Or all at once
results = framework.run_full_analysis()
framework.save_results('results.json')
```

---

## Chae-Causal Mapping Table

| Chae (Astrophysics) | HIV Application | Bias Application |
|---------------------|-----------------|------------------|
| Newtonian regime | Healthy/Chronic phases | Reference population |
| MOND anomaly | Acute phase | Flagged population |
| Separation s | Correlation length ξ | Barrier level |
| Velocity v | Dephasing rate γ | Opportunity rate |
| Calibration anchor | Anchor clustering test | Reference P(success) |
| γ_MOND/γ_Newton | γ_chronic/γ_acute = 1.86 | Disparity fold = 7800x |

---

## Quick Start

```bash
# Install dependencies
pip install numpy scipy

# Run individual module demos
python priority1_abc_smc_inference.py      # ABC demo
python priority2_causal_path_decomposition.py  # Causal demo
python priority3_sobol_sensitivity.py      # Sobol demo
python priority4_counterfactual_fairness.py    # CF demo
python priority5_ou_noise_model.py         # OU demo

# Run integrated framework
python priority6_integrated_framework.py   # Full analysis
```

---

## Integration with Your PyCharm Project

Copy these modules to your project:
```
HIV_Noise_Decorrelation/
├── src/
│   ├── analysis/
│   │   ├── abc_inference.py          # From priority1
│   │   ├── causal_decomposition.py   # From priority2
│   │   ├── sobol_sensitivity.py      # From priority3
│   │   ├── counterfactual.py         # From priority4
│   │   └── ou_noise.py               # From priority5
│   └── framework/
│       └── chae_causal.py            # From priority6
```

---

## Expected Impact by Module

### HIV Model Improvements:
1. **ABC** → Posterior on ξ with uncertainty quantification
2. **Sobol** → Prioritize ξ vs Γ₀ vs α_c for experiments
3. **OU** → More realistic dephasing dynamics

### Bias Model Improvements:
1. **Causal** → Identify policy vs infrastructure as top barriers
2. **Counterfactual** → Estimate improvement from interventions
3. **Sobol** → Which barrier has most leverage?

---

## Key Citations for Manuscripts

```bibtex
@article{toni2009abc,
  title={ABC scheme for parameter inference and model selection},
  journal={J R Soc Interface},
  year={2009}
}

@misc{bareinboim2024causal,
  title={Causal Fairness Analysis Tutorial},
  author={Bareinboim, Elias},
  year={2024},
  note={ECAI 2024, fairness.causalai.net}
}

@article{marino2013sensitivity,
  title={Sensitivity analysis of infectious disease models},
  journal={J R Soc Interface},
  year={2013}
}

@article{kusner2017counterfactual,
  title={Counterfactual Fairness},
  journal={NeurIPS},
  year={2017}
}

@article{scientific2024ou,
  title={Mimicking classical noise in ion channels by quantum decoherence},
  journal={Scientific Reports},
  year={2024}
}
```

---

*Generated: January 28, 2026*
*Framework Version: 1.0*
