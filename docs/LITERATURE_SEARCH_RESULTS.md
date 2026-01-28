# Literature Search: Enhancement Strategies for Algorithmic Bias and Noise Decorrelation Models
## Compiled from Web Search - January 2026

---

## 1. METHODOLOGICAL FRAMEWORKS PARALLEL TO CHAE

### 1.1 Monte Carlo Deprojection Methods (Astrophysics → Your HIV Model)

**Key Paper: Wang et al. (2022) - arXiv:2211.03747**
"Monte Carlo Techniques for Addressing Large Errors and Missing Data in Simulation-based Inference"

- **Relevance**: Directly addresses out-of-distribution measurement errors and missing data using standard simulation-based inference (SBI) tools
- **Key Innovation**: Shows that out-of-distribution errors can be approximated using standard SBI evaluations, and missing data can be marginalized over using nearby data realizations
- **Application to Your Work**: This approach could handle heterogeneous measurements in both your HIV (variable NAA/Cr quality across studies) and algorithmic bias (missing demographic data) models

**Preconditioned Monte Carlo (PMC) - MNRAS 2022**
- Uses Normalizing Flows to **decorrelate parameters** before sampling
- Achieves 50x speedup over nested sampling for gravitational wave inference
- **Direct Parallel**: Your noise decorrelation length ξ is analogous to their decorrelation transformation

### 1.2 Calibration Anchor Methodology

**Your Chae Approach** (healthy/chronic as anchor → test acute anomaly) has parallels in:

1. **Epidemiological Sensitivity Analysis** (PMC 2021)
   - Uses "calibration anchors" - well-understood baseline parameters
   - Tests model sensitivity by varying parameters around the anchor
   - 1,000,000 Monte Carlo simulations for uncertainty quantification

2. **Approximate Bayesian Computation (ABC)**
   - Bypasses likelihood calculation entirely
   - Compares simulated vs observed data directly
   - **Ideal for your SSE model** where analytical likelihood is intractable
   - Used in population genetics, ecology, epidemiology

---

## 2. ALGORITHMIC FAIRNESS ENHANCEMENTS

### 2.1 Causal Fairness Analysis (Bareinboim Lab, Columbia)

**Key Resource**: fairness.causalai.net + ICML/AAAI tutorials

**Three Tasks in Causal Fairness**:
1. **Detecting bias types** (direct, indirect, spurious) - maps to your 8-layer cascade
2. **Constructing fair ML predictors** - business necessity constraints
3. **Introducing fair policies** (affirmative action) - your policy scenarios

**Standard Fairness Model (SFM)**:
- Protected attribute X
- Mediating variables Z, W
- Outcome Y
- Projection onto SFM allows comparison across different causal structures

**Application to Your Model**:
- Your "Reference Population" (7.8% success) = Chae anchor = SFM baseline
- Your "Flagged Population" (0.001%) = anomaly regime
- Causal path decomposition can identify which of your 8 layers drives disparity

### 2.2 Counterfactual Fairness

**Kusner et al. (2017)** - Foundational paper

Monte Carlo estimation of counterfactuals:
```
P(Y_{A←a'} | A=a, X=x) 
```

Uses Pearl's three-step process: abduction → action → prediction

**For Your Algorithmic Bias Model**:
- What would opportunity rate be if flagged individual were in reference population?
- Counterfactual fairness metric: |P(Opportunity|Flagged) - P(Opportunity|Reference, had they been flagged)|

### 2.3 Healthcare-Specific Algorithmic Bias

**Obermeyer et al. (Science, 2019)** - Landmark paper
"Dissecting racial bias in an algorithm used to manage the health of populations"

- **Finding**: At equal risk scores, Black patients were considerably sicker than White patients
- **Root Cause**: Algorithm predicted healthcare *costs* rather than *illness*
- Unequal access to care → lower spending on Black patients → falsely labeled as "lower risk"

**Directly Relevant**: Your model's institutional barriers (policy, infrastructure) parallel this exactly

**Mitigation Approaches** (JAMA Network Open 2023):
1. **Pre-processing**: Reweight training data, increase representation
2. **In-processing**: Regularization, adversarial debiasing
3. **Post-processing**: Calibration, varying cut-point selection

---

## 3. QUANTUM DECOHERENCE / NOISE CORRELATION METHODS

### 3.1 Biological Quantum Coherence

**Mimicking Classical Noise in Ion Channels by Quantum Decoherence (Scientific Reports, 2024)**

- Spin-Boson model with Ornstein-Uhlenbeck noise
- Gaussian noise shows excellent agreement with decoherence model
- **Key Finding**: High hopping rates allow classical noise approximation

**For Your HIV Model**:
- Your SSE dephasing model is structurally similar
- OU noise parameters could map to your correlation length ξ
- Consider adding OU noise process to your phase-dependent dephasing

### 3.2 Noise-Assisted Transport

**Plenio & Huelga (Royal Society, 2012)**
"Coherence and decoherence in biological systems: principles of noise-assisted transport"

- Long-lived coherences in photosynthetic complexes
- **Key Insight**: Noise may *enhance* rather than destroy quantum effects
- Optimal dephasing rate exists for energy transfer

**Paradox Resolution for Your Model**:
- Acute phase shows LOWER γ (less decoherence) = MORE protection
- This matches biological quantum protection literature
- Consider: Is acute inflammation providing "noise-assisted" coherence protection?

### 3.3 Monte Carlo Simulation of Quantum Noise

**Oriols et al. (AIP 2005)**
"Monte Carlo Simulation of Quantum Noise"

- de Broglie-Bohm interpretation framework
- Directly simulates wave-particle duality
- Classical MC techniques adapted to quantum formalism

---

## 4. STATISTICAL ANALYSIS ENHANCEMENTS

### 4.1 Global Sensitivity Analysis (GSA)

**Marino et al. (J R Soc Interface, 2013)**
"Sensitivity analysis of infectious disease models: methods, advances and their application"

**Five methods compared**:
1. Scatter plots (visual)
2. **Morris method** - elementary effects
3. **Sobol' indices** - variance decomposition
4. **LHS-PRCC** - Latin hypercube sampling with partial rank correlation
5. **Sensitivity heat maps** - temporal sensitivity visualization

**Recommended for Your Models**:
- Use **Sobol' indices** for variance decomposition (which parameters drive uncertainty)
- Use **sensitivity heat maps** to show how parameter sensitivity changes over cascade layers

### 4.2 Probabilistic Sensitivity Analysis + Bootstrap

**Pasta et al. (Med Decis Making, 1999)**

- Combines Monte Carlo PSA with bootstrap resampling
- Accounts for BOTH:
  - Uncertainty in sampled data
  - Uncertainty in modeling parameters/assumptions
- Combined 95% uncertainty range wider than either method alone

**For Your Bootstrap Module**:
Add PSA layer:
```python
for each bootstrap:
    for each parameter draw from uncertainty distribution:
        run simulation
        record output
```

### 4.3 Approximate Bayesian Computation (ABC)

**Toni et al. (J R Soc Interface, 2009)**
"ABC scheme for parameter inference and model selection in dynamical systems"

**ABC-SMC Algorithm**:
1. Sample from prior
2. Simulate forward model
3. Compare simulated vs observed (summary statistics)
4. Accept if distance < ε
5. Update posterior iteratively

**Why ABC for Your Models**:
- Your SSE model has intractable likelihood
- ABC can estimate ξ posterior directly from NAA/Cr observations
- Model selection: compare acute vs chronic ξ distributions formally

**Software**: pyABC (Python), ABC-SysBio, DIYABC

---

## 5. RECOMMENDED ENHANCEMENTS BY PROJECT

### 5.1 HIV Noise Decorrelation Model

| Enhancement | Source | Implementation |
|-------------|--------|----------------|
| ABC parameter estimation | Toni et al. 2009 | Replace grid search with ABC-SMC |
| Sobol sensitivity analysis | Marino et al. 2013 | Decompose variance by phase |
| Ornstein-Uhlenbeck noise | Scientific Reports 2024 | Add temporal correlation to dephasing |
| Normalizing flow decorrelation | PMC/MNRAS 2022 | Pre-condition parameter space |
| Quantum Zeno considerations | Monte Carlo brain simulations | Test rapid observation effects |

### 5.2 Algorithmic Bias Epidemiology Model

| Enhancement | Source | Implementation |
|-------------|--------|----------------|
| Causal path decomposition | Bareinboim/Fairness Lab | Decompose 8-layer disparity by pathway |
| Counterfactual fairness metrics | Kusner et al. 2017 | Estimate P(Opportunity|counterfactual) |
| Pre/In/Post processing bias mitigation | JMIR 2022 | Test each at cascade layers |
| Reference population calibration | Your Chae anchor idea | Formalize anchor validation tests |
| Proxy discrimination detection | Causal Fairness Analysis | Identify indirect paths in cascade |

---

## 6. KEY CITATIONS TO ADD TO YOUR MANUSCRIPTS

### For Methods Section:
1. Obermeyer Z et al. (2019) Science - Algorithm bias in healthcare
2. Toni T et al. (2009) J R Soc Interface - ABC for dynamical systems
3. Marino S et al. (2013) J R Soc Interface - Sensitivity analysis
4. Sunnåker M et al. (2013) PLOS Comp Bio - ABC review

### For Discussion:
1. PMC 2023 - Causal Fairness Field Guide
2. JAMA Network Open 2023 - Guiding principles for algorithm bias
3. Nature Digital Medicine 2020 - Predictably unequal

### For Quantum Biology Framing:
1. Royal Society 2012 - Noise-assisted transport
2. Scientific Reports 2024 - Quantum decoherence in ion channels
3. University of Surrey - Decoherence in biological systems research

---

## 7. SOFTWARE/TOOLS TO IMPLEMENT

| Tool | Purpose | URL |
|------|---------|-----|
| **pyABC** | ABC inference in Python | github.com/ICB-DCM/pyABC |
| **SALib** | Sobol sensitivity analysis | salib.readthedocs.io |
| **DoWhy** | Causal inference | microsoft.github.io/dowhy |
| **AI Fairness 360** | Bias detection/mitigation | aif360.mybluemix.net |
| **Fairlearn** | Microsoft fairness toolkit | fairlearn.org |
| **TETRAD** | Causal discovery | cmu.edu/tetrad |
| **causalnex** | Bayesian networks | causalnex.readthedocs.io |

---

## 8. NOVEL SYNTHESIS: CHAE + CAUSAL FAIRNESS

Your unique contribution:

**Chae's astrophysics methodology** (calibration anchor → test anomaly → scaling exponent)
+
**Causal fairness framework** (protected attribute → mediators → outcome)
=
**Chae-Causal Fairness Analysis**

1. **Anchor regime** = Reference population (no protected attribute effect)
2. **Anomaly regime** = Flagged population (protected attribute active)
3. **Deprojection** = Counterfactual estimation
4. **Scaling exponent** = Causal effect magnitude

This is publishable as a methodological contribution independent of your specific applications.

---

*Search conducted: January 28, 2026*
*Sources: PubMed/PMC, arXiv, Science, Nature, JAMA Network, Oxford Academic, Semantic Scholar*
