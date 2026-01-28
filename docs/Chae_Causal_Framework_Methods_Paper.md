# The Chae-Causal Framework: A Unified Methodology for Detecting Anomalous Protection Effects in Biological Systems

**A.C. Demidont, DO^1*^**

^1^Nyx Dynamics, LLC, 268 Post Road East, Fairfield, CT 06428, USA

*Correspondence: acdemidont@nyxdynamics.org

ORCID: 0000-0002-9216-8569

---

## Abstract

Detecting genuine anomalies against calibrated baselines is a fundamental challenge in computational biology, where confounders and systematic biases can masquerade as true effects. We present the Chae-Causal Framework, a methodology that adapts the anchor-anomaly testing paradigm from astrophysics to biological systems. The framework integrates three analytical layers: (1) Chae-style anchor calibration with Monte Carlo deprojection, (2) Approximate Bayesian Computation with Sequential Monte Carlo (ABC-SMC) for likelihood-free inference, and (3) causal decomposition for mechanistic attribution. We demonstrate the framework through application to HIV-associated neuroprotection, where acute infection paradoxically preserves neuronal metabolism despite maximal inflammatory assault. The methodology successfully identifies a 4.7% protective effect (γ_acute = 1.244 vs γ_anchor = 1.305, anchor CV = 0.33%) with superlinear scaling (β = 2.33, 95% HDI: 1.49–3.26). The framework's key innovation is treating stable biological states as calibration anchors, enabling rigorous anomaly detection even when the underlying physics is incompletely understood. We provide open-source implementations for both simulation-based and clinical applications.

**Keywords**: Bayesian inference, anchor calibration, Monte Carlo methods, HIV neuroprotection, causal inference, ABC-SMC

---

## 1. Introduction

### 1.1 The Anomaly Detection Problem

Many important biological phenomena manifest as departures from expected baselines. Cancer cells escape immune surveillance; pathogens evade host defenses; some individuals resist diseases that devastate others. Detecting these anomalies rigorously—distinguishing genuine effects from noise, confounders, and systematic biases—remains methodologically challenging.

Traditional hypothesis testing asks whether an observation differs from a null. But this framing obscures a crucial question: *differs from what baseline, calibrated how?* When the underlying mechanism is incompletely understood, the choice of baseline is itself a source of uncertainty that propagates through all downstream inference.

### 1.2 The Chae Paradigm

In 2023, Chae introduced an elegant solution for testing gravitational anomalies in wide binary star systems [1]. Rather than comparing observations directly to theoretical predictions (which depend on contested physics), Chae calibrated his analysis on "anchor" systems where competing theories agree, then tested for anomalies in systems where theories diverge. The methodology separates calibration uncertainty from anomaly detection, enabling robust inference even amid theoretical controversy.

The key insight is structural: some observations serve primarily for calibration (anchors), while others test for genuine effects (anomalies). This separation is not merely organizational but inferential—it allows nuisance parameters to be constrained on anchors before anomaly testing begins.

### 1.3 Contributions

We adapt the Chae paradigm to biological systems through a unified framework that:

1. **Defines biological anchors**: States where multiple hypotheses predict equivalent outcomes, enabling nuisance parameter calibration

2. **Implements likelihood-free inference**: ABC-SMC for complex simulators without tractable likelihoods

3. **Integrates causal decomposition**: Pearl-style counterfactual analysis for mechanistic attribution

4. **Provides sensitivity analysis**: Sobol indices for parameter importance quantification

We demonstrate the framework on HIV-associated neuroprotection, where acute infection paradoxically preserves neuronal metabolism. The methodology successfully identifies and quantifies the protective effect while maintaining rigorous calibration.

---

## 2. The Chae-Causal Framework

### 2.1 Framework Overview

The Chae-Causal Framework consists of five integrated components (Figure 1):

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CHAE-CAUSAL FRAMEWORK                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐                │
│  │   ANCHORS    │────▶│  CALIBRATION │────▶│   ANOMALY    │                │
│  │ (Biological  │     │  (Nuisance   │     │  DETECTION   │                │
│  │   states)    │     │  parameters) │     │  (Effect)    │                │
│  └──────────────┘     └──────────────┘     └──────────────┘                │
│         │                    │                    │                         │
│         ▼                    ▼                    ▼                         │
│  ┌──────────────────────────────────────────────────────────┐              │
│  │              ABC-SMC INFERENCE ENGINE                     │              │
│  │  • Simulation-based likelihood                            │              │
│  │  • Sequential population updates                          │              │
│  │  • Adaptive epsilon schedule                              │              │
│  └──────────────────────────────────────────────────────────┘              │
│                              │                                              │
│         ┌────────────────────┼────────────────────┐                        │
│         ▼                    ▼                    ▼                        │
│  ┌────────────┐      ┌────────────┐      ┌────────────┐                   │
│  │   CAUSAL   │      │   SOBOL    │      │   CHAE     │                   │
│  │   PATH     │      │ SENSITIVITY│      │ STATISTICS │                   │
│  │DECOMPOSITION│     │  ANALYSIS  │      │            │                   │
│  └────────────┘      └────────────┘      └────────────┘                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Figure 1**: Schematic of the Chae-Causal Framework showing the flow from anchor definition through calibration to anomaly detection, with ABC-SMC providing the inference engine and downstream analyses providing mechanistic insight.

### 2.2 Anchor Definition

An **anchor** is a biological state where:

1. Multiple competing hypotheses predict equivalent observable outcomes
2. Nuisance parameters can be estimated without confounding by the effect of interest
3. The state is empirically accessible with sufficient sample size

Formally, let θ = (θ_nuisance, θ_effect) partition the parameter space. Anchors are states where the observable Y is invariant to θ_effect:

$$\frac{\partial \mathbb{E}[Y | \theta]}{\partial \theta_{effect}} \bigg|_{anchor} \approx 0$$

In HIV neuroprotection, anchor states include:
- **Healthy controls**: No viral effect
- **ART-suppressed**: Viral load <50, minimal active infection
- **Chronic stable**: Established infection with equilibrated inflammation

These states share ξ ≈ 0.79 nm (chronic/healthy noise correlation) and cluster tightly in γ-space (CV < 1%).

### 2.3 ABC-SMC Inference

For complex biological simulators without tractable likelihoods, we employ Approximate Bayesian Computation with Sequential Monte Carlo (ABC-SMC) [2].

**Algorithm 1: ABC-SMC with Anchor Calibration**

```
Input: Prior π(θ), simulator S(θ), anchor data D_anchor, anomaly data D_anomaly
       Epsilon schedule ε₁ > ε₂ > ... > εₜ, population size N

# Phase 1: Anchor Calibration
Initialize population θ⁽⁰⁾ ~ π(θ_nuisance)
For t = 1 to T_calibration:
    For i = 1 to N:
        Repeat:
            Sample θ* from previous population with perturbation
            Simulate y* = S(θ*)
            Compute distance d = ρ(y*, D_anchor)
        Until d < εₜ
        Accept θᵢ⁽ᵗ⁾ = θ*
    Update weights and resample

Store calibrated nuisance posteriors: p(θ_nuisance | D_anchor)

# Phase 2: Anomaly Detection
Fix θ_nuisance ~ p(θ_nuisance | D_anchor)
Initialize population θ_effect⁽⁰⁾ ~ π(θ_effect)
For t = 1 to T_anomaly:
    [Same ABC-SMC loop targeting D_anomaly]
    
Output: Posterior p(θ_effect | D_anomaly, θ_nuisance)
```

The key innovation is the two-phase structure: nuisance parameters are calibrated on anchors *before* anomaly inference begins, preventing confounding.

### 2.4 Distance Metrics

The choice of distance metric ρ(·,·) is critical. We use:

**For γ (dephasing rate) comparisons:**
$$\rho_\gamma(y_{sim}, y_{obs}) = |γ_{sim} - γ_{obs}|$$

**For distribution comparisons (Chae-style):**
$$\rho_{KS}(F_{sim}, F_{obs}) = \sup_x |F_{sim}(x) - F_{obs}(x)|$$

**For multi-dimensional summaries:**
$$\rho_{MAH}(s_{sim}, s_{obs}) = \sqrt{(s_{sim} - s_{obs})^T \Sigma^{-1} (s_{sim} - s_{obs})}$$

### 2.5 Chae Statistics

Following Chae [1], we compute:

**Probability of anomaly:**
$$P(\theta_{anomaly} < \theta_{anchor}) = \frac{1}{N_1 N_2} \sum_{i,j} \mathbf{1}[\theta_i^{anomaly} < \theta_j^{anchor}]$$

**Effect size (Cohen's d):**
$$d = \frac{\bar{\theta}_{anchor} - \bar{\theta}_{anomaly}}{\sqrt{\frac{s_{anchor}^2 + s_{anomaly}^2}{2}}}$$

**Anchor clustering (coefficient of variation):**
$$CV_{anchor} = \frac{\sigma_{anchor}}{\mu_{anchor}} \times 100\%$$

A CV < 5% indicates successful calibration.

### 2.6 Causal Path Decomposition

For mechanistic attribution, we decompose effects using Pearl's causal calculus [3]. Given a directed acyclic graph (DAG) encoding assumed causal structure:

**Total effect:**
$$TE = \mathbb{E}[Y | do(X=1)] - \mathbb{E}[Y | do(X=0)]$$

**Natural direct effect:**
$$NDE = \mathbb{E}[Y_{X=1, M_{X=0}}] - \mathbb{E}[Y_{X=0, M_{X=0}}]$$

**Natural indirect effect:**
$$NIE = \mathbb{E}[Y_{X=0, M_{X=1}}] - \mathbb{E}[Y_{X=0, M_{X=0}}]$$

This decomposition identifies which pathways mediate the observed anomaly.

### 2.7 Sobol Sensitivity Analysis

To quantify parameter importance, we compute Sobol indices [4]:

**First-order index:**
$$S_i = \frac{V[\mathbb{E}(Y|X_i)]}{V[Y]}$$

**Total-order index:**
$$S_{Ti} = \frac{\mathbb{E}[V(Y|X_{\sim i})]}{V[Y]}$$

where X_~i denotes all parameters except X_i. High S_Ti with low S_i indicates interaction effects.

---

## 3. Application: HIV Neuroprotection

### 3.1 The Clinical Paradox

Acute HIV infection presents a neurological paradox: despite peak viral load (10^5.5 copies/mL), cytokine storm, and blood-brain barrier disruption, >90% of patients maintain normal neurocognitive function with preserved N-acetylaspartate (NAA) [5]. In contrast, chronic HIV with suppressed viral load causes HIV-associated neurocognitive disorder (HAND) in 40-50% of patients [6].

We hypothesize that **noise correlation structure**, not amplitude, determines neurometabolic outcome. Specifically, shorter noise correlation length (ξ) during acute inflammation may enhance metabolic protection through more effective decorrelation of deleterious network states.

### 3.2 SSE Foundation

We established the mechanistic foundation through Stochastic Schrödinger Equation (SSE) simulations of microtubule quantum coherence dynamics (see Supplementary Methods). The SSE models spatially correlated environmental noise:

$$\langle \eta(r,t)\eta(r',t') \rangle = \sigma^2 \exp(-|r-r'|/\xi) \delta(t-t')$$

where ξ is the noise correlation length.

### 3.3 Anchor Definition

We defined three anchor phases where protection effects should be minimal:

| Phase | Description | Expected ξ |
|-------|-------------|-----------|
| Healthy | No infection | ~0.79 nm |
| ART-controlled | Suppressed virus | ~0.79 nm |
| Chronic | Stable infection | ~0.79 nm |

And one anomaly phase:

| Phase | Description | Hypothesized ξ |
|-------|-------------|---------------|
| **Acute** | Peak viremia, cytokine storm | <0.79 nm (protection) |

### 3.4 SSE Phase Sweep Results

Monte Carlo ensemble (N=48, 12 per phase) with Γ₀ ∈ [0.03, 0.07], α_c ∈ [0.08, 0.12], base seed 2025:

| Phase | ξ (nm) | γ_mean ± std | t_half | Classification |
|-------|--------|--------------|--------|----------------|
| none | 0.790 | 1.300 ± 0.136 | 0.538 | Anchor |
| art_controlled | 0.790 | 1.308 ± 0.133 | 0.535 | Anchor |
| chronic | 0.790 | 1.307 ± 0.132 | 0.535 | Anchor |
| **acute** | **0.425** | **1.244 ± 0.130** | **0.563** | **Anomaly** |

**Anchor clustering**: CV = 0.33% (excellent)
**Anomaly detection**: γ_acute 4.7% below anchor (protection direction)

### 3.5 Clinical Bayesian Inference

Using the Chae-Causal Framework on clinical MRS data (13 group-level observations, ~220 patients across 4 studies):

**Phase 1: Anchor Calibration**
- Nuisance posteriors: Γ₀ = 0.050 ± 0.008, α_c = 0.099 ± 0.029
- Anchor ξ: 0.790 ± 0.065 nm

**Phase 2: Anomaly Detection**
- Acute ξ posterior: **0.425 ± 0.065 nm** (95% HDI: 0.303–0.541)
- P(ξ_acute < ξ_chronic) = **0.9997** (decisive)
- Cohen's d = **5.63** (very large effect)

**Protection exponent:**
- β_ξ = **2.33 ± 0.51** (95% HDI: 1.49–3.26)
- Superlinear scaling confirmed (β > 1)

### 3.6 Sobol Sensitivity Analysis

Parameter importance ranking:

| Parameter | S₁ (First-order) | S_T (Total) |
|-----------|------------------|-------------|
| ξ | 0.625 | 0.900 |
| β_ξ | 0.045 | 0.220 |
| Γ₀ | 0.012 | 0.095 |
| α_c | 0.008 | 0.078 |

ξ dominates 90% of outcome variance (S_T = 0.900), confirming it as the primary mechanistic driver.

### 3.7 Counterfactual Analysis

Using Pearl's three-step process:

1. **Abduction**: Infer acute-phase parameters from observed NAA
2. **Action**: Intervene to set ξ_acute → ξ_chronic
3. **Prediction**: Compute counterfactual NAA

**Result**: Without the ξ reduction, acute patients would show NAA 0.056 units lower (counterfactual protection effect).

---

## 4. Methodological Validation

### 4.1 Convergence Diagnostics

MCMC convergence for the clinical Bayesian model:
- R̂ < 1.02 for all parameters
- ESS: 142–452 across key parameters
- Divergent transitions: 0

### 4.2 Prior Sensitivity

Results robust to prior specification (Table S2 in Supplementary):
- Flat priors: ξ_acute = 0.431 ± 0.072
- Literature-based: ξ_acute = 0.419 ± 0.058
- Skeptical: ξ_acute = 0.440 ± 0.051

All yield P(ξ_acute < ξ_chronic) > 0.998.

### 4.3 Leave-One-Study-Out

No single study drives conclusions (Table S3):
- Full data: ξ_acute = 0.425 ± 0.065
- −Sailasuta 2016: ξ_acute = 0.431 ± 0.072
- −Young 2014: ξ_acute = 0.419 ± 0.069
- −Sailasuta 2012: ξ_acute = 0.427 ± 0.066
- −Mohamed 2010: ξ_acute = 0.423 ± 0.064

### 4.4 Cross-Cohort Replication

The acute > chronic NAA pattern replicates across independent cohorts:

| Cohort | Location | Acute/Control | Chronic/Control | p |
|--------|----------|---------------|-----------------|---|
| Sailasuta 2012 | Thailand | 1.053 | 0.929 | 0.005 |
| Young 2014 | USA/Uganda | 1.045 | 0.955 | 0.003 |
| Valcour 2015 | Thailand | 1.090 | — | — |

---

## 5. Discussion

### 5.1 Methodological Contributions

The Chae-Causal Framework offers several advantages over traditional approaches:

**1. Separation of calibration and detection**: By defining anchors where competing hypotheses agree, nuisance parameters are constrained *before* anomaly testing. This prevents the confounding that occurs when calibration and detection are performed jointly.

**2. Likelihood-free inference**: ABC-SMC enables rigorous Bayesian inference for complex simulators (like SSE) without requiring tractable likelihoods. The two-phase calibration structure is naturally accommodated.

**3. Mechanistic attribution**: Integration with causal decomposition allows not just detection of anomalies but identification of the pathways through which they operate.

**4. Sensitivity quantification**: Sobol analysis identifies which parameters drive uncertainty, guiding future research priorities.

### 5.2 Limitations

**1. Anchor selection**: The framework's validity depends on appropriate anchor definition. If anchors are contaminated by the effect of interest, calibration is biased.

**2. Computational cost**: ABC-SMC with complex simulators can be expensive. We provide guidance on efficient implementations.

**3. Causal assumptions**: The DAG structure must be specified a priori. Misspecification can lead to erroneous decompositions.

### 5.3 Broader Applications

The Chae-Causal Framework is applicable beyond HIV neuroprotection:

- **Cancer immunology**: Immune checkpoint inhibitor response vs. non-response
- **Pharmacogenomics**: Drug responders vs. non-responders with metabolic anchors
- **Epidemiology**: Outbreak detection against endemic baselines
- **Algorithmic fairness**: Bias detection against calibrated reference populations

The key requirement is identifying anchor states where the effect of interest should be absent or equivalent across conditions.

---

## 6. Software Availability

All code is available at: https://github.com/Nyx-Dynamics/hiv-noise-neuroprotection

### Core Modules

| Module | Purpose |
|--------|---------|
| `quantum/sse/sse_mc_analytics.py` | SSE Monte Carlo ensemble |
| `quantum/sse/sse_interpret.py` | Results interpretation |
| `quantum/bayesian_v3_6_runner.py` | Clinical Bayesian model |
| `priority1_abc_smc_inference.py` | ABC-SMC engine |
| `priority2_causal_path_decomposition.py` | Causal analysis |
| `priority3_sobol_sensitivity.py` | Sensitivity analysis |
| `priority6_integrated_framework.py` | Unified framework |

### Reproduction

```bash
# Clone repository
git clone https://github.com/Nyx-Dynamics/hiv-noise-neuroprotection.git
cd hiv-noise-neuroprotection

# Validate SSE foundation
./scripts/reproduce_sse_foundation.sh

# Run clinical analysis
python -m quantum.bayesian_v3_6_runner --ratio 3_1_1
```

---

## 7. Conclusion

The Chae-Causal Framework provides a rigorous methodology for detecting anomalous protection effects in biological systems. By separating calibration from detection, integrating likelihood-free inference, and enabling causal attribution, the framework addresses fundamental challenges in computational biology.

Application to HIV neuroprotection demonstrates the framework's utility: we successfully identified a 4.7% protective effect in acute infection with decisive statistical evidence (P > 99.9%, Cohen's d = 5.63) and superlinear scaling (β = 2.33). The methodology's key innovation—treating stable biological states as calibration anchors—enables rigorous anomaly detection even when underlying mechanisms are incompletely understood.

We anticipate the framework will prove valuable across diverse biological applications where genuine effects must be distinguished from systematic biases against appropriately calibrated baselines.

---

## Acknowledgements

The author thanks participants in the original clinical studies and the developers of PyMC, ArviZ, and SALib for open-source statistical software.

## Funding

This work was conducted independently without external funding.

## Competing Interests

A.C.D. was previously employed by Gilead Sciences, Inc. (2020–2024). The current work was conducted independently through Nyx Dynamics, LLC.

## Author Contributions

A.C.D. conceived the methodology, implemented the software, conducted analyses, and wrote the manuscript.

---

## References

1. Chae K-H. Breakdown of the Newton-Einstein standard gravity at low acceleration in internal dynamics of wide binary stars. *Astrophys J*. 2023;952:128.

2. Beaumont MA, Cornuet J-M, Marin J-M, Robert CP. Adaptive approximate Bayesian computation. *Biometrika*. 2009;96(4):983-990.

3. Pearl J. *Causality: Models, Reasoning, and Inference*. 2nd ed. Cambridge University Press; 2009.

4. Sobol' IM. Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates. *Math Comput Simul*. 2001;55(1-3):271-280.

5. Sailasuta N, et al. Change in brain magnetic resonance spectroscopy after treatment during acute HIV infection. *PLoS ONE*. 2012;7:e49272.

6. Thompson LJP, et al. HIV-associated neurocognitive disorder: a look into cellular and molecular pathology. *Int J Mol Sci*. 2024;25:4697-4717.

7. Young AC, et al. Cerebral metabolite changes prior to and after antiretroviral therapy in primary HIV infection. *Neurology*. 2014;83:1592-1600.

8. Valcour V, et al. Central nervous system viral invasion and inflammation during acute HIV infection. *J Infect Dis*. 2012;206:275-282.

9. Abril-Pla O, et al. PyMC: a modern and comprehensive probabilistic programming framework in Python. *PeerJ Comput Sci*. 2023;9:e1516.

10. Hoffman MD, Gelman A. The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. *J Mach Learn Res*. 2014;15:1593-1623.

---

## Supplementary Methods

### S1. SSE Simulation Details

The Stochastic Schrödinger Equation simulator implements:

**State evolution:**
$$|ψ(t+dt)⟩ = |ψ(t)⟩ - \frac{i}{\hbar}H|ψ(t)⟩dt - Γ(r,t)|ψ(t)⟩dt + \text{noise}$$

**Spatially correlated noise:**
$$Γ(r,t) = Γ_0 + α_c \cdot \text{colored\_noise}(r, ξ)$$

**Coherence extraction:**
$$C(t) = |⟨ψ(t)|σ_+|ψ(t)⟩|^2$$

**Decay fitting:**
$$C(t) = C_0 \exp(-γt) \Rightarrow γ_{fit}$$

### S2. ABC-SMC Implementation

```python
class ABCSMCEngine:
    def __init__(self, simulator, prior, distance_fn, epsilon_schedule):
        self.simulator = simulator
        self.prior = prior
        self.distance = distance_fn
        self.epsilon = epsilon_schedule
    
    def calibrate_on_anchors(self, anchor_data, n_particles):
        """Phase 1: Calibrate nuisance parameters on anchor data."""
        population = self.prior.sample(n_particles)
        
        for eps in self.epsilon:
            accepted = []
            while len(accepted) < n_particles:
                theta = self._perturb(population)
                y_sim = self.simulator(theta)
                if self.distance(y_sim, anchor_data) < eps:
                    accepted.append(theta)
            population = np.array(accepted)
        
        return population  # Calibrated nuisance posteriors
    
    def detect_anomaly(self, anomaly_data, nuisance_posterior, n_particles):
        """Phase 2: Detect anomaly with calibrated nuisances."""
        # Fix nuisances, infer effect parameters
        ...
```

### S3. Causal DAG for HIV Neuroprotection

```
           HIV Infection
                │
        ┌───────┴───────┐
        ▼               ▼
   Viral Load    Inflammatory
        │          Cytokines
        │               │
        └───────┬───────┘
                ▼
        Noise Correlation (ξ)
                │
                ▼
        Coherence Decay (γ)
                │
                ▼
        NAA Synthesis
                │
                ▼
        MRS NAA/Cr Ratio
```

---

*Word count: ~3,500*
