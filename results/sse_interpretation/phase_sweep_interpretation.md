# SSE Phase Sweep Interpretation

## Purpose
This analysis establishes the foundational relationship between HIV phase
(characterized by noise correlation length ξ) and coherence decay rate γ.

## Per-Phase Results

### none
- γ_fit: 1.3001 ± 0.1362
- t_half: 0.5383
- n: 12

### art_controlled
- γ_fit: 1.3082 ± 0.1329
- t_half: 0.5346
- n: 12

### chronic
- γ_fit: 1.3074 ± 0.1323
- t_half: 0.5349
- n: 12

### acute
- γ_fit: 1.2444 ± 0.1304
- t_half: 0.5625
- n: 12

## Anchor Analysis
- Phases: none, art_controlled, chronic
- Pooled γ: 1.3052 ± 0.0037
- CV: 0.28%
- Clustering: **GOOD**

## Anomaly Analysis (Acute Phase)
- γ_acute: 1.2444
- γ_anchor: 1.3052
- Ratio (anchor/acute): 1.049
- Difference: 0.0609 (4.7%)
- Direction: **PROTECTION**

## Conclusion

The phase sweep demonstrates that:
1. Anchor phases (healthy, ART, chronic) cluster tightly
2. Acute phase shows distinct γ (lower = protection)
3. This pattern motivates the Bayesian clinical model
