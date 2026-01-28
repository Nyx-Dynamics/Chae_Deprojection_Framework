# STEP 1: SSE Phase Sweep Data Summary
# =====================================
# Self-contained - no dependencies

SSE_DATA = {
    "none": {"gamma": 1.300, "gamma_sd": 0.136, "t_half": 0.538, "n": 12},
    "art_controlled": {"gamma": 1.308, "gamma_sd": 0.133, "t_half": 0.535, "n": 12},
    "chronic": {"gamma": 1.307, "gamma_sd": 0.132, "t_half": 0.535, "n": 12},
    "acute": {"gamma": 1.244, "gamma_sd": 0.130, "t_half": 0.563, "n": 12},
}

# KEY FINDING:
# - Anchor (none/ART/chronic): γ ≈ 1.305 (cluster together)
# - Anomaly (acute): γ = 1.244 (LOWER = more protected)
# - Direction is CORRECT per noise decorrelation hypothesis
