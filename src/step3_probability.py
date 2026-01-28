# STEP 3: Probability Calculation (Chae's Key Metric)
# ====================================================

import numpy as np
np.random.seed(42)

# Parameters
anchor_gamma = 1.305
anchor_sd = 0.077
anomaly_gamma = 1.244
anomaly_sd = 0.130

# Monte Carlo
n_mc = 100000
anchor_samples = np.random.normal(anchor_gamma, anchor_sd, n_mc)
anomaly_samples = np.random.normal(anomaly_gamma, anomaly_sd, n_mc)

# P(acute has lower decoherence) = P(γ_acute < γ_anchor)
p_protected = np.mean(anomaly_samples < anchor_samples)

print(f"P(γ_acute < γ_anchor) = {p_protected:.3f}")
print(f"  → {p_protected*100:.1f}% probability acute is protected")

# Cohen's d
pooled_sd = np.sqrt((anchor_sd**2 + anomaly_sd**2) / 2)
cohens_d = (anchor_gamma - anomaly_gamma) / pooled_sd
print(f"Cohen's d = {cohens_d:.2f}")

# RESULT: P = 65.7%, d = 0.57 (medium effect)
# Direction correct, magnitude needs calibration
