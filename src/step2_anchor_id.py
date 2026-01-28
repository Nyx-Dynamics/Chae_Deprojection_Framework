# STEP 2: Chae Anchor Identification
# ===================================

import numpy as np

# Your phases map to Chae's framework:
ANCHOR_PHASES = ['none', 'art_controlled', 'chronic']  # = "Newtonian regime"
ANOMALY_PHASE = 'acute'  # = "MOND regime"

# Pooled anchor statistics
anchor_gamma = np.mean([1.300, 1.308, 1.307])  # = 1.305
anchor_gamma_se = 0.077 / np.sqrt(3)  # SE of pooled mean

anomaly_gamma = 1.244
anomaly_gamma_sd = 0.130

# Effect
delta_gamma = anchor_gamma - anomaly_gamma  # = 0.061
gamma_ratio = anchor_gamma / anomaly_gamma  # = 1.049 (5% effect)

print(f"Anchor γ: {anchor_gamma:.3f}")
print(f"Anomaly γ: {anomaly_gamma:.3f}")
print(f"Δγ: {delta_gamma:.3f}")
print(f"Ratio: {gamma_ratio:.3f}")

# RESULT: Acute has 5% LOWER decoherence = PROTECTED
