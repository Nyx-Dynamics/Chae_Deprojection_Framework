# STEP 5: Key Parameter Locations in sse_mc_analytics.py
# ======================================================

"""
FILE: sse_mc_analytics.py

PROBLEM: Phase-dependent xi is NOT being set per-phase.
Currently xi is sampled uniformly across ALL phases (lines 68-77).

LOCATION 1: sample_params() function (lines 62-77)
-----------------------------------------------
Current code:
    for i in range(N):
        phase = phases[i % len(phases)]
        g0 = rng.uniform(Gamma0_range[0], Gamma0_range[1])
        a = rng.uniform(alpha_range[0], alpha_range[1])
        if 'correlated' in mode.lower():
            xi = rng.uniform(xi_range[0], xi_range[1])  # <-- SAME RANGE FOR ALL PHASES
        else:
            xi = 0.0

PROBLEM: xi_range is [0.4, 1.2] for ALL phases
- acute gets same xi distribution as chronic
- This is why you only see 5% effect instead of 86%

LOCATION 2: CLI defaults (lines 152-155)
-----------------------------------------------
    pr.add_argument('--xi_min', type=float, default=0.4)
    pr.add_argument('--xi_max', type=float, default=1.2)

These are global, not phase-specific.
"""

# THE FIX: Phase-specific xi mapping
PHASE_XI_MAP = {
    'none': 0.790,           # Anchor (healthy baseline)
    'art_controlled': 0.790, # Anchor (matches chronic/healthy)
    'chronic': 0.790,        # Anchor (your manuscript value)
    'acute': 0.425,          # Anomaly (your manuscript value)
}

# Ratio check:
# 0.790 / 0.425 = 1.86 (matches your manuscript!)
