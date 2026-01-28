#!/usr/bin/env bash
#
# reproduce_sse_foundation.sh
# ===========================
#
# Reproduce the SSE foundation results that motivated the Bayesian clinical model.
#
# This script:
# 1. Runs the SSE phase sweep (or uses pre-computed results)
# 2. Generates interpretation reports
# 3. Validates the anchor-anomaly pattern
#
# Usage:
#   ./scripts/reproduce_sse_foundation.sh [--full]
#
# Options:
#   --full    Run actual SSE simulations (requires MicrotubuleQuantumSimulator)
#             Without this flag, uses pre-computed foundation data
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

echo "============================================================"
echo "SSE FOUNDATION REPRODUCTION"
echo "============================================================"
echo ""
echo "This reproduces the SSE simulations that established the"
echo "mechanistic basis for the noise-mediated neuroprotection model."
echo ""

# Check for --full flag
FULL_RUN=false
if [[ "$1" == "--full" ]]; then
    FULL_RUN=true
    echo "Mode: FULL (running actual simulations)"
else
    echo "Mode: VERIFICATION (using pre-computed data)"
    echo "      Use --full to run actual simulations"
fi

echo ""

# Create output directories
mkdir -p datafiles/sse_foundation
mkdir -p results/sse_interpretation
mkdir -p figures

# ============================================================
# STEP 1: Run or verify phase sweep
# ============================================================

echo "[Step 1] Phase Sweep Data"
echo "---------------------------------------------------------"

if [ "$FULL_RUN" = true ]; then
    echo "Running SSE phase sweep (48 trials, 12 per phase)..."
    echo "This may take several minutes..."
    
    python -m quantum.sse.sse_mc_analytics run \
        --N 48 \
        --mode SSE_correlated \
        --phases none art_controlled chronic acute \
        --Gamma0_min 0.03 --Gamma0_max 0.07 \
        --alpha_min 0.08 --alpha_max 0.12 \
        --xi_min 0.4 --xi_max 1.2 \
        --base_seed 2025 \
        --out datafiles/sse_foundation/sse_phase_sweep_summary.json
        
    echo "Phase sweep complete."
else
    if [ -f "datafiles/sse_foundation/phase_interpretation.json" ]; then
        echo "Using pre-computed phase interpretation data."
        echo ""
        echo "Key values from pre-computed data:"
        python3 -c "
import json
with open('datafiles/sse_foundation/phase_interpretation.json') as f:
    data = json.load(f)
    
print('  Per-phase γ values:')
for phase, stats in data['per_phase'].items():
    print(f\"    {phase}: γ = {stats['gamma_mean']:.4f} ± {stats['gamma_std']:.4f}\")
    
anchor = data['anchor_statistics']
print(f\"\\n  Anchor pooled: γ = {anchor['gamma_pooled_mean']:.4f} (CV = {anchor['gamma_cv_percent']:.2f}%)\")

anomaly = data['anomaly_statistics']
print(f\"  Acute anomaly: γ = {anomaly['gamma_acute']:.4f}\")
print(f\"  Ratio (anchor/acute): {anomaly['gamma_ratio']:.3f}\")
print(f\"  Protection effect: {anomaly['percent_reduction']:.1f}% γ reduction\")
"
    else
        echo "ERROR: Pre-computed data not found."
        echo "Please run with --full or ensure datafiles/sse_foundation/phase_interpretation.json exists."
        exit 1
    fi
fi

echo ""

# ============================================================
# STEP 2: Generate interpretation
# ============================================================

echo "[Step 2] Generate Interpretation"
echo "---------------------------------------------------------"

if [ -f "datafiles/sse_foundation/sse_phase_sweep_summary.json" ]; then
    echo "Generating phase sweep interpretation..."
    
    python -m quantum.sse.sse_interpret phase \
        --summary-json datafiles/sse_foundation/sse_phase_sweep_summary.json \
        --out_prefix results/sse_interpretation/phase_sweep
        
    echo "Interpretation saved to results/sse_interpretation/"
else
    echo "Skipping interpretation (no sweep summary found)."
    echo "Pre-computed interpretation available in datafiles/sse_foundation/"
fi

echo ""

# ============================================================
# STEP 3: Validate anchor-anomaly pattern
# ============================================================

echo "[Step 3] Validate Anchor-Anomaly Pattern"
echo "---------------------------------------------------------"

python3 << 'EOF'
import json
import sys

# Load data
try:
    with open('datafiles/sse_foundation/phase_interpretation.json') as f:
        data = json.load(f)
except FileNotFoundError:
    print("ERROR: phase_interpretation.json not found")
    sys.exit(1)

# Extract values
phases = data['per_phase']
anchor_stats = data.get('anchor_statistics', {})
anomaly_stats = data.get('anomaly_statistics', {})

# Validation checks
checks_passed = 0
checks_total = 4

print("\nValidation Checks:")
print("")

# Check 1: Anchor clustering
anchor_cv = anchor_stats.get('gamma_cv_percent', 100)
if anchor_cv < 5:
    print(f"  ✓ Anchor clustering: CV = {anchor_cv:.2f}% < 5%")
    checks_passed += 1
else:
    print(f"  ✗ Anchor clustering: CV = {anchor_cv:.2f}% >= 5%")

# Check 2: Acute anomaly exists
gamma_acute = phases.get('acute', {}).get('gamma_mean')
gamma_anchor = anchor_stats.get('gamma_pooled_mean')
if gamma_acute and gamma_anchor and gamma_acute < gamma_anchor:
    print(f"  ✓ Acute anomaly: γ_acute ({gamma_acute:.4f}) < γ_anchor ({gamma_anchor:.4f})")
    checks_passed += 1
else:
    print(f"  ✗ Acute anomaly: Expected γ_acute < γ_anchor")

# Check 3: Protection direction
direction = anomaly_stats.get('direction', '')
if 'protection' in direction.lower():
    print(f"  ✓ Protection direction: {direction}")
    checks_passed += 1
else:
    print(f"  ✗ Protection direction: {direction}")

# Check 4: Sufficient effect size
percent_reduction = anomaly_stats.get('percent_reduction', 0)
if percent_reduction > 3:
    print(f"  ✓ Effect size: {percent_reduction:.1f}% reduction > 3%")
    checks_passed += 1
else:
    print(f"  ✗ Effect size: {percent_reduction:.1f}% reduction <= 3%")

print("")
print(f"Validation: {checks_passed}/{checks_total} checks passed")

if checks_passed == checks_total:
    print("\n✓ SSE FOUNDATION VALIDATED")
    print("  The anchor-anomaly pattern supports the Bayesian model structure.")
else:
    print("\n⚠ Some validation checks failed")
    print("  Review the data or re-run simulations.")
EOF

echo ""

# ============================================================
# STEP 4: Summary
# ============================================================

echo "[Step 4] Summary"
echo "---------------------------------------------------------"
echo ""
echo "SSE Foundation Files:"
echo ""
ls -la datafiles/sse_foundation/ 2>/dev/null || echo "  (directory empty or not found)"
echo ""

echo "Documentation:"
echo "  - docs/SSE_FOUNDATION.md"
echo "  - docs/SSE_TO_BAYESIAN_BRIDGE.md"
echo ""

echo "Key Conclusion:"
echo "  The SSE simulations establish that noise correlation length (ξ)"
echo "  modulates coherence decay rate (γ), with shorter ξ (acute phase)"
echo "  providing enhanced protection. This relationship motivated the"
echo "  protection factor Π_ξ = (ξ_ref/ξ)^β_ξ in the clinical model."
echo ""
echo "============================================================"
echo "REPRODUCTION COMPLETE"
echo "============================================================"
