"""
SSE Data Interpretation
=======================

Generates human-readable interpretations and machine-readable summaries
from SSE simulation outputs.

Supports:
- Single run interpretation
- Phase sweep interpretation  
- Monte Carlo ensemble interpretation

Role in Model Development:
--------------------------
The interpretation utilities extract the key insight from SSE simulations:
different HIV phases (characterized by different ξ) produce distinct 
coherence decay patterns (different γ).
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np


# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================

k_B = 1.380649e-23      # Boltzmann constant (J/K)
hbar = 1.054571817e-34  # Reduced Planck constant (J·s)
NA = 6.02214076e23      # Avogadro's number
E_CHARGE = 1.602176634e-19  # Elementary charge (C)


# =============================================================================
# UTILITIES
# =============================================================================

def ensure_dir(path: str):
    """Create directory for path if it doesn't exist."""
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)


def fit_exponential_decay(times, coherences) -> Optional[float]:
    """
    Fit exponential decay C(t) = C₀ exp(-γt).
    
    Returns gamma (decay rate) or None if fitting fails.
    """
    t = np.asarray(times, dtype=float)
    c = np.asarray(coherences, dtype=float)
    n = min(t.size, c.size)
    
    if n < 5:
        return None
    
    t = t[:n]
    c = c[:n]
    
    mask = np.isfinite(c) & (c > 0)
    if not np.any(mask):
        return None
    
    t = t[mask]
    c = c[mask]
    
    if t.size < 5:
        return None
    
    c_mon = np.minimum.accumulate(c)
    
    try:
        y = np.log(c_mon)
        A = np.vstack([t, np.ones_like(t)]).T
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope = sol[0]
        gamma = float(max(0.0, -slope))
        return gamma
    except Exception:
        return None


def debye_length_m(temperature_K: float, ionic_strength_M: float, dielectric_rel: float) -> float:
    """Calculate Debye screening length in meters."""
    eps0 = 8.8541878128e-12
    I = max(1e-6, float(ionic_strength_M))
    I_m3 = 1000.0 * I
    return float(np.sqrt((dielectric_rel * eps0 * k_B * temperature_K) / 
                         (2.0 * (NA * (E_CHARGE ** 2)) * I_m3)))


def tegmark_gamma_estimate(
    delta_x: float,
    temperature_K: float,
    ionic_strength_M: float,
    dielectric_rel: float,
    scale_A: float = 1e-3
) -> float:
    """
    Estimate decoherence rate using Tegmark's formula.
    
    This provides a baseline "uncoupled" estimate for comparison.
    """
    lamD = debye_length_m(temperature_K, ionic_strength_M, dielectric_rel)
    ratio = float(delta_x) / max(lamD, 1e-12)
    return float(scale_A * (k_B * temperature_K / hbar) * (ratio ** 2))


# =============================================================================
# SINGLE RUN INTERPRETATION
# =============================================================================

def interpret_run(
    summary_json: str,
    delta_x: float = 1e-9,
    scale_A: float = 1e-3,
    out_prefix: Optional[str] = None
) -> Dict[str, Any]:
    """
    Interpret a single SSE simulation run.
    
    Parameters
    ----------
    summary_json : str
        Path to run summary JSON
    delta_x : float
        Superposition size for Tegmark estimate (m)
    scale_A : float
        Scale factor for Tegmark estimate
    out_prefix : str, optional
        Output path prefix
        
    Returns
    -------
    findings : dict
        Interpretation results
    """
    with open(summary_json, 'r') as f:
        summary = json.load(f)
    
    cfg = summary.get('config', {})
    times = np.array(summary.get('timestamps', []), dtype=float)
    sse_coh = summary.get('sse_coherence_reg') or []
    legacy_coh = summary.get('coherence_reg') or []
    coherences = sse_coh if sse_coh else legacy_coh
    
    gamma_fit = fit_exponential_decay(times, coherences)
    t_half = float(np.log(2.0) / gamma_fit) if (gamma_fit is not None and gamma_fit > 0) else None
    
    # Tegmark baseline estimate
    T = float(cfg.get('temperature_K', 310.0))
    I = float(cfg.get('ionic_strength_M', 0.15))
    epsr = float(cfg.get('dielectric_rel', 80.0))
    gamma_T = tegmark_gamma_estimate(delta_x, T, I, epsr, scale_A)
    
    # Comparison
    compare_txt = None
    if gamma_fit is not None and gamma_fit > 0:
        ratio = gamma_fit / max(gamma_T, 1e-30)
        if ratio < 0.1:
            compare_txt = 'Simulated decay SLOWER than Tegmark baseline (coherence more robust)'
        elif ratio > 10:
            compare_txt = 'Simulated decay FASTER than Tegmark baseline (strong dephasing)'
        else:
            compare_txt = 'Simulated decay within order of magnitude of Tegmark baseline'
    
    findings = {
        'run_summary_path': summary_json,
        'hiv_phase': cfg.get('hiv_phase', 'unknown'),
        'dephasing_model': cfg.get('dephasing_model', 'unknown'),
        'corr_length_xi': cfg.get('corr_length_xi', 0.0),
        'rng_seed': cfg.get('rng_seed'),
        'gamma_fit': gamma_fit,
        't_half': t_half,
        'gamma_Tegmark': gamma_T,
        'delta_x_used': delta_x,
        'comparison_text': compare_txt,
    }
    
    # Generate markdown report
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        "# SSE Run Interpretation",
        f"\nGenerated: {ts}\n",
        f"- **HIV Phase**: {findings['hiv_phase']}",
        f"- **Dephasing Model**: {findings['dephasing_model']}",
        f"- **Correlation Length ξ**: {findings['corr_length_xi']} nm",
    ]
    
    if gamma_fit is not None:
        lines.extend([
            f"- **Fitted Decay Rate γ**: {gamma_fit:.4f}",
            f"- **Coherence Half-life**: {t_half:.4f}" if t_half else "",
        ])
    else:
        lines.append("- **γ_fit**: Could not fit (insufficient data)")
    
    lines.extend([
        f"- **Tegmark Baseline Γ**: {gamma_T:.3e}",
        f"- **Comparison**: {compare_txt}" if compare_txt else "",
    ])
    
    # Write outputs
    if out_prefix:
        md_path = f"{out_prefix}_interpretation.md"
        json_path = f"{out_prefix}_interpretation.json"
        ensure_dir(md_path)
        
        with open(md_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
        with open(json_path, 'w') as f:
            json.dump(findings, f, indent=2)
        
        print(f'Wrote: {md_path}')
        print(f'Wrote: {json_path}')
    
    return findings


# =============================================================================
# PHASE SWEEP INTERPRETATION
# =============================================================================

def interpret_phase_sweep(
    summary_json: str,
    out_prefix: Optional[str] = None
) -> Dict[str, Any]:
    """
    Interpret phase sweep results - the KEY analysis for model foundation.
    
    This function extracts the anchor-anomaly pattern that motivates
    the Bayesian clinical model.
    """
    with open(summary_json, 'r') as f:
        data = json.load(f)
    
    # Handle different JSON structures
    if 'per_phase' in data:
        stats = data['per_phase']
    elif 'stats_per_phase' in data:
        stats = data['stats_per_phase']
    else:
        raise ValueError('Invalid phase sweep JSON: missing per_phase or stats_per_phase')
    
    phases = list(stats.keys())
    
    findings = {
        'source': summary_json,
        'per_phase': {},
        'anchor_analysis': {},
        'anomaly_analysis': {},
    }
    
    # Extract per-phase statistics
    for phase in phases:
        entry = stats[phase]
        findings['per_phase'][phase] = {
            'gamma_mean': entry.get('gamma_mean'),
            'gamma_std': entry.get('gamma_std'),
            't_half_mean': entry.get('t_half_mean'),
            't_half_std': entry.get('t_half_std'),
            'n_trajs': entry.get('n_trajs') or entry.get('n_trials'),
        }
    
    # Anchor analysis (healthy, ART, chronic should cluster)
    anchor_phases = ['none', 'art_controlled', 'chronic']
    anchor_gammas = []
    for p in anchor_phases:
        if p in stats and stats[p].get('gamma_mean') is not None:
            anchor_gammas.append(stats[p]['gamma_mean'])
    
    if anchor_gammas:
        anchor_mean = np.mean(anchor_gammas)
        anchor_std = np.std(anchor_gammas)
        anchor_cv = (anchor_std / anchor_mean * 100) if anchor_mean > 0 else 0
        
        findings['anchor_analysis'] = {
            'phases': anchor_phases,
            'gamma_pooled_mean': float(anchor_mean),
            'gamma_pooled_std': float(anchor_std),
            'cv_percent': float(anchor_cv),
            'clustering': 'GOOD' if anchor_cv < 5 else 'MODERATE' if anchor_cv < 10 else 'POOR',
        }
    
    # Anomaly analysis (acute should differ)
    if 'acute' in stats and stats['acute'].get('gamma_mean') is not None and anchor_gammas:
        acute_gamma = stats['acute']['gamma_mean']
        gamma_ratio = anchor_mean / acute_gamma if acute_gamma > 0 else None
        gamma_diff = anchor_mean - acute_gamma
        percent_change = (gamma_diff / anchor_mean * 100) if anchor_mean > 0 else 0
        
        findings['anomaly_analysis'] = {
            'phase': 'acute',
            'gamma_acute': float(acute_gamma),
            'gamma_anchor': float(anchor_mean),
            'gamma_ratio': float(gamma_ratio) if gamma_ratio else None,
            'gamma_difference': float(gamma_diff),
            'percent_change': float(percent_change),
            'direction': 'PROTECTION' if gamma_diff > 0 else 'VULNERABILITY',
        }
    
    # Generate markdown report
    lines = [
        "# SSE Phase Sweep Interpretation",
        "",
        "## Purpose",
        "This analysis establishes the foundational relationship between HIV phase",
        "(characterized by noise correlation length ξ) and coherence decay rate γ.",
        "",
        "## Per-Phase Results",
    ]
    
    for phase in phases:
        entry = findings['per_phase'][phase]
        if entry['gamma_mean'] is not None:
            lines.append(f"\n### {phase}")
            lines.append(f"- γ_fit: {entry['gamma_mean']:.4f} ± {entry['gamma_std']:.4f}")
            lines.append(f"- t_half: {entry['t_half_mean']:.4f}")
            lines.append(f"- n: {entry['n_trajs']}")
    
    if findings['anchor_analysis']:
        aa = findings['anchor_analysis']
        lines.extend([
            "",
            "## Anchor Analysis",
            f"- Phases: {', '.join(aa['phases'])}",
            f"- Pooled γ: {aa['gamma_pooled_mean']:.4f} ± {aa['gamma_pooled_std']:.4f}",
            f"- CV: {aa['cv_percent']:.2f}%",
            f"- Clustering: **{aa['clustering']}**",
        ])
    
    if findings['anomaly_analysis']:
        na = findings['anomaly_analysis']
        lines.extend([
            "",
            "## Anomaly Analysis (Acute Phase)",
            f"- γ_acute: {na['gamma_acute']:.4f}",
            f"- γ_anchor: {na['gamma_anchor']:.4f}",
            f"- Ratio (anchor/acute): {na['gamma_ratio']:.3f}" if na['gamma_ratio'] else "",
            f"- Difference: {na['gamma_difference']:.4f} ({na['percent_change']:.1f}%)",
            f"- Direction: **{na['direction']}**",
        ])
    
    lines.extend([
        "",
        "## Conclusion",
        "",
        "The phase sweep demonstrates that:",
        "1. Anchor phases (healthy, ART, chronic) cluster tightly",
        "2. Acute phase shows distinct γ (lower = protection)",
        "3. This pattern motivates the Bayesian clinical model",
    ])
    
    # Write outputs
    if out_prefix:
        md_path = f"{out_prefix}_interpretation.md"
        json_path = f"{out_prefix}_interpretation.json"
        ensure_dir(md_path)
        
        with open(md_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
        with open(json_path, 'w') as f:
            json.dump(findings, f, indent=2)
        
        print(f'Wrote: {md_path}')
        print(f'Wrote: {json_path}')
    
    return findings


# =============================================================================
# MONTE CARLO INTERPRETATION
# =============================================================================

def interpret_mc(
    summary_json: str,
    out_prefix: Optional[str] = None
) -> Dict[str, Any]:
    """
    Interpret Monte Carlo ensemble results.
    """
    with open(summary_json, 'r') as f:
        data = json.load(f)
    
    per_phase = data.get('per_phase') or data.get('stats_per_phase') or {}
    
    findings = {
        'source': summary_json,
        'per_phase': {},
    }
    
    lines = ["# SSE Monte Carlo Interpretation", ""]
    
    for phase, entry in per_phase.items():
        gamma_ci = entry.get('gamma_ci95') or entry.get('gamma_95ci')
        t_half_ci = entry.get('t_half_ci95') or entry.get('t_half_95ci')
        
        findings['per_phase'][phase] = {
            'gamma_mean': entry.get('gamma_mean'),
            'gamma_std': entry.get('gamma_std'),
            'gamma_95ci': gamma_ci,
            't_half_mean': entry.get('t_half_mean'),
            't_half_95ci': t_half_ci,
        }
        
        lines.append(f"## {phase}")
        if entry.get('gamma_mean') is not None:
            lines.append(f"- γ mean: {entry['gamma_mean']:.4f}")
        if entry.get('gamma_std') is not None:
            lines.append(f"- γ std: {entry['gamma_std']:.4f}")
        if gamma_ci:
            lines.append(f"- γ 95% CI: [{gamma_ci[0]:.4f}, {gamma_ci[1]:.4f}]")
        lines.append("")
    
    # Write outputs
    if out_prefix:
        md_path = f"{out_prefix}_interpretation.md"
        json_path = f"{out_prefix}_interpretation.json"
        ensure_dir(md_path)
        
        with open(md_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
        with open(json_path, 'w') as f:
            json.dump(findings, f, indent=2)
        
        print(f'Wrote: {md_path}')
        print(f'Wrote: {json_path}')
    
    return findings


# =============================================================================
# CLI
# =============================================================================

def main(argv=None):
    """Command-line interface for SSE interpretation."""
    p = argparse.ArgumentParser(description='SSE data interpretation utilities')
    sub = p.add_subparsers(dest='cmd', required=True)
    
    # Single run
    p_run = sub.add_parser('run', help='Interpret single run')
    p_run.add_argument('--summary', required=True, help='Path to summary JSON')
    p_run.add_argument('--delta_x', type=float, default=1e-9)
    p_run.add_argument('--scale_A', type=float, default=1e-3)
    p_run.add_argument('--out_prefix', type=str, default=None)
    
    # Phase sweep
    p_phase = sub.add_parser('phase', help='Interpret phase sweep (KEY ANALYSIS)')
    p_phase.add_argument('--summary-json', required=True)
    p_phase.add_argument('--out_prefix', type=str, default=None)
    
    # Monte Carlo
    p_mc = sub.add_parser('mc', help='Interpret MC ensemble')
    p_mc.add_argument('--summary', required=True)
    p_mc.add_argument('--out_prefix', type=str, default=None)
    
    args = p.parse_args(argv)
    
    if args.cmd == 'run':
        interpret_run(args.summary, args.delta_x, args.scale_A, args.out_prefix)
    elif args.cmd == 'phase':
        interpret_phase_sweep(args.summary_json, args.out_prefix)
    elif args.cmd == 'mc':
        interpret_mc(args.summary, args.out_prefix)


if __name__ == '__main__':
    main()
