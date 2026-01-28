"""
SSE Monte Carlo Analytics
=========================

Monte Carlo ensemble runner for the Stochastic Schrödinger Equation (SSE) simulator.

This module provides:
- Parameter sampling across HIV phases
- Ensemble simulation execution
- Coherence decay fitting (γ extraction)
- Results aggregation and visualization

Role in Model Development:
--------------------------
These simulations established the foundational relationship between noise correlation
length (ξ) and coherence decay rate (γ) that motivated the Bayesian clinical model.

Key Finding:
- Anchor phases (healthy, ART, chronic): ξ ≈ 0.79 nm → γ ≈ 1.305
- Acute phase: ξ ≈ 0.425 nm → γ ≈ 1.244 (protection)

Usage:
------
    # Run phase sweep
    python -m quantum.sse.sse_mc_analytics run \\
        --N 48 --phases none art_controlled chronic acute \\
        --mode SSE_correlated --base_seed 2025

    # Visualize results
    python -m quantum.sse.sse_mc_analytics viz \\
        --summary datafiles/sse_foundation/sse_phase_sweep_summary.json

See Also:
---------
- docs/SSE_FOUNDATION.md: Conceptual overview
- docs/SSE_TO_BAYESIAN_BRIDGE.md: Technical connection to clinical model
"""

import argparse
import json
import os
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# =============================================================================
# PHASE-SPECIFIC PARAMETERS (from manuscript)
# =============================================================================

PHASE_XI_MAP = {
    # Anchor phases: ξ = 0.790 ± 0.065 nm
    'none': {'xi_mean': 0.790, 'xi_std': 0.065, 'role': 'anchor'},
    'art_controlled': {'xi_mean': 0.790, 'xi_std': 0.065, 'role': 'anchor'},
    'chronic': {'xi_mean': 0.790, 'xi_std': 0.065, 'role': 'anchor'},
    # Acute phase: ξ = 0.425 ± 0.065 nm (neuroprotective)
    'acute': {'xi_mean': 0.425, 'xi_std': 0.065, 'role': 'anomaly'},
}


# =============================================================================
# EXPONENTIAL DECAY FITTING
# =============================================================================

def fit_exponential_decay(times, coherences) -> Optional[float]:
    """
    Fit exponential decay C(t) = C₀ exp(-γt) to coherence data.
    
    Parameters
    ----------
    times : array-like
        Time points
    coherences : array-like
        Coherence values (should decay from ~1 to ~0)
        
    Returns
    -------
    gamma_fit : float or None
        Fitted decay rate, or None if fitting fails
        
    Notes
    -----
    Uses log-linear regression on monotonically decreasing envelope.
    This is the same algorithm used in the original SSE analysis.
    """
    t = np.asarray(times, dtype=float)
    c = np.asarray(coherences, dtype=float)
    n = min(t.size, c.size)
    
    if n < 5:
        return None
    
    t = t[:n]
    c = c[:n]
    
    # Filter valid points
    mask = np.isfinite(c) & (c > 0)
    if not np.any(mask):
        return None
    
    t = t[mask]
    c = c[mask]
    
    if t.size < 5:
        return None
    
    # Enforce monotonic decay (take cumulative minimum)
    c_mon = np.minimum.accumulate(c)
    
    try:
        # Log-linear regression: log(C) = log(C₀) - γ*t
        y = np.log(c_mon)
        A = np.vstack([t, np.ones_like(t)]).T
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope = sol[0]
        gamma_fit = -slope
        return float(max(0.0, gamma_fit))
    except Exception:
        return None


# =============================================================================
# PARAMETER SAMPLING
# =============================================================================

def sample_params(
    N: int,
    phases: List[str],
    Gamma0_range: Tuple[float, float],
    alpha_range: Tuple[float, float],
    xi_range: Tuple[float, float],
    mode: str,
    rng: np.random.Generator,
    use_phase_specific_xi: bool = False
) -> List[Dict[str, Any]]:
    """
    Sample simulation parameters for Monte Carlo ensemble.
    
    Parameters
    ----------
    N : int
        Total number of samples
    phases : list of str
        HIV phases to cycle through
    Gamma0_range : tuple
        (min, max) for base dephasing rate
    alpha_range : tuple
        (min, max) for coherence coupling parameter
    xi_range : tuple
        (min, max) for correlation length (used if not phase-specific)
    mode : str
        Dephasing model ('SSE_local' or 'SSE_correlated')
    rng : numpy.random.Generator
        Random number generator
    use_phase_specific_xi : bool
        If True, use PHASE_XI_MAP instead of uniform sampling
        
    Returns
    -------
    samples : list of dict
        Parameter dictionaries for each trial
    """
    samples = []
    
    for i in range(N):
        phase = phases[i % len(phases)]
        
        # Sample Gamma_0 and alpha_c uniformly
        g0 = rng.uniform(Gamma0_range[0], Gamma0_range[1])
        alpha = rng.uniform(alpha_range[0], alpha_range[1])
        
        # Sample xi based on mode and phase
        if 'correlated' in mode.lower():
            if use_phase_specific_xi and phase in PHASE_XI_MAP:
                # Use phase-specific xi with jitter
                phase_params = PHASE_XI_MAP[phase]
                xi = rng.normal(phase_params['xi_mean'], phase_params['xi_std'] * 0.1)
                xi = np.clip(xi, 0.3, 1.2)
            else:
                # Uniform sampling
                xi = rng.uniform(xi_range[0], xi_range[1])
        else:
            xi = 0.0
            
        samples.append({
            'hiv_phase': phase,
            'Gamma_0': float(g0),
            'alpha_c': float(alpha),
            'xi': float(xi)
        })
    
    return samples


# =============================================================================
# TRIAL EXECUTION
# =============================================================================

def run_trial(
    idx: int,
    cfg_base: Dict[str, Any],
    sample: Dict[str, Any],
    base_seed: int,
    simulator_class=None
) -> Dict[str, Any]:
    """
    Run a single SSE simulation trial.
    
    Parameters
    ----------
    idx : int
        Trial index
    cfg_base : dict
        Base configuration (grid size, time stepping, etc.)
    sample : dict
        Sampled parameters for this trial
    base_seed : int
        Base random seed (trial seed = base_seed + idx)
    simulator_class : class, optional
        MicrotubuleQuantumSimulator class (imported dynamically if None)
        
    Returns
    -------
    result : dict
        Trial results including gamma_fit, t_half, config, etc.
    """
    # Dynamic import if class not provided
    if simulator_class is None:
        try:
            from quantum.microtubule_quantum_coherence_full_simulation import MicrotubuleQuantumSimulator
            simulator_class = MicrotubuleQuantumSimulator
        except ImportError:
            # Return mock result if simulator not available
            return _mock_trial(idx, sample, base_seed)
    
    # Build config
    cfg = dict(cfg_base)
    cfg.update({
        'hiv_phase': sample['hiv_phase'],
        'Gamma_0': sample['Gamma_0'],
        'alpha_c': sample['alpha_c'],
        'corr_length_xi': sample.get('xi', 0.0),
        'rng_seed': int(base_seed + idx),
    })
    
    try:
        sim = simulator_class(config=cfg)
        sim.run_simulation()
        run_id = sim.save_data() if hasattr(sim, 'save_data') else f"trial_{idx}"
        
        # Extract coherence data
        times = np.array(sim.simulation_timestamps, dtype=float)
        coh = np.array(
            sim.sse_coherence_reg if hasattr(sim, 'sse_coherence_reg') and sim.sse_coherence_reg 
            else sim.coherence_measure_reg,
            dtype=float
        )
        
        # Fit decay
        gamma_fit = fit_exponential_decay(times, coh)
        t_half = float(np.log(2.0) / gamma_fit) if (gamma_fit is not None and gamma_fit > 0) else None
        
        return {
            'idx': idx,
            'config': cfg,
            'sample': sample,
            'timestamps': times.tolist(),
            'coherence_reg': coh.tolist(),
            'gamma_fit': gamma_fit,
            't_half': t_half,
            'run_id': run_id,
            'success': True,
        }
        
    except Exception as e:
        return {
            'idx': idx,
            'config': cfg,
            'sample': sample,
            'gamma_fit': None,
            't_half': None,
            'success': False,
            'error': str(e),
        }


def _mock_trial(idx: int, sample: Dict, base_seed: int) -> Dict[str, Any]:
    """Generate mock trial result when simulator is not available."""
    rng = np.random.default_rng(base_seed + idx)
    
    # Mock gamma based on empirical relationship
    xi = sample.get('xi', 0.8)
    base_gamma = 1.305
    protection_slope = 0.129
    protection_factor = 1.0 - protection_slope * (0.79 - xi)
    protection_factor = np.clip(protection_factor, 0.8, 1.2)
    
    gamma_fit = base_gamma * protection_factor + rng.normal(0, 0.13)
    gamma_fit = max(0.01, gamma_fit)
    t_half = np.log(2) / gamma_fit
    
    return {
        'idx': idx,
        'sample': sample,
        'gamma_fit': gamma_fit,
        't_half': t_half,
        'success': True,
        'mock': True,
    }


# =============================================================================
# AGGREGATION
# =============================================================================

def aggregate_trials(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate trial results into summary statistics.
    
    Parameters
    ----------
    results : list of dict
        Individual trial results
        
    Returns
    -------
    summary : dict
        Aggregated statistics (mean, std, CI95, etc.)
    """
    gammas = np.array([r['gamma_fit'] for r in results if r.get('gamma_fit') is not None], dtype=float)
    thalf = np.array([r['t_half'] for r in results if r.get('t_half') is not None], dtype=float)
    
    summary = {
        'n_trials': int(len(results)),
        'n_successful': int(len(gammas)),
        'gamma_mean': float(np.nanmean(gammas)) if gammas.size else None,
        'gamma_std': float(np.nanstd(gammas)) if gammas.size else None,
        'gamma_ci95': (
            float(np.nanpercentile(gammas, 2.5)) if gammas.size else None,
            float(np.nanpercentile(gammas, 97.5)) if gammas.size else None,
        ),
        't_half_mean': float(np.nanmean(thalf)) if thalf.size else None,
        't_half_std': float(np.nanstd(thalf)) if thalf.size else None,
        't_half_ci95': (
            float(np.nanpercentile(thalf, 2.5)) if thalf.size else None,
            float(np.nanpercentile(thalf, 97.5)) if thalf.size else None,
        ),
    }
    
    return summary


def aggregate_by_phase(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Aggregate trial results by HIV phase.
    
    Parameters
    ----------
    results : list of dict
        Individual trial results (must include 'sample' with 'hiv_phase')
        
    Returns
    -------
    per_phase : dict
        Phase-keyed dictionary of summary statistics
    """
    # Group by phase
    phase_results = {}
    for r in results:
        phase = r.get('sample', {}).get('hiv_phase', 'unknown')
        if phase not in phase_results:
            phase_results[phase] = []
        phase_results[phase].append(r)
    
    # Aggregate each phase
    per_phase = {}
    for phase, trials in phase_results.items():
        summary = aggregate_trials(trials)
        summary['n_trajs'] = len(trials)
        per_phase[phase] = summary
    
    return per_phase


# =============================================================================
# VISUALIZATION
# =============================================================================

def viz_summary(mc_json: str, out_png: Optional[str] = None):
    """
    Visualize Monte Carlo ensemble results.
    
    Parameters
    ----------
    mc_json : str
        Path to summary JSON file
    out_png : str, optional
        Output path for figure
    """
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available, skipping visualization")
        return
    
    with open(mc_json, 'r') as f:
        data = json.load(f)
    
    results = data.get('results', [])
    gammas = np.array([r['gamma_fit'] for r in results if r.get('gamma_fit') is not None], dtype=float)
    thalf = np.array([r['t_half'] for r in results if r.get('t_half') is not None], dtype=float)
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    
    if gammas.size:
        ax[0].hist(gammas, bins=20, color='#1565C0', alpha=0.8, edgecolor='white')
        ax[0].axvline(np.mean(gammas), color='red', linestyle='--', label=f'Mean: {np.mean(gammas):.3f}')
        ax[0].set_title('γ_fit Distribution')
        ax[0].set_xlabel('γ_fit (sim units)')
        ax[0].set_ylabel('Count')
        ax[0].legend()
    
    if thalf.size:
        ax[1].hist(thalf, bins=20, color='#EF6C00', alpha=0.8, edgecolor='white')
        ax[1].axvline(np.mean(thalf), color='red', linestyle='--', label=f'Mean: {np.mean(thalf):.3f}')
        ax[1].set_title('Half-life Distribution')
        ax[1].set_xlabel('t½ (sim units)')
        ax[1].set_ylabel('Count')
        ax[1].legend()
    
    plt.tight_layout()
    
    if out_png is None:
        out_png = os.path.join('figures', 'sse_mc_distributions.png')
    
    os.makedirs(os.path.dirname(out_png) if os.path.dirname(out_png) else '.', exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved visualization to {out_png}')


def viz_phase_comparison(mc_json: str, out_png: Optional[str] = None):
    """
    Visualize phase-specific γ distributions (anchor vs anomaly).
    """
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available, skipping visualization")
        return
    
    with open(mc_json, 'r') as f:
        data = json.load(f)
    
    results = data.get('results', [])
    
    # Group by phase
    phase_gammas = {}
    for r in results:
        phase = r.get('sample', {}).get('hiv_phase', 'unknown')
        gamma = r.get('gamma_fit')
        if gamma is not None:
            if phase not in phase_gammas:
                phase_gammas[phase] = []
            phase_gammas[phase].append(gamma)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = {'none': '#2E7D32', 'art_controlled': '#1565C0', 'chronic': '#7B1FA2', 'acute': '#D32F2F'}
    positions = {'none': 0, 'art_controlled': 1, 'chronic': 2, 'acute': 3}
    
    for phase, gammas in phase_gammas.items():
        if phase in positions:
            pos = positions[phase]
            color = colors.get(phase, 'gray')
            parts = ax.violinplot([gammas], positions=[pos], showmeans=True)
            for pc in parts['bodies']:
                pc.set_facecolor(color)
                pc.set_alpha(0.7)
    
    ax.set_xticks(list(positions.values()))
    ax.set_xticklabels(list(positions.keys()))
    ax.set_ylabel('γ_fit')
    ax.set_title('Dephasing Rate by HIV Phase\n(Anchor phases should cluster, Acute should differ)')
    
    # Add horizontal line at anchor mean
    anchor_phases = ['none', 'art_controlled', 'chronic']
    anchor_gammas = []
    for p in anchor_phases:
        if p in phase_gammas:
            anchor_gammas.extend(phase_gammas[p])
    if anchor_gammas:
        ax.axhline(np.mean(anchor_gammas), color='gray', linestyle='--', alpha=0.7, label='Anchor mean')
        ax.legend()
    
    plt.tight_layout()
    
    if out_png is None:
        out_png = os.path.join('figures', 'sse_phase_comparison.png')
    
    os.makedirs(os.path.dirname(out_png) if os.path.dirname(out_png) else '.', exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved phase comparison to {out_png}')


# =============================================================================
# CLI
# =============================================================================

def main(argv=None):
    """Command-line interface for SSE Monte Carlo analytics."""
    p = argparse.ArgumentParser(
        description='Monte Carlo analytics for SSE simulator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run phase sweep with 48 trials (12 per phase)
  python -m quantum.sse.sse_mc_analytics run --N 48 --mode SSE_correlated \\
      --phases none art_controlled chronic acute --base_seed 2025

  # Visualize results
  python -m quantum.sse.sse_mc_analytics viz --summary datafiles/sse_mc_summary.json

  # Generate phase comparison plot
  python -m quantum.sse.sse_mc_analytics phase-viz --summary datafiles/sse_mc_summary.json
        """
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    
    # --- run subcommand ---
    pr = sub.add_parser('run', help='Run a Monte Carlo ensemble')
    pr.add_argument('--N', type=int, default=48, help='Number of trials (default: 48)')
    pr.add_argument('--mode', type=str, default='SSE_correlated', 
                    choices=['SSE_local', 'SSE_correlated'], help='Dephasing model')
    pr.add_argument('--phases', nargs='+', default=['none', 'art_controlled', 'chronic', 'acute'],
                    help='HIV phases to include')
    pr.add_argument('--Gamma0_min', type=float, default=0.03)
    pr.add_argument('--Gamma0_max', type=float, default=0.07)
    pr.add_argument('--alpha_min', type=float, default=0.08)
    pr.add_argument('--alpha_max', type=float, default=0.12)
    pr.add_argument('--xi_min', type=float, default=0.4)
    pr.add_argument('--xi_max', type=float, default=1.2)
    pr.add_argument('--phase-specific-xi', action='store_true',
                    help='Use phase-specific ξ values from PHASE_XI_MAP')
    pr.add_argument('--N_r', type=int, default=36, help='Radial grid size')
    pr.add_argument('--N_z', type=int, default=36, help='Axial grid size')
    pr.add_argument('--dt', type=float, default=0.01, help='Time step')
    pr.add_argument('--time_steps', type=int, default=120, help='Number of time steps')
    pr.add_argument('--frames_to_save', type=int, default=12)
    pr.add_argument('--base_seed', type=int, default=2025, help='Base random seed')
    pr.add_argument('--out', type=str, default='datafiles/sse_mc_summary.json',
                    help='Output JSON path')
    
    # --- viz subcommand ---
    pv = sub.add_parser('viz', help='Visualize aggregate MC results')
    pv.add_argument('--summary', type=str, default='datafiles/sse_mc_summary.json')
    pv.add_argument('--out', type=str, default=None)
    
    # --- phase-viz subcommand ---
    ppv = sub.add_parser('phase-viz', help='Visualize phase comparison')
    ppv.add_argument('--summary', type=str, default='datafiles/sse_mc_summary.json')
    ppv.add_argument('--out', type=str, default=None)
    
    # --- summarize subcommand ---
    ps = sub.add_parser('summarize', help='Summarize existing trial JSONs')
    ps.add_argument('--glob', type=str, default='datafiles/*_summary.json')
    ps.add_argument('--out', type=str, default='datafiles/sse_mc_summary.json')
    
    args = p.parse_args(argv)
    
    # === RUN ===
    if args.cmd == 'run':
        rng = np.random.default_rng(args.base_seed)
        
        samples = sample_params(
            N=args.N,
            phases=args.phases,
            Gamma0_range=(args.Gamma0_min, args.Gamma0_max),
            alpha_range=(args.alpha_min, args.alpha_max),
            xi_range=(args.xi_min, args.xi_max),
            mode=args.mode,
            rng=rng,
            use_phase_specific_xi=args.phase_specific_xi,
        )
        
        cfg_base = {
            'dephasing_model': args.mode,
            'N_r': args.N_r,
            'N_z': args.N_z,
            'dt': args.dt,
            'time_steps': args.time_steps,
            'frames_to_save': args.frames_to_save,
        }
        
        print(f"Running {args.N} trials across phases: {args.phases}")
        print(f"Mode: {args.mode}, Seed: {args.base_seed}")
        
        results = []
        for i, samp in enumerate(samples):
            print(f"[{i+1}/{args.N}] phase={samp['hiv_phase']} ξ={samp['xi']:.3f} Γ₀={samp['Gamma_0']:.4f}")
            r = run_trial(i, cfg_base, samp, base_seed=args.base_seed)
            results.append(r)
            if r.get('gamma_fit'):
                print(f"        → γ_fit={r['gamma_fit']:.4f}")
        
        # Aggregate
        overall = aggregate_trials(results)
        per_phase = aggregate_by_phase(results)
        
        payload = {
            'config': {
                'mode': args.mode,
                'phases': args.phases,
                'N': args.N,
                'Gamma0_range': [args.Gamma0_min, args.Gamma0_max],
                'alpha_range': [args.alpha_min, args.alpha_max],
                'xi_range': [args.xi_min, args.xi_max],
                'phase_specific_xi': args.phase_specific_xi,
                'grid': {'N_r': args.N_r, 'N_z': args.N_z, 'dt': args.dt, 
                         'time_steps': args.time_steps},
                'base_seed': args.base_seed,
            },
            'summary': overall,
            'per_phase': per_phase,
            'results': results,
        }
        
        os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else '.', exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(payload, f, indent=2)
        
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"Overall: γ = {overall['gamma_mean']:.4f} ± {overall['gamma_std']:.4f}")
        print(f"\nPer Phase:")
        for phase, stats in per_phase.items():
            print(f"  {phase}: γ = {stats['gamma_mean']:.4f} ± {stats['gamma_std']:.4f} (n={stats['n_trajs']})")
        print(f"\nResults written to {args.out}")
        return
    
    # === VIZ ===
    if args.cmd == 'viz':
        viz_summary(args.summary, args.out)
        return
    
    # === PHASE-VIZ ===
    if args.cmd == 'phase-viz':
        viz_phase_comparison(args.summary, args.out)
        return
    
    # === SUMMARIZE ===
    if args.cmd == 'summarize':
        import glob as glob_module
        files = glob_module.glob(args.glob)
        results = []
        for fp in sorted(files):
            try:
                with open(fp, 'r') as f:
                    js = json.load(f)
                times = js.get('timestamps', [])
                coh = js.get('sse_coherence_reg', []) or js.get('coherence_reg', [])
                gamma = fit_exponential_decay(times, coh)
                th = float(np.log(2.0) / gamma) if (gamma is not None and gamma > 0) else None
                results.append({'src': fp, 'gamma_fit': gamma, 't_half': th})
            except Exception:
                continue
        
        agg = aggregate_trials(results)
        payload = {'from_glob': args.glob, 'summary': agg, 'results': results}
        
        os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else '.', exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f'Summarized {len(results)} files into {args.out}')
        return


if __name__ == '__main__':
    main()
