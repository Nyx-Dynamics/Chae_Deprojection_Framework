#!/usr/bin/env python3
"""
HIV Noise Decorrelation Project Setup
=====================================

Run this script to create the full project structure:
    python setup_project.py /path/to/HIV_Noise_Decorrelation

Or for default location:
    python setup_project.py
"""

import os
import sys
import shutil
from pathlib import Path


def create_project_structure(base_path: str):
    """Create all project directories and placeholder files."""
    
    base = Path(base_path)
    
    # Directory structure
    dirs = [
        "src/core",
        "src/analysis", 
        "src/viz",
        "tests",
        "configs",
        "data/raw",
        "data/processed",
        "data/results",
        "figures",
        "notebooks",
    ]
    
    for d in dirs:
        (base / d).mkdir(parents=True, exist_ok=True)
        print(f"Created: {base / d}")
    
    # Create __init__.py files
    init_dirs = ["src", "src/core", "src/analysis", "src/viz", "tests"]
    for d in init_dirs:
        init_file = base / d / "__init__.py"
        init_file.touch()
        print(f"Created: {init_file}")
    
    # Create placeholder configs
    configs = {
        "configs/base_config.yaml": """# Base configuration for HIV Noise Decorrelation
mc:
  N: 48
  base_seed: 42
  mode: SSE_correlated

phases:
  - none
  - art_controlled  
  - chronic
  - acute

parameters:
  Gamma0_range: [0.03, 0.07]
  alpha_range: [0.08, 0.12]
  
grid:
  N_r: 36
  N_z: 36
  dt: 0.01
  time_steps: 120
""",
        "configs/manuscript_config.yaml": """# Manuscript ξ values (nm)
phase_xi_map:
  none: 0.790
  art_controlled: 0.790
  chronic: 0.790
  acute: 0.425

# Published results to match
expected:
  xi_ratio: 1.86
  beta_xi: 2.33
  P_acute_protected: 0.999
""",
        "configs/sensitivity_config.yaml": """# Sensitivity analysis ranges
xi_sweep:
  acute: [0.35, 0.50, 0.05]  # min, max, step
  chronic: [0.70, 0.90, 0.05]

gamma0_sweep: [0.02, 0.10, 0.01]
alpha_sweep: [0.05, 0.15, 0.01]

n_trials_per_config: 20
"""
    }
    
    for path, content in configs.items():
        file_path = base / path
        file_path.write_text(content)
        print(f"Created: {file_path}")
    
    # Create README
    readme = base / "README.md"
    readme.write_text("""# HIV Noise Decorrelation Analysis

Chae-style Monte Carlo deprojection framework for HIV neuroprotection research.

## Quick Start

```bash
# Setup
make setup

# Run tests
make test

# Full pipeline
make all
```

## Project Structure

- `src/core/` - Core simulation and Chae framework
- `src/analysis/` - Statistical analysis modules
- `src/viz/` - Visualization
- `tests/` - Reproducibility test suite
- `configs/` - YAML configuration files
- `data/` - Raw inputs, processed data, results
- `figures/` - Generated plots

## Key Files

- `Makefile` - Automation targets
- `requirements.txt` - Python dependencies
- `REPRODUCIBILITY.md` - Seed and versioning info

## Statistical Analyses

1. **Frequentist**: Welch's t-test, Mann-Whitney U, permutation test
2. **Bayesian**: BEST model, hierarchical partial pooling
3. **Bootstrap**: BCa confidence intervals, scaling exponent

## Citation

If you use this code, please cite the manuscript.
""")
    print(f"Created: {readme}")
    
    # Create REPRODUCIBILITY.md
    repro = base / "REPRODUCIBILITY.md"
    repro.write_text("""# Reproducibility Documentation

## Random Seeds

All stochastic operations use explicit seeds:

| Component | Seed | Notes |
|-----------|------|-------|
| MC ensemble | 42 | Base seed, trials use base_seed + idx |
| Bootstrap | 42 | Fixed for CI reproducibility |
| Permutation tests | 42 | 10,000 permutations |

## Version Pinning

See `requirements.txt` for exact package versions.

Critical dependencies:
- numpy >= 1.24.0
- scipy >= 1.10.0
- pymc >= 5.10.0 (optional)

## Verification

Run the reproducibility test suite:

```bash
make test-seed
```

This verifies:
1. Same seed → identical random sequences
2. Bootstrap CIs are deterministic
3. MC configs preserve seed metadata

## Data Provenance

Raw data should be placed in `data/raw/` with checksums:

```bash
sha256sum data/raw/*.json > data/raw/CHECKSUMS.txt
```
""")
    print(f"Created: {repro}")
    
    print(f"\n✓ Project structure created at: {base}")
    print("\nNext steps:")
    print("  1. Copy source files to src/")
    print("  2. Run: pip install -r requirements.txt")
    print("  3. Run: make test")
    print("  4. Run: make all")


def main():
    if len(sys.argv) > 1:
        base_path = sys.argv[1]
    else:
        base_path = os.path.expanduser("~/PycharmProjects/HIV_Noise_Decorrelation")
    
    print(f"Creating project at: {base_path}")
    
    if os.path.exists(base_path):
        response = input(f"Directory exists. Overwrite? [y/N] ")
        if response.lower() != 'y':
            print("Aborted.")
            return
    
    create_project_structure(base_path)


if __name__ == "__main__":
    main()
