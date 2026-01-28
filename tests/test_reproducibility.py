"""
Test suite for seed reproducibility and determinism.

Run with: pytest tests/test_reproducibility.py -v
"""

import numpy as np
import pytest


class TestSeedReproducibility:
    """Verify that same seed produces identical results."""

    def test_numpy_seed_determinism(self):
        """Same seed should give identical random sequences."""
        np.random.seed(42)
        seq1 = np.random.normal(0, 1, 100)

        np.random.seed(42)
        seq2 = np.random.normal(0, 1, 100)

        np.testing.assert_array_equal(seq1, seq2)

    def test_rng_generator_determinism(self):
        """Modern RNG generator should be deterministic."""
        rng1 = np.random.default_rng(42)
        vals1 = rng1.normal(1.3, 0.1, 50)

        rng2 = np.random.default_rng(42)
        vals2 = rng2.normal(1.3, 0.1, 50)

        np.testing.assert_array_equal(vals1, vals2)

    def test_bootstrap_reproducibility(self):
        """Bootstrap CIs should be deterministic with fixed seed."""
        data = np.array([1.30, 1.31, 1.29, 1.32, 1.28, 1.33])

        def bootstrap_mean_ci(data, n_boot=1000, seed=42):
            rng = np.random.default_rng(seed)
            means = []
            for _ in range(n_boot):
                sample = rng.choice(data, size=len(data), replace=True)
                means.append(np.mean(sample))
            return np.percentile(means, [2.5, 97.5])

        ci1 = bootstrap_mean_ci(data, seed=42)
        ci2 = bootstrap_mean_ci(data, seed=42)

        np.testing.assert_array_almost_equal(ci1, ci2)

    def test_permutation_reproducibility(self):
        """Permutation test should be deterministic."""
        group1 = np.array([1.30, 1.31, 1.29])
        group2 = np.array([1.24, 1.25, 1.23])

        def permutation_p(g1, g2, n_perm=1000, seed=42):
            rng = np.random.default_rng(seed)
            obs_diff = np.mean(g1) - np.mean(g2)
            combined = np.concatenate([g1, g2])
            count = 0
            for _ in range(n_perm):
                rng.shuffle(combined)
                perm_diff = np.mean(combined[:len(g1)]) - np.mean(combined[len(g1):])
                if abs(perm_diff) >= abs(obs_diff):
                    count += 1
            return count / n_perm

        p1 = permutation_p(group1, group2, seed=42)
        p2 = permutation_p(group1, group2, seed=42)

        assert p1 == p2


class TestChaeAnchorValidation:
    """Validate Chae anchor regime methodology."""

    @pytest.fixture
    def phase_gammas(self):
        """Simulated gamma values from SSE phase sweep."""
        return {
            'none': np.array([1.30, 1.29, 1.31, 1.30]),
            'art_controlled': np.array([1.31, 1.30, 1.32, 1.31]),
            'chronic': np.array([1.31, 1.30, 1.31, 1.30]),
            'acute': np.array([1.24, 1.25, 1.23, 1.24]),
        }

    def test_anchor_phases_cluster(self, phase_gammas):
        """Anchor phases (none/ART/chronic) should not differ significantly."""
        from scipy import stats

        anchor_phases = ['none', 'art_controlled', 'chronic']
        groups = [phase_gammas[p] for p in anchor_phases]

        # Kruskal-Wallis: want p > 0.05 (no difference)
        stat, p = stats.kruskal(*groups)

        assert p > 0.05, f"Anchor phases should cluster (p={p:.4f})"

    def test_anomaly_differs_from_anchor(self, phase_gammas):
        """Acute should differ from pooled anchor."""
        from scipy import stats

        anchor_phases = ['none', 'art_controlled', 'chronic']
        anchor = np.concatenate([phase_gammas[p] for p in anchor_phases])
        acute = phase_gammas['acute']

        stat, p = stats.mannwhitneyu(anchor, acute, alternative='two-sided')

        # Should be significantly different
        assert p < 0.10, f"Acute should differ from anchor (p={p:.4f})"

    def test_acute_is_protected(self, phase_gammas):
        """Acute γ should be lower than anchor γ (protection)."""
        anchor_phases = ['none', 'art_controlled', 'chronic']
        anchor = np.concatenate([phase_gammas[p] for p in anchor_phases])
        acute = phase_gammas['acute']

        # Direction check
        assert np.mean(acute) < np.mean(anchor), \
            "Acute γ should be lower than anchor (protection)"


class TestEffectSizes:
    """Test effect size calculations."""

    def test_cohens_d_known_value(self):
        """Cohen's d should match expected for known data."""
        # Two groups with known d ≈ 1.0
        g1 = np.array([10, 11, 12, 13, 14])
        g2 = np.array([5, 6, 7, 8, 9])

        n1, n2 = len(g1), len(g2)
        var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
        pooled_sd = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
        d = (np.mean(g1) - np.mean(g2)) / pooled_sd

        # Exact d for these data
        expected_d = 5.0 / np.sqrt(2.5)  # ≈ 3.16
        assert abs(d - expected_d) < 0.01

    def test_cohens_d_direction(self):
        """Positive d means group1 > group2."""
        g1 = np.array([1.30, 1.31, 1.29])  # Higher
        g2 = np.array([1.24, 1.25, 1.23])  # Lower

        n1, n2 = len(g1), len(g2)
        var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
        pooled_sd = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
        d = (np.mean(g1) - np.mean(g2)) / pooled_sd

        assert d > 0, "d should be positive when g1 > g2"


class TestProbabilityMetrics:
    """Test Chae probability calculations."""

    def test_p_protected_bounds(self):
        """P(acute protected) should be in [0, 1]."""
        np.random.seed(42)
        anchor = np.random.normal(1.305, 0.077, 1000)
        acute = np.random.normal(1.244, 0.130, 1000)

        p = np.mean(acute < anchor)

        assert 0 <= p <= 1

    def test_p_protected_direction(self):
        """If acute mean < anchor mean, P(protected) should be > 0.5."""
        np.random.seed(42)
        anchor = np.random.normal(1.305, 0.077, 10000)
        acute = np.random.normal(1.244, 0.130, 10000)

        p = np.mean(acute < anchor)

        assert p > 0.5, f"P(protected)={p:.3f} should be > 0.5"

    def test_expected_p_protected_range(self):
        """P(protected) should be around 0.65-0.70 for our parameters."""
        np.random.seed(42)
        # Using actual SSE values
        anchor = np.random.normal(1.305, 0.077, 100000)
        acute = np.random.normal(1.244, 0.130, 100000)

        p = np.mean(acute < anchor)

        # Should be in expected range (before xi calibration)
        assert 0.60 < p < 0.75, f"P(protected)={p:.3f} outside expected range"


# Smoke test marker
pytestmark = pytest.mark.smoke
