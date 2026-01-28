# HIV Noise Decorrelation - Reproducibility Makefile
# ===================================================
# Usage: make <target>

.PHONY: all setup test run-mc run-chae analyze figures clean help

PYTHON := python
SEED := 42
N_TRIALS := 48
N_BOOTSTRAP := 2000

# ============ SETUP ============
all: setup test run-mc analyze figures

setup:
	@echo "Creating project directories..."
	mkdir -p src/core src/analysis src/viz
	mkdir -p tests configs data/raw data/processed data/results
	mkdir -p figures notebooks
	$(PYTHON) -m pip install -r requirements.txt

# ============ TESTS ============
test:
	@echo "Running reproducibility tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short

test-seed:
	@echo "Verifying seed reproducibility..."
	$(PYTHON) -m pytest tests/test_reproducibility.py -v

test-anchor:
	@echo "Validating Chae anchor regime..."
	$(PYTHON) -m pytest tests/test_chae_anchor.py -v

# ============ MONTE CARLO ============
run-mc:
	@echo "Running Monte Carlo ensemble (N=$(N_TRIALS), seed=$(SEED))..."
	$(PYTHON) -m src.core.sse_mc_analytics run \
		--N $(N_TRIALS) \
		--mode SSE_correlated \
		--phases none art_controlled chronic acute \
		--base_seed $(SEED) \
		--out data/results/sse_mc_summary.json

run-mc-large:
	@echo "Running large MC ensemble (N=200)..."
	$(PYTHON) -m src.core.sse_mc_analytics run \
		--N 200 \
		--mode SSE_correlated \
		--base_seed $(SEED) \
		--out data/results/sse_mc_large_summary.json

# ============ CHAE ANALYSIS ============
run-chae:
	@echo "Running Chae deprojection analysis..."
	$(PYTHON) -m src.core.chae_deprojection \
		--input data/results/sse_mc_summary.json \
		--out data/results/chae_analysis.json

# ============ STATISTICAL ANALYSIS ============
analyze: analyze-freq analyze-bayes analyze-bootstrap

analyze-freq:
	@echo "Running frequentist tests..."
	$(PYTHON) -m src.analysis.frequentist_tests \
		--input data/results/sse_mc_summary.json \
		--out data/results/frequentist_results.json

analyze-bayes:
	@echo "Running Bayesian inference..."
	$(PYTHON) -m src.analysis.bayesian_inference \
		--input data/results/sse_mc_summary.json \
		--out data/results/bayesian_results.json

analyze-bootstrap:
	@echo "Running bootstrap CI (n=$(N_BOOTSTRAP))..."
	$(PYTHON) -m src.analysis.bootstrap_ci \
		--input data/results/sse_mc_summary.json \
		--n_boot $(N_BOOTSTRAP) \
		--out data/results/bootstrap_results.json

# ============ FIGURES ============
figures:
	@echo "Generating figures..."
	$(PYTHON) -m src.viz.phase_comparison \
		--input data/results/sse_mc_summary.json \
		--out figures/phase_gamma_distributions.png
	$(PYTHON) -m src.viz.chae_diagnostic \
		--input data/results/chae_analysis.json \
		--out figures/chae_anchor_anomaly.png
	$(PYTHON) -m src.viz.forest_plots \
		--input data/results/bootstrap_results.json \
		--out figures/effect_size_forest.png

# ============ CLEAN ============
clean:
	rm -rf data/results/*.json
	rm -rf figures/*.png
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache

clean-all: clean
	rm -rf data/processed/*

# ============ HELP ============
help:
	@echo "HIV Noise Decorrelation Analysis Pipeline"
	@echo ""
	@echo "Targets:"
	@echo "  setup          Install dependencies, create directories"
	@echo "  test           Run all tests"
	@echo "  test-seed      Verify seed reproducibility"
	@echo "  test-anchor    Validate Chae anchor regime"
	@echo "  run-mc         Run Monte Carlo (N=48)"
	@echo "  run-mc-large   Run large Monte Carlo (N=200)"
	@echo "  run-chae       Run Chae deprojection"
	@echo "  analyze        Run all statistical analyses"
	@echo "  analyze-freq   Frequentist tests only"
	@echo "  analyze-bayes  Bayesian inference only"
	@echo "  figures        Generate all figures"
	@echo "  clean          Remove results and caches"
	@echo ""
	@echo "Full pipeline: make all"
