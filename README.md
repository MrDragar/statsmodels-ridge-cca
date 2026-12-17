# Ridge CCA for statsmodels (Team05, HDDA course project)

The estimator lives in the statsmodels fork
[davidkhachikov/statsmodels](https://github.com/davidkhachikov/statsmodels),
branch `ridge-cancorr`: `CanCorr` gains two trace-relative ridge penalties,
`transform`, and `select_cancorr_penalty` for K-fold penalty selection. This
repository holds the benchmark and comparison code; the editable fork install
is the runtime dependency.

```python
from statsmodels.multivariate.api import CanCorr, select_cancorr_penalty

selection = select_cancorr_penalty(
    y_train, x_train,
    [(a, b) for a in (0.01, 0.1, 1) for b in (0.01, 0.1, 1)],
    cv=5, standardize=True, rng=123,
)
x_scores, y_scores = selection.model.transform(x_test, y_test)
```

A penalty pair is `(alpha_x, alpha_y)`. The absolute penalty for each view is
`lambda = alpha * trace(S) / n_features`, where `S` is estimated after train
preprocessing. Means, scales and penalty scales are learned inside each train
fold. `penalized_roots` are the values of the penalized objective; `cancorr`
holds Pearson correlations of the train scores, which differ under ridge.
Zero penalties with the usual defaults reproduce the classical `CanCorr`
calculation exactly.

## Experiment design

Compared methods: classical CanCorr, our ridge CanCorr with K-fold selection,
sklearn CCA, sklearn PLSCanonical, CCA-Zoo RidgeCCA, R `CCA::rcc`/`cc` and
`PMA::CCA` (a separate sparse CCA problem). The numerical ridge reference is
R `CCA::rcc` on identically preprocessed data at identical penalties.

Ridge implementations receive the same folds and 25 penalty pairs from
`{.001, .01, .1, 1, 10}`. R selects a pair independently with an exact grid
scorer reusing fold SVDs. The criterion everywhere is the mean signed
validation correlation of the **first component** over five inner folds; the
selected model is then refit on the full train. CanCorr ridge at fixed `(1, 1)`
serves as a no-selection control. All settings are fixed choices recorded in [settings.json](benchmarks/settings.json).

### Synthetic data

Proposal dimensions: `(n, p, q) = (500, 20, 20), (50, 100, 100), (200, 500, 200)`.
For each dimension: no signal, one true correlation .8, two correlations
(.8, .5); five independent repetitions each. A Gaussian latent-factor model
(five directions per block, factor variance 9, independent noise variance 1)
yields observed canonical correlations exactly equal to the specified rho.
Quality of projections is evaluated exactly against the known population
covariance blocks, never seen by penalty selection.

### Real data

- **Nutrimouse**: 40 subjects, 120 gene and 21 lipid features; external
  5-fold evaluation with a fresh 5-fold selection inside each train.
- **TCGA breast, mRNA/miRNA**: 200 and 184 features, published
  150 train / 70 test split. Nested 5-fold selection runs on the 150 train
  only; the final model is evaluated once on the untouched 70 test subjects.

## Results

First population/test correlation, mean ± sample std (ddof=1) over five
independent synthetic sets or external folds.

Synthetic, one true correlation .8:

| n, p, q | CanCorr ridge + selection | sklearn CCA | CanCorr ridge (1,1) |
|---|---|---|---|
| 500, 20, 20 | .7871 ± .0025 | .7817 ± .0027 | .7864 ± .0037 |
| 50, 100, 100 | .6307 ± .0899 | .1064 ± .0993 | .6395 ± .0789 |
| 200, 500, 200 | .7365 ± .0101 | .0187 ± .0184 | .7201 ± .0112 |

With two correlations (.8, .5) the ridge selection gives
(.6195 ± .1130, .3156 ± .1497) at (50, 100, 100) and
(.7197 ± .0493, .4132 ± .0602) at (200, 500, 200).

Real data, first test correlation:

| Data | CanCorr ridge + selection | sklearn CCA | CanCorr ridge (1,1) |
|---|---|---|---|
| Nutrimouse | .9468 ± .0416 | .6314 ± .2416 | .9074 ± .0262 |
| TCGA (nested CV on train=150) | .9138 ± .0667 | .2402 ± .1325 | .9141 ± .0753 |

On the published TCGA test=70 the selected penalties were `(1, 1)`; the three
test correlations are .9503, .6811, .8812 (sklearn CCA: .2476, −.1055, .1653).
This is a single test sample, so no std is reported. The external advantage
of selection over the fixed `(1, 1)` control is not established on TCGA.

Correctness against R passed in 57/57 cases (max relative error 3.8e-13 for
roots, 1.2e-13 for correlations); the independent R selection chose the same
penalty pair in 57/57 cases, and zero penalties reproduced the classical
CanCorr exactly in all 15 applicable cases.

## Output files

After `benchmarks.run_experiments`, `reports/implementation/` contains:

- `benchmark_tables.md` — full method and correctness tables;
- `synthetic_summary.csv`, `synthetic_runs.csv`, `real_summary.csv`,
  `real_runs.csv`, `real_holdout.csv` — per-run and aggregated results;
- `penalty_grid.csv`, `penalty_choices.csv`, `penalty_selection_summary.csv`
  — selection details and CV − fixed differences;
- `correctness.csv`, `runtime.csv`, `results.json` — R comparison,
  timings, seeds, versions and source hashes;
- `synthetic_correlations.png`, `penalty_frequencies_synthetic.png`,
  `real_correlations.png`, `penalty_cv_real.png`.

## Reproduction

Requires Python 3.13, R with the CCA 1.2.2 package, and C/C++/Fortran
compilers. From the repository root:

```bash
git clone https://github.com/davidkhachikov/statsmodels.git statsmodels
git -C statsmodels checkout ridge-cancorr
uv --native-tls venv --python 3.13 .venv
uv --native-tls pip sync --python .venv/bin/python requirements.lock
uv --native-tls pip install --python .venv/bin/python --no-build-isolation \
    --no-deps -e ./statsmodels --config-settings=compile-args=-j2
Rscript -e 'dir.create(".r-library", showWarnings=FALSE); install.packages(c("CCA", "PMA", "jsonlite"), lib=normalizePath(".r-library"), repos="https://cloud.r-project.org")'
Rscript r/export_nutrimouse.R
curl -sSL -o data/raw/breast.TCGA.rda https://raw.githubusercontent.com/mixOmicsTeam/mixOmics/54ada5c074a34a3466d2f30c54c54e43753170d3/data/breast.TCGA.rda

MPLCONFIGDIR=/tmp/hdda-matplotlib OPENBLAS_NUM_THREADS=1 .venv/bin/python -m benchmarks.run_experiments
MPLCONFIGDIR=/tmp/hdda-matplotlib OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/ruff check benchmarks tests
```

The fork checkout location defaults to `../statsmodels`; set
`STATSMODELS_CHECKOUT` to override. `--resume` continues a compatible
checkpoint; `--verify-correctness-only` rechecks saved selected fits against R.
Python dependencies are pinned in `requirements.lock`; R and Python versions
used are recorded in the results. Reproducibility holds within the pinned
environment; bitwise equality across BLAS/library versions is not expected.
Code, tests, configuration, dependencies and this documentation
are tracked in Git; `reports/`, `data/raw/`, caches and environments are
ignored. Data sources and limitations are described in [data/README.md](data/README.md).
