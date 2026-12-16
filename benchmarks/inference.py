"""Calibrate canonical rank inference; run with python -m benchmarks.inference."""

import os

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
import sklearn
from scipy.stats import beta, binomtest
from statsmodels.multivariate.cancorr import CanCorr, select_cancorr_penalty

from benchmarks.synthetic import make_cca_data

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'benchmarks/inference.json'
DEFAULT_OUTPUT = ROOT / 'reports/inference'
ALPHA = .05


def binomial_interval(successes, trials, confidence=.95):
    """Two-sided Clopper-Pearson interval, including boundary counts."""
    tail = (1 - confidence) / 2
    lo = 0. if successes == 0 else beta.ppf(tail, successes, trials - successes + 1)
    hi = 1. if successes == trials else beta.ppf(1 - tail, successes + 1, trials - successes)
    return float(lo), float(hi)


def _seed(seed, *coordinates):
    return int(np.random.SeedSequence([seed, *coordinates]).generate_state(1)[0])


def _tests(model, config, seed, **kwargs):
    arguments = dict(n_components=config['n_components'],
                     n_resamples=config['n_resamples'], **kwargs)
    results = {
        'permutation': model.permutation_test(**arguments, rng=_seed(seed, 1)),
    }
    if kwargs:
        u, v = model.transform(kwargs['exog'], kwargs['endog'])
        d = config['n_components']
        ordinary = CanCorr(v[:, :d], u[:, :d])
    else:
        ordinary = model
    # F approximation applies to ordinary CCA in the frozen projections.
    table = ordinary.corr_test().stats.iloc[:config['n_components']]
    raw = np.asarray(table['Pr > F'], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError('Wilks F approximation produced nonfinite p-values')
    results['wilks_f'] = SimpleNamespace(cancorr=ordinary.cancorr[:len(raw)],
                                         pvalues_raw=raw,
                                         pvalues=np.maximum.accumulate(raw))
    return results


def population_roots(data, a, b):
    """Exact canonical correlations in fixed projected population spaces."""
    lx = np.linalg.cholesky(a.T @ data.cov_xx @ a)
    ly = np.linalg.cholesky(b.T @ data.cov_yy @ b)
    cross = np.linalg.solve(lx, a.T @ data.cov_xy @ b)
    whitened = np.linalg.solve(ly, cross.T).T
    return np.clip(np.linalg.svd(whitened, compute_uv=False), 0, 1)


def stress_sample(config, case_index, repetition):
    """Reconstruct the original stress sample without changing its RNG path."""
    seed = _seed(config['seed'], 1, 0, case_index, repetition)
    spec = config['stress_cases'][case_index]
    n, d, rho = spec['n'], config['n_components'], spec['correlations']
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    y[:, :len(rho)] = (x[:, :len(rho)] * rho
                       + y[:, :len(rho)] * np.sqrt(1 - np.asarray(rho) ** 2))
    return seed, x, y


def _run_job(job):
    config, base, dimension_index, case_index, repetition, stress = job
    seed = _seed(config['seed'], int(stress), dimension_index, case_index, repetition)
    if stress:
        spec = config['stress_cases'][case_index]
        n, p, q = spec['n'], config['n_components'], config['n_components']
        rho = spec['correlations']
        seed, x, y = stress_sample(config, case_index, repetition)
        fitted = {'ordinary_cca': (CanCorr(y, x), {}, None, [], n, 0,
                                   np.r_[rho, np.zeros(p - len(rho))])}
        case = 'strong_previous_links'
    else:
        from benchmarks.methods import fit_python

        n, p, q = (base['dimensions'][dimension_index][name] for name in ('n', 'p', 'q'))
        case, rho = list(config['cases'].items())[case_index]
        data = make_cca_data(n, p, q, rho, rng=seed, **base['synthetic_models'][0])
        train_n = int(n * config['train_fraction'])
        order = np.random.default_rng(_seed(seed, 3)).permutation(n)
        train, inference = order[:train_n], order[train_n:]
        assert not np.intersect1d(train, inference).size
        x, y, xt, yt = data.x[train], data.y[train], data.x[inference], data.y[inference]
        grid = [(a, b) for a in base['penalty_values'] for b in base['penalty_values']]
        selection = select_cancorr_penalty(y, x, grid, cv=base['cv'],
                                           standardize=base['standardize'], rng=_seed(seed, 4))
        d = config['n_components']
        fitted = {'ridge_cv': (selection.model, {'exog': xt, 'endog': yt},
                               selection.penalty, [], len(xt), train_n,
                               population_roots(data, selection.model.x_cancoef[:, :d],
                                                selection.model.y_cancoef[:, :d]))}
        fixed = CanCorr(y, x, penalty=base['fixed_penalty'], standardize=base['standardize'])
        fitted['ridge_fixed'] = (fixed, {'exog': xt, 'endog': yt},
                                 fixed.penalty, [], len(xt), train_n,
                                 population_roots(data, fixed.x_cancoef[:, :d],
                                                  fixed.y_cancoef[:, :d]))
        projection = fit_python('sklearn_cca', x, y, config['n_components'])
        u, v = projection.transform(xt, yt)
        fitted['sklearn_cca'] = (CanCorr(v, u), {}, None, projection.notes,
                                  len(xt), train_n,
                                  population_roots(data, projection.x_coef, projection.y_coef))
        if d > data.x_population_basis.shape[1]:
            raise ValueError('Oracle component count exceeds the known population basis')
        a, b = data.x_population_basis[:, :d], data.y_population_basis[:, :d]
        known_roots = population_roots(data, a, b)
        for estimator, ox, oy in [('oracle_half', xt, yt),
                                  ('oracle_full', data.x, data.y)]:
            fitted[estimator] = (CanCorr(oy @ b, ox @ a), {}, None, [],
                                 len(ox), 0, known_roots)
    records = []
    for estimator, (model, test_data, penalty, warnings, inference_n,
                    fit_train_n, population) in fitted.items():
        for test, result in _tests(model, config, seed, **test_data).items():
            for k, (correlation, raw, adjusted) in enumerate(zip(
                    result.cancorr, result.pvalues_raw, result.pvalues), 1):
                records.append({
                    'suite': 'stress' if stress else 'proposal_dimensions', 'case': case,
                    'n': n, 'p': p, 'q': q, 'train_n': fit_train_n, 'inference_n': inference_n,
                    'population_rank': len(rho), 'rho_1': rho[0] if rho else 0.,
                    'rho_2': rho[1] if len(rho) > 1 else 0., 'repetition': repetition,
                    'seed': seed, 'estimator': estimator, 'test': test, 'component': k,
                    'true_null': k > len(rho), 'correlation': float(correlation),
                    'population_projected_correlation': float(population[k - 1]),
                    'pvalue_raw': float(raw), 'pvalue': float(adjusted),
                    'reject': bool(adjusted <= ALPHA),
                    'alpha_x': penalty[0] if penalty else None,
                    'alpha_y': penalty[1] if penalty else None,
                    'fit_warnings': '; '.join(warnings),
                })
    return {'id': [int(stress), dimension_index, case_index, repetition], 'records': records}


def _write_csv(path, records):
    if not records:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(records):
    """Root-specific error/power and probability of any false rejection."""
    keys = ('suite', 'case', 'n', 'p', 'q', 'train_n', 'inference_n',
            'population_rank', 'rho_1', 'rho_2', 'estimator', 'test')
    grouped, family = defaultdict(list), defaultdict(list)
    for row in records:
        key = tuple(row[name] for name in keys)
        grouped[key + (row['component'],)].append(row)
        family[key + (row['repetition'],)].append(row)
    summary = []
    for key, rows in grouped.items():
        item = dict(zip(keys, key[:-1]))
        item.update(component=key[-1], metric='type_i_error' if rows[0]['true_null'] else 'power')
        _add_rate(item, [row['reject'] for row in rows])
        if item['metric'] == 'power':
            item['inflation_pvalue'] = None
        correlations = [row['correlation'] for row in rows]
        item.update(correlation_mean=float(np.mean(correlations)),
                    correlation_std=float(np.std(correlations, ddof=1)) if len(rows) > 1 else None)
        population = [r['population_projected_correlation'] for r in rows
                      if 'population_projected_correlation' in r]
        item.update(population_correlation_mean=float(np.mean(population)) if population else None,
                    population_correlation_std=float(np.std(population, ddof=1))
                    if len(population) > 1 else None)
        summary.append(item)
    family_grouped = defaultdict(list)
    for key, rows in family.items():
        false_rejections = [row['reject'] for row in rows if row['true_null']]
        if false_rejections:
            family_grouped[key[:-1]].append(any(false_rejections))
    fwer = []
    for key, flags in family_grouped.items():
        item = dict(zip(keys, key))
        _add_rate(item, flags)
        fwer.append(item)
    null_rows = [row for row in summary if row['metric'] == 'type_i_error'] + fwer
    order = np.argsort([row['inflation_pvalue'] for row in null_rows])
    adjusted = 0.
    for position, index in enumerate(order):
        row = null_rows[index]
        adjusted = max(adjusted, min(1., (len(order) - position) * row['inflation_pvalue']))
        row['inflation_pvalue_holm'] = adjusted
        row['inflation_detected_holm'] = adjusted <= .05
    for row in summary:
        row.setdefault('inflation_pvalue_holm', None)
        row.setdefault('inflation_detected_holm', None)
    return summary, fwer


def _add_rate(item, flags):
    count, trials = int(sum(flags)), len(flags)
    rate = count / trials
    lo, hi = binomial_interval(count, trials)
    item.update(rejections=count, repetitions=trials, rejection_rate=rate,
                mc_se=float(np.sqrt(rate * (1 - rate) / trials)),
                ci_95_low=lo, ci_95_high=hi,
                inflation_pvalue=float(binomtest(count, trials, ALPHA, alternative='greater').pvalue))


def paired_controls(records):
    """Paired descriptive contrasts; no additional hypothesis tests are added."""
    keys = ('suite', 'case', 'n', 'p', 'q', 'population_rank', 'rho_1', 'rho_2',
            'component', 'test')
    grouped = defaultdict(dict)
    for row in records:
        if row['suite'] == 'proposal_dimensions':
            key = tuple(row[name] for name in keys)
            grouped[key][(row['estimator'], row['repetition'])] = row
    pairs = [('ridge_cv', 'ridge_fixed'), ('oracle_half', 'ridge_cv'),
             ('oracle_full', 'oracle_half')]
    result = []
    for key, rows in grouped.items():
        for a, b in pairs:
            repetitions = sorted({rep for est, rep in rows if est == a}
                                 & {rep for est, rep in rows if est == b})
            if not repetitions:
                continue
            ra, rb = [rows[a, rep] for rep in repetitions], [rows[b, rep] for rep in repetitions]
            delta = np.asarray([int(x['reject']) - int(y['reject'])
                                for x, y in zip(ra, rb, strict=True)])
            population = [x['population_projected_correlation'] - y['population_projected_correlation']
                          for x, y in zip(ra, rb, strict=True)]
            item = dict(zip(keys, key))
            item.update(comparison=f'{a} - {b}',
                        metric='type_i_error' if ra[0]['true_null'] else 'power',
                        repetitions=len(delta), rejection_difference_mean=float(delta.mean()),
                        rejection_difference_std=float(delta.std(ddof=1)) if len(delta) > 1 else None,
                        a_only_rejections=int(np.sum(delta == 1)),
                        b_only_rejections=int(np.sum(delta == -1)),
                        population_correlation_difference_mean=float(np.mean(population)),
                        population_correlation_difference_std=float(np.std(population, ddof=1))
                        if len(population) > 1 else None)
            result.append(item)
    return result


def plot_results(summary, fwer, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    dimensions = sorted({(r['n'], r['p'], r['q']) for r in summary if r['suite'] != 'stress'})
    estimators = {
        'ridge_cv': ('Ridge CV', 'tab:blue', '-'),
        'ridge_fixed': ('Ridge (1,1)', 'tab:purple', '-'),
        'sklearn_cca': ('CCA sklearn', 'tab:orange', '-'),
        'oracle_half': ('Known directions, half n', 'tab:green', '--'),
        'oracle_full': ('Known directions, full n', 'black', ':'),
    }
    methods = {
        'permutation': ('Permutation', 'tab:blue', '-'),
        'wilks_f': ("Wilks F, ordinary projected CCA", 'tab:red', ':'),
    }

    def power_figure(compare_tests):
        fig, axes = plt.subplots(2, len(dimensions),
                                 figsize=(4 * len(dimensions), 5.8), squeeze=False)
        variants = methods if compare_tests else estimators
        for column, dims in enumerate(dimensions):
            for component in (1, 2):
                ax = axes[component - 1, column]
                for name, (label, color, style) in variants.items():
                    estimator = 'ridge_cv' if compare_tests else name
                    test = name if compare_tests else 'permutation'
                    rows = [r for r in summary if (r['n'], r['p'], r['q']) == dims
                            and r['suite'] != 'stress' and r['component'] == component
                            and r['estimator'] == estimator and r['test'] == test
                            and r['population_rank'] == component]
                    rows.sort(key=lambda r: r[f'rho_{component}'])
                    means = np.array([r['rejection_rate'] for r in rows])
                    errors = [means - [r['ci_95_low'] for r in rows],
                              [r['ci_95_high'] for r in rows] - means]
                    ax.errorbar([r[f'rho_{component}'] for r in rows], means,
                                yerr=errors, color=color, linestyle=style,
                                marker='.', capsize=2, label=label)
                ax.set(title=f'n={dims[0]}, p={dims[1]}, q={dims[2]}; k={component}',
                       xlabel=f'Population rho_{component}', ylabel='Power (95% binomial CI)',
                       ylim=(-.02, 1.03))
                ax.grid(alpha=.2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8)
        fig.suptitle('Tests on ridge CV projections' if compare_tests
                     else 'Permutation test: fitted and known directions', fontsize=12)
        fig.tight_layout(rect=(0, .09, 1, .95))
        fig.savefig(output / ('test_comparison.png' if compare_tests else 'power.png'), dpi=150)
        plt.close(fig)

    power_figure(False)
    power_figure(True)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    stress = [r for r in fwer if r['suite'] == 'stress']
    sizes = sorted({r['n'] for r in stress})
    for offset, (method, (label, color, _)) in zip((-.1, .1), methods.items(), strict=True):
        rows = [next(r for r in stress if r['n'] == n and r['test'] == method) for n in sizes]
        means = np.array([r['rejection_rate'] for r in rows])
        errors = [means - [r['ci_95_low'] for r in rows],
                  [r['ci_95_high'] for r in rows] - means]
        ax.errorbar(np.arange(len(sizes)) + offset, means, yerr=errors,
                    fmt='o', color=color, capsize=3, label=label)
    ax.set_xticks(range(len(sizes)), [f'n={n}' for n in sizes])
    ax.axhline(.05, color='black', linestyle='--', linewidth=1)
    ax.set(ylabel='FWER (95% binomial CI)', title='Two strong previous links')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'type_i_stress.png', dpi=150)
    plt.close(fig)


def _metadata(config, base):
    from research.check_permcca import reference_info

    paths = ['benchmarks/inference.py', 'benchmarks/synthetic.py', 'benchmarks/methods.py',
             'statsmodels-checkout/statsmodels/multivariate/cancorr.py',
             'research/check_permcca.py', 'research/run_permcca_reference.m']
    return {'config': config, 'base_config': base, 'python': platform.python_version(),
                'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                'pandas': version('pandas'), 'matplotlib': version('matplotlib'),
                'threads': {name: os.environ[name] for name in
                            ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                'original_reference': reference_info(),
                'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    config = json.loads(args.config.read_text())
    base = json.loads((ROOT / 'benchmarks/proposal.json').read_text())
    metadata = _metadata(config, base)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / 'inference_results.json'
    results = []
    if args.resume and checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if previous['metadata'] != metadata:
            raise ValueError('Checkpoint configuration, sources or environment do not match')
        results = previous['results']
    from research.check_permcca import run_reference
    run_reference(config, args.output, workers=args.workers)
    completed = {tuple(result['id']) for result in results}
    jobs = []
    for dimension in range(len(base['dimensions'])):
        for case in range(len(config['cases'])):
            for repetition in range(config['repetitions']):
                if (0, dimension, case, repetition) not in completed:
                    jobs.append((config, base, dimension, case, repetition, False))
    for case in range(len(config['stress_cases'])):
        for repetition in range(config['stress_repetitions']):
            if (1, 0, case, repetition) not in completed:
                jobs.append((config, base, 0, case, repetition, True))

    def save():
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_text(json.dumps({'metadata': metadata, 'results': results}, separators=(',', ':')))
        temporary.replace(checkpoint)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(_run_job, jobs, chunksize=4):
            results.append(result)
            if len(results) % 100 == 0:
                if len(results) % 500 == 0:
                    save()
                print(f'{len(results)} / {len(completed) + len(jobs)} independent datasets', flush=True)
    save()
    records = [row for result in results for row in result['records']]
    summary, fwer = summarize(records)
    _write_csv(args.output / 'inference_runs.csv', records)
    _write_csv(args.output / 'inference_summary.csv', summary)
    _write_csv(args.output / 'inference_fwer.csv', fwer)
    _write_csv(args.output / 'inference_controls.csv', paired_controls(records))
    plot_results(summary, fwer, args.output)
    print(f'Saved results to {args.output}', flush=True)


if __name__ == '__main__':
    main()
