"""Separate permutation precision, sample size, false positives and power.

Run: python -m research.check_permutation_size
These are inference diagnostics in known Gaussian coordinates, not new
proposal datasets or a replacement for the ridge estimation benchmark.
"""

import os

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from statsmodels.multivariate.cancorr import (
    CanCorr,
    _permutation_cca_basis,
    _permutation_cca_distribution,
)

from benchmarks.inference import ROOT, _seed, binomial_interval

ALPHA = .05
CASES = [
    ('no_link', [], 1),
    ('one_link', [.8], 2),
    ('two_links', [.8, .5], 3),
    ('strong_previous', [.99999, .99999], 3),
    ('second_signal', [.8, .3], 2),
    ('third_signal', [.8, .5, .3], 3),
]


def prefix_pvalues(observed, null, count):
    """Use a nested prefix so changing B changes only permutation precision."""
    if not 1 <= count <= len(null):
        raise ValueError('Permutation count must fit the supplied reference')
    exceed = ((null[:count] >= observed)
              | np.isclose(null[:count], observed, rtol=1e-12, atol=1e-14))
    raw = (1 + np.sum(exceed, axis=0)) / (count + 1)
    return raw, np.maximum.accumulate(raw)


def exhaustive_pvalues(x, y):
    """Enumerate the complete row-permutation group, including identity once.

    Exact enumeration removes Monte Carlo error; it does not establish that
    the estimated canonical tails have the required permutation invariance.
    """
    if len(x) > 8:
        raise ValueError('Complete enumeration is restricted to at most eight rows')
    u, v, _ = _permutation_cca_basis(x, y)
    d = min(x.shape[1], y.shape[1])
    observed = _permutation_cca_distribution(u, v, [np.arange(len(x))], d)[0]
    null = _permutation_cca_distribution(u, v, itertools.permutations(range(len(x))), d)
    exceed = (null >= observed) | np.isclose(null, observed, rtol=1e-12, atol=1e-14)
    raw = np.mean(exceed, axis=0)
    return raw, np.maximum.accumulate(raw)


def _row(spec, repetition, seed, method, count, roots, raw, closed):
    k, rank = spec['target'] - 1, len(spec['rho'])
    return {
        'study': spec['study'], 'case': spec['case'], 'n': spec['n'],
        'population_rank': rank, 'rho_1': spec['rho'][0] if rank else 0.,
        'rho_2': spec['rho'][1] if rank > 1 else 0.,
        'rho_3': spec['rho'][2] if rank > 2 else 0.,
        'component': k + 1, 'true_null': k >= rank, 'method': method,
        'resamples': count, 'repetition': repetition, 'seed': seed,
        'correlation': float(roots[k]), 'pvalue_raw': float(raw[k]),
        'pvalue': float(closed[k]), 'reject': bool(closed[k] <= ALPHA),
        'false_rejection': bool(np.any(closed[rank:] <= ALPHA)) if rank < 3 else None,
        **{f'pvalue_{i + 1}': float(p) for i, p in enumerate(closed)},
    }


def run_case(job):
    """All comparisons in a repetition share the exact same observations."""
    spec, repetition, base_seed, counts, exact_repetitions = job
    namespace = 1 if spec['study'] == 'permutation_count' else 2
    seed = _seed(base_seed, namespace, 0, spec['case_index'], repetition)
    generator = np.random.default_rng(seed)
    x, y = generator.normal(size=(spec['n'], 3)), generator.normal(size=(spec['n'], 3))
    rho = np.asarray(spec['rho'])
    y[:, :len(rho)] = (x[:, :len(rho)] * rho
                       + y[:, :len(rho)] * np.sqrt(1 - rho ** 2))
    model = CanCorr(y, x)
    reference = model.permutation_test(n_resamples=max(counts), rng=_seed(seed, 1))
    rows = []
    for count in counts:
        raw, closed = prefix_pvalues(reference.statistic, reference.null_distribution, count)
        rows.append(_row(spec, repetition, seed, 'permutation', count,
                         model.cancorr, raw, closed))

    # Oracle control: remove known population coordinates, not estimated directions.
    count = min(counts, key=lambda value: abs(value - 499))
    tails = [CanCorr(y[:, k:], x[:, k:]).permutation_test(
        n_components=1, n_resamples=count, rng=_seed(seed, 1)) for k in range(3)]
    raw = np.array([tail.pvalues_raw[0] for tail in tails])
    roots = np.array([tail.cancorr[0] for tail in tails])
    rows.append(_row(spec, repetition, seed, 'oracle_tail_permutation', count,
                     roots, raw, np.maximum.accumulate(raw)))
    raw = np.asarray(model.corr_test().stats['Pr > F'], float)
    rows.append(_row(spec, repetition, seed, 'wilks_f', 0,
                     model.cancorr, raw, np.maximum.accumulate(raw)))
    if (spec['study'] == 'permutation_count' and spec['n'] == 8
            and repetition < exact_repetitions):
        raw, closed = exhaustive_pvalues(x, y)
        rows.append(_row(spec, repetition, seed, 'exhaustive_permutation', math.factorial(8),
                         model.cancorr, raw, closed))
    return rows


def _rate(flags, prefix=''):
    count, trials = int(sum(flags)), len(flags)
    rate = count / trials
    lo, hi = binomial_interval(count, trials)
    return {f'{prefix}rejections': count, f'{prefix}rate': rate,
            f'{prefix}ci_95_low': lo, f'{prefix}ci_95_high': hi,
            f'{prefix}mc_se': float(np.sqrt(rate * (1 - rate) / trials))}


def summarize(rows):
    keys = ('study', 'case', 'n', 'population_rank', 'rho_1', 'rho_2', 'rho_3',
            'component', 'true_null', 'method', 'resamples')
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, group in sorted(grouped.items()):
        row = dict(zip(keys, key))
        row.update(metric='type_i_error' if row['true_null'] else 'power',
                   repetitions=len(group), **_rate([r['reject'] for r in group]))
        roots = [r['correlation'] for r in group]
        row.update(correlation_mean=float(np.mean(roots)),
                   correlation_std=float(np.std(roots, ddof=1)) if len(roots) > 1 else None)
        flags = [r['false_rejection'] for r in group if r['false_rejection'] is not None]
        fwer = _rate(flags, 'fwer_') if flags else {
            'fwer_rejections': None, 'fwer_rate': None, 'fwer_ci_95_low': None,
            'fwer_ci_95_high': None, 'fwer_mc_se': None}
        row.update(fwer)
        row['inflation_pvalue'] = (float(binomtest(row['rejections'], len(group), ALPHA,
                                                 alternative='greater').pvalue)
                                  if row['true_null'] else None)
        row['inflation_pvalue_holm'] = None
        result.append(row)
    ordered = sorted((r for r in result if r['true_null']), key=lambda r: r['inflation_pvalue'])
    previous = 0.
    for position, row in enumerate(ordered):
        previous = max(previous, min(1., (len(ordered) - position) * row['inflation_pvalue']))
        row['inflation_pvalue_holm'] = previous
    return result


def _write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plots(summary, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = {'permutation': ('Permutation', 'o', 'tab:blue'),
              'oracle_tail_permutation': ('Known coordinates', 's', 'tab:green'),
              'wilks_f': ('Wilks F', '^', 'tab:orange')}
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for ax, (case, _, target) in zip(axes.flat, CASES):
        for method, (label, marker, color) in styles.items():
            rows = sorted((r for r in summary if r['study'] == 'sample_size'
                           and r['case'] == case and r['method'] == method), key=lambda r: r['n'])
            if rows:
                ax.errorbar([r['n'] for r in rows], [r['rate'] for r in rows],
                            yerr=[[r['rate'] - r['ci_95_low'] for r in rows],
                                  [r['ci_95_high'] - r['rate'] for r in rows]],
                            label=label, marker=marker, color=color, capsize=2, linewidth=1)
        ax.set_title(f'{case.replace("_", " ")}, correlation {target}', fontsize=9)
        ax.set_xscale('log')
        ax.set_xlabel('Observations')
        if case in ('second_signal', 'third_signal'):
            ax.set_ylabel('Power')
            ax.set_ylim(0, 1.02)
        else:
            ax.axhline(ALPHA, color='black', linestyle=':', linewidth=1)
            ax.set_ylabel('False positive rate')
            highest = max(r['ci_95_high'] for r in summary
                          if r['study'] == 'sample_size' and r['case'] == case)
            ax.set_ylim(0, max(.16, highest * 1.1))
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / 'sample_size.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, n in zip(axes, (8, 25)):
        rows = sorted((r for r in summary if r['study'] == 'permutation_count'
                       and r['n'] == n and r['method'] == 'permutation'),
                      key=lambda r: r['resamples'])
        x = np.arange(len(rows))
        ax.errorbar(x, [r['rate'] for r in rows],
                    yerr=[[r['rate'] - r['ci_95_low'] for r in rows],
                          [r['ci_95_high'] - r['rate'] for r in rows]],
                    marker='o', label='Random permutations', capsize=3)
        ax.set_xticks(x, [str(r['resamples']) for r in rows])
        for method, label, color in [('exhaustive_permutation', 'All 8! (subset)', 'tab:red'),
                                      ('oracle_tail_permutation', 'Known coordinates', 'tab:green'),
                                      ('wilks_f', 'Wilks F', 'tab:orange')]:
            matches = [r for r in summary if r['study'] == 'permutation_count'
                       and r['n'] == n and r['method'] == method]
            if matches:
                r = matches[0]
                ax.axhline(r['rate'], label=f'{label}, R={r["repetitions"]}',
                           color=color, linewidth=1)
                ax.axhspan(r['ci_95_low'], r['ci_95_high'], color=color, alpha=.07)
        ax.axhline(ALPHA, color='black', linestyle=':', linewidth=1)
        ax.set_title(f'n={n}, true third correlation = 0')
        ax.set_xlabel('Random permutations')
        ax.set_ylabel('False positive rate')
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / 'permutation_count.png', dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/permutation_diagnostics')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--repetitions', type=int, default=2000)
    parser.add_argument('--exact-repetitions', type=int, default=1000)
    parser.add_argument('--sample-sizes', nargs='+', type=int, default=[8, 25, 50, 100, 200, 500])
    parser.add_argument('--counts', nargs='+', type=int, default=[99, 499, 4999])
    parser.add_argument('--seed', type=int, default=20261216)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.repetitions < 2 or not 0 <= args.exact_repetitions <= args.repetitions:
        parser.error('Need workers>=1, repetitions>=2 and 0<=exact-repetitions<=repetitions')
    if min(args.sample_sizes) <= 6 or min(args.counts) < 1 or args.seed < 0:
        parser.error('Need sample sizes>6, positive permutation counts and a nonnegative seed')
    args.sample_sizes, args.counts = sorted(set(args.sample_sizes)), sorted(set(args.counts))
    specs = [{'study': 'permutation_count', 'case': 'strong_previous', 'n': n,
              'rho': rho, 'target': 3, 'case_index': i}
             for i, (n, rho) in enumerate([(8, [.99999, .99999]), (25, [.89, .89])])]
    specs += [{'study': 'sample_size', 'case': name, 'n': n, 'rho': rho, 'target': target,
               'case_index': i * len(args.sample_sizes) + j}
              for i, (name, rho, target) in enumerate(CASES)
              for j, n in enumerate(args.sample_sizes)]
    jobs = [(spec, repetition, args.seed,
             args.counts if spec['study'] == 'permutation_count' else [499],
             args.exact_repetitions)
            for spec in specs for repetition in range(args.repetitions)]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(run_case, jobs, chunksize=4), 1):
            rows.extend(result)
            if index % 1000 == 0:
                print(f'{index}/{len(jobs)} independent datasets', flush=True)
    rows.sort(key=lambda r: (r['study'], r['case'], r['n'], r['repetition'],
                             r['method'], r['resamples']))
    summary = summarize(rows)
    _write_csv(args.output / 'runs.csv', rows)
    _write_csv(args.output / 'summary.csv', summary)
    _plots(summary, args.output)
    sources = ['research/check_permutation_size.py', 'benchmarks/inference.py',
               'statsmodels-checkout/statsmodels/multivariate/cancorr.py']
    metadata = {'seed': args.seed, 'repetitions': args.repetitions,
                'exact_repetitions': args.exact_repetitions, 'sample_sizes': args.sample_sizes,
                'counts': args.counts, 'alpha': ALPHA, 'cases': CASES,
                'python': platform.python_version(),
                'versions': {p: version(p) for p in ('numpy', 'scipy', 'statsmodels', 'matplotlib')},
                'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                  for p in sources},
                'scope': 'Gaussian inference diagnostics, p=q=3; no ridge training or selection',
                'oracle_scope': 'True coordinate tails; diagonal generator only; not a general rank test',
                'exact_scope': 'All 8! including identity once; first exact_repetitions of n=8 count study',
                'sample_study_resamples': 499}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved {len(rows)} rows to {args.output}', flush=True)


if __name__ == '__main__':
    main()
