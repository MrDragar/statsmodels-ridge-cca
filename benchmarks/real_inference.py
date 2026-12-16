"""Significance on saved real-data splits; no penalty or component selection.

Run with python -m benchmarks.real_inference after benchmarks.run_experiments.
"""

import os

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
import csv
import hashlib
import json
import platform
import warnings
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from statsmodels.multivariate.cancorr import CanCorr

from benchmarks.inference import _seed
from benchmarks.real_data import dataset_id, load_real

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('ridge_cancorr', 'ridge_fixed')


def _paired(u, v):
    u, v = u - u.mean(0), v - v.mean(0)
    return np.sum(u * v, axis=0) / (np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0))


def run_saved_case(name, data, case, settings, phase, seed, n_resamples):
    """Refit a saved choice and verify old scores before computing new p-values."""
    if phase == 'outer_fold':
        train, test = np.asarray(case['train_indices']), np.asarray(case['test_indices'])
        all_indices = np.r_[train, test]
        if (train.ndim != 1 or test.ndim != 1 or train.dtype.kind not in 'iu'
                or test.dtype.kind not in 'iu' or len(np.unique(all_indices)) != len(data.x)
                or not np.array_equal(np.sort(all_indices), np.arange(len(data.x)))):
            raise ValueError('Saved split must partition paired subjects without overlap')
        x, y, xt, yt = data.x[train], data.y[train], data.x[test], data.y[test]
        fold = int(case['fold']) + 1
    elif phase == 'published_test' and data.test is not None:
        x, y, (xt, yt) = data.x, data.y, data.test
        fold = 0
    else:
        raise ValueError('Inference needs a saved outer split or published test data')
    d = settings['real_components']
    rows = []
    for method in METHODS:
        saved = case['methods'][method]
        model = CanCorr(y, x, penalty=saved['penalty'], standardize=settings['standardize'])
        train_pair = _paired(*[z[:, :d] for z in model.transform(x, y)])
        u, v = [z[:, :d] for z in model.transform(xt, yt)]
        test_pair = _paired(u, v)
        for observed, key in [(train_pair, 'train_correlations'),
                              (test_pair, 'test_correlations')]:
            if not np.allclose(observed, saved[key], rtol=1e-10, atol=1e-12):
                raise ValueError(f'{name} {method}: refit does not reproduce saved {key}')
        options = {'endog': yt, 'exog': xt, 'n_components': d, 'n_resamples': n_resamples}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            permutation = model.permutation_test(**options, rng=_seed(seed, 1))
        warning_text = '; '.join(sorted({str(item.message) for item in caught}))
        ordinary = CanCorr(v, u)
        f_raw = np.asarray(ordinary.corr_test().stats['Pr > F'], float)
        results = [('permutation', permutation.cancorr, permutation.pvalues_raw,
                    permutation.pvalues, warning_text),
                   ('wilks_f', ordinary.cancorr, f_raw, np.maximum.accumulate(f_raw),
                    'Ordinary CCA F approximation; not an exact ridge test.')]
        for test_name, roots, raw, closed, caution in results:
            if not np.isfinite(np.r_[roots, raw, closed]).all():
                raise ValueError('Real-data inference produced nonfinite results')
            for k in range(d):
                rows.append({
                    'dataset': dataset_id(name), 'phase': phase, 'fold': fold,
                    'method': method, 'test': test_name, 'component': k + 1,
                    'n_train': len(x), 'n_inference': len(xt),
                    'p_original': x.shape[1], 'q_original': y.shape[1],
                    'p_inference': d, 'q_inference': d,
                    'alpha_x': model.penalty[0], 'alpha_y': model.penalty[1],
                    'train_pair_correlation': float(train_pair[k]),
                    'test_pair_correlation': float(test_pair[k]),
                    'inference_canonical_correlation': float(roots[k]),
                    'pvalue_raw': float(raw[k]), 'pvalue_closed': float(closed[k]),
                    'seed': seed,
                    'reference_seed': _seed(seed, 1) if test_name == 'permutation' else None,
                    'n_resamples': n_resamples if test_name != 'wilks_f' else 0,
                    'calibration_warning': caution,
                })
    return rows


def summarize(rows):
    """Use Bonferroni over folds, allowing their fitted models to overlap."""
    keys = ('dataset', 'method', 'test', 'component', 'phase')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        count = len(group)
        if len({r['fold'] for r in group}) != count:
            raise ValueError('Repeated fold in the inference family')
        pvalue = min(1., count * min(r['pvalue_closed'] for r in group))
        row = dict(zip(keys, key))
        row.update(n_folds=count, n_inference_min=min(r['n_inference'] for r in group),
                   n_inference_max=max(r['n_inference'] for r in group),
                   pvalue=pvalue, reject_at_0_05=pvalue <= .05,
                   fold_adjustment='Bonferroni minimum' if count > 1 else 'single split',
                   calibration_warning=group[0].get('calibration_warning', ''))
        for source, prefix in [('inference_canonical_correlation', 'canonical_correlation'),
                                ('test_pair_correlation', 'test_pair_correlation')]:
            values = [r[source] for r in group]
            row[prefix + '_mean'] = float(np.mean(values))
            row[prefix + '_std'] = float(np.std(values, ddof=1)) if count > 1 else None
        summary.append(row)
    return summary


def _write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(summary, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = sorted({r['dataset'] for r in summary})
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.2), squeeze=False)
    for ax, name in zip(axes.flat, names):
        for test, label, marker in [('permutation', 'Permutation (exploratory)', 'o'),
                                     ('wilks_f', 'Wilks F (approximation)', '^')]:
            rows = sorted((r for r in summary if r['dataset'] == name
                           and r['method'] == 'ridge_cancorr' and r['test'] == test),
                          key=lambda r: r['component'])
            ax.plot([r['component'] for r in rows],
                    [max(r['pvalue'], np.finfo(float).tiny) for r in rows],
                    marker=marker, label=label, linewidth=1)
        ax.axhline(.05, color='black', linestyle=':', linewidth=1)
        ax.set_yscale('log')
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel('Canonical correlation number')
        ax.set_ylabel('Adjusted p-value')
        ax.set_title('Nutrimouse, 5 folds + Bonferroni' if name == 'nutrimouse'
                     else 'TCGA breast, holdout n=70', fontsize=10)
        ax.set_ylim(top=1.1)
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / 'real_inference.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def run(report_path, output, datasets, n_resamples, seed):
    """Consume the frozen estimation report; save all new inference outputs."""
    if n_resamples < 1:
        raise ValueError('n_resamples must be positive')
    report = json.loads(report_path.read_text())
    settings = report['settings']
    rows, audit = [], {}
    for index, (name, data) in enumerate(datasets.items()):
        entry = report['real'][name]
        digest = hashlib.sha256(data.x.tobytes() + data.y.tobytes()).hexdigest()
        if entry.get('input_sha256') is not None and digest != entry['input_sha256']:
            raise ValueError('Input assays differ from the saved estimation data')
        if data.test is not None:
            digest_test = hashlib.sha256(b''.join(a.tobytes() for a in data.test)).hexdigest()
            if digest_test != entry['holdout_sha256']:
                raise ValueError('Published holdout differs from the saved data')
            rows.extend(run_saved_case(name, data, entry['full_data'], settings,
                                       'published_test', _seed(seed, index, 0), n_resamples))
        else:
            folds = entry['outer_folds']
            if 'outer_cv' in settings and len(folds) != settings['outer_cv']:
                raise ValueError('All pre-existing outer folds are required')
            heldout = [i for fold in folds for i in fold['test_indices']]
            if 'outer_cv' in settings and sorted(heldout) != list(range(len(data.x))):
                raise ValueError('Outer inference folds must partition development subjects')
            for fold in folds:
                rows.extend(run_saved_case(name, data, fold, settings, 'outer_fold',
                                           _seed(seed, index, int(fold['fold']) + 1), n_resamples))
        audit[dataset_id(name)] = data.audit
    summary = summarize(rows)
    sources = ['benchmarks/real_inference.py', 'benchmarks/real_data.py',
               'statsmodels-checkout/statsmodels/multivariate/cancorr.py']
    metadata = {
        'seed': seed, 'n_resamples': n_resamples, 'n_components': settings['real_components'],
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ('numpy', 'scipy', 'statsmodels', 'matplotlib')},
        'estimation_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
        'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        'data_audit': audit,
        'protocol': 'Reuse saved splits and selected penalties; no CV or component selection. '
                    'Verify old train/test paired correlations before significance. '
                    'TCGA published test only; Nutrimouse all saved outer folds. '
                    'Multiply minimum closed p across folds by number of folds. '
                    'Do not pool cross-fitted scores or average p-values.',
        'interpretation': 'Primary estimator: ridge with training-only penalty selection. '
                          'Permutation is the proposal analysis; later roots are exploratory. '
                          'Fixed ridge and ordinary CCA F are sensitivity comparisons. '
                          'Later permutation tests lack a general finite-sample guarantee. '
                          'F is approximate. Comparisons are not independent '
                          'opportunities to claim a discovery. '
                          'A projected rank test does not test a particular ridge score pair.',
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / 'real_inference_runs.csv', rows)
    _write_csv(output / 'real_inference_summary.csv', summary)
    _plot(summary, output)
    (output / 'real_inference.json').write_text(
        json.dumps({'metadata': metadata, 'runs': rows, 'summary': summary}, indent=2) + '\n')
    print(f'Saved {len(rows)} rank tests to {output}', flush=True)
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/implementation/proposal_results.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/real_inference')
    parser.add_argument('--resamples', type=int, default=9999)
    parser.add_argument('--seed', type=int, default=20261216)
    args = parser.parse_args(argv)
    run(args.report, args.output, load_real(), args.resamples, args.seed)


if __name__ == '__main__':
    main()
