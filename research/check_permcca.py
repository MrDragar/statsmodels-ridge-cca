"""Compare CanCorr with the pinned author's PermCCA executed by GNU Octave."""

import os

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

import hashlib
import json
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat
from statsmodels.multivariate.cancorr import CanCorr

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'research/cache/PermCCA/permcca.m'
DRIVER = ROOT / 'research/run_permcca_reference.m'


def reference_info():
    """Require the original pinned bytes and an available Octave interpreter."""
    artifacts = json.loads((ROOT / 'data/sources.json').read_text())['artifacts']
    record = next(item for item in artifacts if item['path'] == 'research/cache/PermCCA/permcca.m')
    digest = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    if digest != record['sha256']:
        raise ValueError('The original permcca.m does not match the pinned SHA-256')
    octave = shutil.which('octave')
    if octave is None:
        raise RuntimeError('GNU Octave is required to run the original PermCCA reference')
    version = subprocess.run([octave, '--no-gui', '--no-history', '--quiet', '--eval',
                              'disp(version())'], check=True, capture_output=True, text=True)
    return {'url': record['url'], 'sha256': digest, 'octave_version': version.stdout.strip()}


def compare_cases(cases, workdir):
    """Compare matched permutations for a batch of equally shaped view pairs."""
    reference_info()
    shapes = {(case['x'].shape, case['y'].shape, case['n_resamples']) for case in cases}
    if len(shapes) != 1:
        raise ValueError('A reference batch requires matching matrix shapes and resample counts')
    x = np.stack([case['x'] for case in cases], axis=2)
    y = np.stack([case['y'] for case in cases], axis=2)
    permutations = []
    python_results = []
    for case in cases:
        rng = np.random.default_rng(case['permutation_seed'])
        indices = [np.arange(len(case['x']))] + [rng.permutation(len(case['x']))
                                                  for _ in range(case['n_resamples'])]
        permutations.append(np.asarray(indices, dtype=np.int32).T + 1)
        python_results.append(CanCorr(case['y'], case['x']).permutation_test(
            n_resamples=case['n_resamples'], rng=case['permutation_seed']))
    with TemporaryDirectory(prefix='permcca-', dir=workdir) as directory:
        inputs, outputs = Path(directory) / 'inputs.mat', Path(directory) / 'outputs.mat'
        savemat(inputs, {'X': x, 'Y': y, 'Pset': np.stack(permutations, axis=2),
                         'seeds': np.asarray([c['permutation_seed'] for c in cases], dtype=np.uint32)})
        process = subprocess.run([
            shutil.which('octave'), '--no-gui', '--no-history', '--quiet',
            str(DRIVER), str(inputs), str(outputs), str(REFERENCE.parent),
        ], check=False, cwd=ROOT, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(f'Original PermCCA failed: {process.stderr}\n{process.stdout}')
        original = loadmat(outputs)
        if Path(str(original['source_path'][0])).resolve() != REFERENCE:
            raise ValueError('Octave loaded an unexpected permcca.m')
    rows = []
    for j, (case, result) in enumerate(zip(cases, python_results, strict=True)):
        for k, (p, r) in enumerate(zip(original['pvalues'][j], original['roots'][j], strict=True)):
            rows.append({
                'case': case['label'], 'variant': case['variant'],
                'n': len(case['x']), 'p': case['x'].shape[1], 'q': case['y'].shape[1],
                'repetition': case.get('repetition', 0), 'component': k + 1,
                'permutation_seed': case['permutation_seed'],
                'n_resamples': case['n_resamples'],
                'root_python': float(result.cancorr[k]), 'root_permcca': float(r),
                'root_abs_error': float(abs(result.cancorr[k] - r)),
                'pvalue_python': float(result.pvalues[k]), 'pvalue_permcca': float(p),
                'pvalue_abs_error': float(abs(result.pvalues[k] - p)),
                'reject_python': bool(result.pvalues[k] <= .05),
                'reject_permcca': bool(p <= .05),
            })
    return rows


def _reference_batch(arguments):
    number, cases, workdir = arguments
    return number, compare_cases(cases, workdir)


def run_reference(config, output, workers=6):
    """Run all original stress cases and unequal-view diagnostic comparisons."""
    from benchmarks.inference import _seed, stress_sample

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fixture_path = ROOT / 'statsmodels-checkout/statsmodels/multivariate/tests/results/cancorr_permutation.json'
    paths = [DRIVER, Path(__file__), ROOT / 'benchmarks/inference.py',
             ROOT / 'statsmodels-checkout/statsmodels/multivariate/cancorr.py', fixture_path]
    metadata = {'reference': reference_info(), 'config': config,
                'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in paths}, 'numpy': np.__version__}
    final = output / 'permcca_comparison.json'
    partial = output / 'permcca_checkpoint.json'
    previous = None
    for path in (final, partial):
        if path.exists():
            previous = json.loads(path.read_text())
            if previous['metadata'] != metadata:
                raise ValueError('PermCCA checkpoint sources/config/environment do not match')
            if path == final:
                print('Original PermCCA: using verified matching comparison', flush=True)
                export_reference(previous['records'], config, output)
                return previous['records']
            break
    grouped = defaultdict(list)
    for case_index in range(len(config['stress_cases'])):
        for repetition in range(config['stress_repetitions']):
            seed, x, y = stress_sample(config, case_index, repetition)
            grouped[(x.shape, y.shape)].append({
                'x': x, 'y': y, 'permutation_seed': _seed(seed, 1),
                'n_resamples': config['n_resamples'], 'label': f'stress_{case_index}',
                'variant': 'raw_equal', 'repetition': repetition,
            })
    for index, fixture in enumerate(json.loads(fixture_path.read_text())['cases']):
        x, y = np.asarray(fixture['x']), np.asarray(fixture['y'])
        for whiten in (False, True):
            xx, yy = x, y
            if whiten:
                xx, yy = (np.linalg.qr(z - z.mean(0))[0] for z in (x, y))
            variant = ('whitened' if whiten else 'raw') + (
                '_equal' if x.shape[1] == y.shape[1] else '_unequal')
            grouped[(x.shape, y.shape)].append({
                'x': xx, 'y': yy, 'permutation_seed': _seed(config['seed'], 7, index),
                'n_resamples': config['n_resamples'], 'label': f'fixture_{index}',
                'variant': variant, 'repetition': 0,
            })
    batches = []
    for cases in grouped.values():
        for start in range(0, len(cases), 32):
            batches.append((len(batches), cases[start:start + 32], str(output)))
    completed = set(previous['completed']) if previous else set()
    rows = previous['records'] if previous else []
    pending = [batch for batch in batches if batch[0] not in completed]
    total = sum(len(cases) for cases in grouped.values())
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for number, result in executor.map(_reference_batch, pending):
            rows.extend(result)
            completed.add(number)
            temporary = partial.with_suffix('.tmp')
            temporary.write_text(json.dumps({'metadata': metadata, 'completed': sorted(completed),
                                             'records': rows}, separators=(',', ':')))
            temporary.replace(partial)
            if len(completed) % 10 == 0:
                print(f'Original PermCCA: {sum(len(batches[i][1]) for i in completed)} / {total} datasets',
                      flush=True)
    final.write_text(json.dumps({'metadata': metadata, 'records': rows}, separators=(',', ':')))
    partial.unlink(missing_ok=True)
    export_reference(rows, config, output)
    print(f'Original PermCCA: finished {total} matched datasets', flush=True)
    return rows


def export_reference(rows, config, output):
    """Regenerate compact comparison tables from saved original-code results."""
    from benchmarks.inference import _write_csv, binomial_interval

    _write_csv(output / 'permcca_comparison.csv', rows)
    summary = []
    for case_index, spec in enumerate(config['stress_cases']):
        subset = [r for r in rows if r['case'] == f'stress_{case_index}'
                  and r['component'] == config['n_components']]
        for engine in ('python', 'permcca'):
            count = sum(r[f'reject_{engine}'] for r in subset)
            lo, hi = binomial_interval(count, len(subset))
            summary.append({'n': spec['n'], 'rho_1': spec['correlations'][0],
                            'rho_2': spec['correlations'][1], 'engine': engine,
                            'repetitions': len(subset), 'false_rejections': count,
                            'fwer': count / len(subset), 'ci_95_low': lo, 'ci_95_high': hi,
                            'max_pvalue_abs_error': max(r['pvalue_abs_error'] for r in subset),
                            'decision_disagreements': sum(r['reject_python'] != r['reject_permcca']
                                                          for r in subset)})
    _write_csv(output / 'permcca_summary.csv', summary)


if __name__ == '__main__':
    config = json.loads((ROOT / 'benchmarks/inference.json').read_text())
    run_reference(config, ROOT / 'reports/inference')
