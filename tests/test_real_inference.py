"""Saved splits/penalties and multiple-fold inference must remain auditable."""

import copy
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from statsmodels.multivariate.cancorr import CanCorr


def _saved_case():
    from benchmarks.real_data import RealData

    rng = np.random.default_rng(591)
    x, y = rng.normal(size=(40, 10)), rng.normal(size=(40, 9))
    y[:, :3] += x[:, :3]
    case = {'fold': 0, 'train_indices': list(range(24)), 'test_indices': list(range(24, 40)),
            'methods': {}}
    for method, penalty in [('ridge_cancorr', [.1, 1.]), ('ridge_fixed', [1., 1.])]:
        fit = CanCorr(y[:24], x[:24], penalty=penalty, standardize=True)
        def correlations(model, a, b):
            u, v = model.transform(a, b)
            return [np.corrcoef(u[:, k], v[:, k])[0, 1] for k in range(3)]
        case['methods'][method] = {
            'penalty': penalty, 'train_correlations': correlations(fit, x[:24], y[:24]),
            'test_correlations': correlations(fit, x[24:], y[24:])}
    return RealData(x, y), case, {'standardize': True, 'real_components': 3}


def test_refit_uses_saved_penalties_and_reproduces_heldout_scores():
    from benchmarks.real_inference import run_saved_case

    data, case, settings = _saved_case()
    before = copy.deepcopy(case)
    rows = run_saved_case('Nutrimouse', data, case, settings, 'outer_fold', 31, 19)
    assert case == before
    assert len(rows) == 12
    for row in rows:
        saved = case['methods'][row['method']]
        k = row['component'] - 1
        assert_allclose([row['alpha_x'], row['alpha_y']], saved['penalty'])
        assert_allclose(row['test_pair_correlation'], saved['test_correlations'][k])
        assert row['n_train'] == 24 and row['n_inference'] == 16
        assert row['pvalue_closed'] >= row['pvalue_raw']
        if row['test'] == 'permutation':
            assert 'finite-sample' in row['calibration_warning']
    assert run_saved_case('Nutrimouse', data, case, settings, 'outer_fold', 31, 19) == rows


def test_overlapping_split_and_changed_saved_model_are_rejected():
    from benchmarks.real_inference import run_saved_case

    data, case, settings = _saved_case()
    case['test_indices'][0] = 0
    with pytest.raises(ValueError, match='split'):
        run_saved_case('Nutrimouse', data, case, settings, 'outer_fold', 31, 19)
    data, case, settings = _saved_case()
    case['methods']['ridge_cancorr']['test_correlations'][0] += .1
    with pytest.raises(ValueError, match='reproduce'):
        run_saved_case('Nutrimouse', data, case, settings, 'outer_fold', 31, 19)


def test_fold_pvalues_use_bonferroni_not_average_and_roots_keep_std():
    from benchmarks.real_inference import summarize

    rows = []
    for fold, p, r in [(0, .01, .2), (1, .2, .4)]:
        rows.append({'dataset': 'nutrimouse', 'method': 'ridge_cancorr', 'test': 'permutation',
                     'component': 1, 'phase': 'outer_fold', 'fold': fold,
                     'pvalue_closed': p, 'inference_canonical_correlation': r,
                     'test_pair_correlation': r, 'n_inference': 8})
    row = summarize(rows)[0]
    assert row['pvalue'] == .02
    assert row['n_folds'] == 2
    assert_allclose(row['canonical_correlation_mean'], .3)
    assert_allclose(row['canonical_correlation_std'], np.sqrt(.02))


def test_complete_real_export_is_deterministic_without_cv(tmp_path):
    from benchmarks.real_inference import run

    data, case, settings = _saved_case()
    report = {'settings': settings, 'real': {'Nutrimouse': {
        'outer_folds': [case], 'input_sha256': None, 'n_holdout': 0}}}
    report_path = tmp_path / 'saved.json'
    report_path.write_text(json.dumps(report))
    first, second = tmp_path / 'a', tmp_path / 'b'
    for output in (first, second):
        run(report_path, output, {'Nutrimouse': data}, 19, 713)
    files = {path.name for path in first.iterdir()}
    assert {'real_inference_runs.csv', 'real_inference_summary.csv',
            'real_inference.png', 'real_inference.json'} <= files
    for name in files:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


@pytest.mark.parametrize('corruption', ['holdout_hash', 'missing_fold'])
def test_saved_protocol_rejects_holdout_change_or_missing_fold(tmp_path, corruption):
    from benchmarks.real_inference import run

    data, case, settings = _saved_case()
    entry = {'outer_folds': [case], 'input_sha256': None, 'n_holdout': 0}
    if corruption == 'holdout_hash':
        data.test = (data.x[:8], data.y[:8])
        entry['holdout_sha256'] = 'incorrect'
    else:
        settings['outer_cv'] = 5
    path = tmp_path / 'saved.json'
    path.write_text(json.dumps({'settings': settings, 'real': {'Nutrimouse': entry}}))
    with pytest.raises(ValueError, match='holdout|folds'):
        run(path, tmp_path / 'out', {'Nutrimouse': data}, 19, 713)
