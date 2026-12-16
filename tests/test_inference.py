"""Experiment truth labels, family errors and reproducibility."""

import copy
import json

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.inference import ROOT, _run_job, binomial_interval, summarize


def test_binomial_boundary_intervals_and_family_error_counts():
    assert_allclose(binomial_interval(0, 100), [0, 1 - .025 ** .01])
    assert_allclose(binomial_interval(100, 100), [.025 ** .01, 1])
    base = {'suite': 'proposal_dimensions', 'case': 'one', 'n': 50, 'p': 100, 'q': 100,
                'train_n': 25, 'inference_n': 25, 'population_rank': 1, 'rho_1': .8,
                'rho_2': 0., 'estimator': 'ridge_cv', 'test': 'permutation'}
    records = []
    for repetition, flags in enumerate([[True, True, False], [True, False, True],
                                         [False, False, False]]):
        for component, flag in enumerate(flags, 1):
            records.append({**base, 'repetition': repetition, 'component': component,
                            'reject': flag, 'true_null': component > 1, 'correlation': .5})
    summary, fwer = summarize(records)
    assert [r['metric'] for r in summary] == ['power', 'type_i_error', 'type_i_error']
    assert_allclose([r['rejection_rate'] for r in summary], [2 / 3, 1 / 3, 1 / 3])
    assert fwer[0]['rejection_rate'] == 2 / 3
    assert fwer[0]['repetitions'] == 3
    assert 'inflation_pvalue_holm' in fwer[0]


def test_complete_job_deterministic_with_cv_and_independent_inference():
    config = json.loads((ROOT / 'benchmarks/inference.json').read_text())
    base = json.loads((ROOT / 'benchmarks/proposal.json').read_text())
    base['dimensions'] = [{'n': 40, 'p': 8, 'q': 7}]
    base['penalty_values'] = [.1, 1]
    config['cases'] = {'one': [.8]}
    config['n_resamples'] = 19
    job = config, base, 0, 0, 0, False
    expected_config, expected_base = copy.deepcopy((config, base))
    a, b = _run_job(job), _run_job(job)
    assert a == b
    assert config == expected_config and base == expected_base
    assert {row['estimator'] for row in a['records']} == {
        'ridge_cv', 'ridge_fixed', 'sklearn_cca', 'oracle_half', 'oracle_full'}
    assert {row['test'] for row in a['records']} == {
        'permutation', 'wilks_f'}
    assert len(a['records']) == 30
    for row in a['records']:
        assert row['inference_n'] == (40 if row['estimator'] == 'oracle_full' else 20)
        assert row['train_n'] == (0 if row['estimator'].startswith('oracle_') else 20)
        assert row['true_null'] == (row['component'] > 1)
        assert row['pvalue'] >= row['pvalue_raw']
    assert np.isfinite([row['correlation'] for row in a['records']]).all()


def test_oracle_directions_preserve_known_population_roots():
    from benchmarks.inference import population_roots
    from benchmarks.synthetic import make_cca_data

    data = make_cca_data(40, 20, 15, [.8, .5], rng=932)
    a, b = data.x_population_basis[:, :3], data.y_population_basis[:, :3]
    assert_allclose(a.T @ data.cov_xx @ a, np.eye(3), atol=1e-13)
    assert_allclose(b.T @ data.cov_yy @ b, np.eye(3), atol=1e-13)
    assert_allclose(a.T @ data.cov_xy @ b, np.diag([.8, .5, 0]), atol=1e-13)
    assert_allclose(population_roots(data, a, b), [.8, .5, 0], atol=1e-13)


def test_wilks_uses_ordinary_inference_cca_not_penalized_roots():
    from statsmodels.multivariate.cancorr import CanCorr

    from benchmarks.inference import _tests

    rng = np.random.default_rng(591)
    x, y = rng.normal(size=(60, 10)), rng.normal(size=(60, 9))
    y[:, :2] += x[:, :2]
    fit = CanCorr(y[:30], x[:30], penalty=(1, 2), standardize=True)
    result = _tests(fit, {'n_components': 3, 'n_resamples': 19}, 11,
                    exog=x[30:], endog=y[30:])['wilks_f']
    u, v = fit.transform(x[30:], y[30:])
    reference = CanCorr(v[:, :3], u[:, :3]).corr_test().stats
    assert_allclose(result.pvalues_raw, np.asarray(reference['Pr > F'], float))
    assert_allclose(result.pvalues, np.maximum.accumulate(result.pvalues_raw))


def test_original_permcca_runs_unmodified_with_identical_permutations(tmp_path):
    from research.check_permcca import compare_cases

    rng = np.random.default_rng(54)
    x, y = rng.normal(size=(12, 3)), rng.normal(size=(12, 3))
    y[:, :2] = .99999 * x[:, :2] + np.sqrt(1 - .99999 ** 2) * y[:, :2]
    cases = [{'x': x, 'y': y, 'permutation_seed': 31, 'n_resamples': 39,
              'label': 'strong_previous', 'variant': 'raw'}]
    rows = compare_cases(cases, tmp_path)
    assert len(rows) == 3
    assert max(row['root_abs_error'] for row in rows) < 1e-12
    assert_allclose([row['pvalue_python'] for row in rows],
                    [row['pvalue_permcca'] for row in rows], atol=1e-14)


def test_paired_controls_compare_same_repetitions_and_keep_difference_std():
    from benchmarks.inference import paired_controls

    common = {'suite': 'proposal_dimensions', 'case': 'two_links',
              'n': 50, 'p': 100, 'q': 100, 'population_rank': 2,
              'rho_1': .8, 'rho_2': .5, 'component': 2, 'test': 'permutation',
              'true_null': False, 'population_projected_correlation': .3}
    records = []
    for estimator, flags in [('ridge_cv', [True, False]), ('ridge_fixed', [False, True]),
                              ('oracle_half', [True, True]), ('oracle_full', [True, True])]:
        for repetition, reject in enumerate(flags):
            records.append({**common, 'estimator': estimator, 'repetition': repetition,
                            'reject': reject})
    rows = paired_controls(records)
    cv = next(row for row in rows if row['comparison'] == 'ridge_cv - ridge_fixed')
    learning = next(row for row in rows if row['comparison'] == 'oracle_half - ridge_cv')
    assert cv['rejection_difference_mean'] == 0
    assert_allclose(cv['rejection_difference_std'], np.sqrt(2))
    assert cv['a_only_rejections'] == cv['b_only_rejections'] == 1
    assert learning['rejection_difference_mean'] == .5
