"""Check that size diagnostics measure the same test and enumerate correctly."""

import csv

import numpy as np
from numpy.testing import assert_allclose


def test_nested_counts_keep_plus_one_and_ordered_closure():
    from research.check_permutation_size import prefix_pvalues

    observed = np.array([2., 2., 2.])
    null = np.array([[3., 0., 0.], [0., 3., 0.], [0., 3., 3.]] + [[0., 0., 0.]] * 6)
    raw, closed = prefix_pvalues(observed, null, 3)
    assert_allclose(raw, [.5, .75, .5])
    assert_allclose(closed, [.5, .75, .75])
    raw, closed = prefix_pvalues(observed, null, 9)
    assert_allclose(raw, [.2, .3, .2])
    assert_allclose(closed, [.2, .3, .3])


def test_exhaustive_reference_counts_identity_once_without_plus_one():
    # For five distinct equally spaced observations with y=x, only identity
    # and reversal give |r|=1: the exact two-sided probability is 2 / 5!.
    from research.check_permutation_size import exhaustive_pvalues

    x = np.arange(5.)[:, None]
    raw, closed = exhaustive_pvalues(x, x)
    assert_allclose(raw, [1 / 60])
    assert_allclose(closed, [1 / 60])


def test_prefix_counts_numerical_ties_like_public_api():
    from research.check_permutation_size import prefix_pvalues

    raw, closed = prefix_pvalues(np.array([2.]), np.array([[2. - 1e-13], [0.]]), 2)
    assert_allclose(raw, [2 / 3])
    assert_allclose(closed, [2 / 3])


def test_diagnostic_prefixes_match_public_cancorr_on_original_stress_sample():
    from statsmodels.multivariate.cancorr import CanCorr

    from benchmarks.inference import _seed, stress_sample
    from research.check_permutation_size import run_case

    spec = {'study': 'permutation_count', 'case': 'strong_previous', 'n': 8,
            'rho': [.99999, .99999], 'target': 3, 'case_index': 0}
    rows = run_case((spec, 0, 20261216, [19, 39], 0))
    seed, x, y = stress_sample({'seed': 20261216, 'n_components': 3,
                               'stress_cases': [{'n': 8, 'correlations': spec['rho']}]}, 0, 0)
    for count in (19, 39):
        expected = CanCorr(y, x).permutation_test(n_resamples=count, rng=_seed(seed, 1))
        row = next(r for r in rows if r['method'] == 'permutation' and r['resamples'] == count)
        assert row['seed'] == seed
        assert_allclose([row[f'pvalue_{k}'] for k in (1, 2, 3)], expected.pvalues)
        assert row['true_null']
        assert row['false_rejection'] == bool(np.any(expected.pvalues[2:] <= .05))


def test_small_run_creates_deterministic_csv_and_figures(tmp_path):
    from research.check_permutation_size import main

    options = ['--repetitions', '2', '--exact-repetitions', '1',
               '--sample-sizes', '8', '25', '--counts', '19', '39']
    first, second = tmp_path / 'first', tmp_path / 'second'
    main([*options, '--workers', '1', '--output', str(first)])
    main([*options, '--workers', '2', '--output', str(second)])
    files = {path.name for path in first.iterdir()}
    assert {'runs.csv', 'summary.csv', 'metadata.json', 'sample_size.png',
            'permutation_count.png'} <= files
    for name in files:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    with (first / 'runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(r['method'] == 'exhaustive_permutation' for r in rows)
    assert any(r['method'] == 'oracle_tail_permutation' for r in rows)
    assert {r['true_null'] for r in rows} == {'True', 'False'}
