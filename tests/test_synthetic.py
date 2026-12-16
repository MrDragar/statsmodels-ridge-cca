import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks.synthetic import make_cca_data


def test_factor_population_has_exact_requested_cca_after_full_whitening():
    from scipy.linalg import fractional_matrix_power

    data = make_cca_data(40, 12, 9, [.8, .5], rng=41,
                         latent_rank=5, factor_variance=9)
    whitened = (fractional_matrix_power(data.cov_xx, -.5) @ data.cov_xy
                @ fractional_matrix_power(data.cov_yy, -.5))
    assert_allclose(np.linalg.svd(whitened, compute_uv=False),
                    [.8, .5, 0, 0, 0, 0, 0, 0, 0], atol=1e-12)
    assert_allclose(np.linalg.eigvalsh(data.cov_xx), [1] * 7 + [10] * 5,
                    atol=1e-12)
    # Full joint covariance must define a valid Gaussian distribution.
    joint = np.block([[data.cov_xx, data.cov_xy], [data.cov_xy.T, data.cov_yy]])
    assert np.linalg.eigvalsh(joint).min() > 0


def test_factor_null_retains_same_within_view_structure():
    null = make_cca_data(30, 8, 6, [], rng=24, latent_rank=3)
    linked = make_cca_data(30, 8, 6, [.8], rng=24, latent_rank=3)
    assert_allclose(null.cov_xx, linked.cov_xx)
    assert_allclose(null.cov_yy, linked.cov_yy)
    assert_array_equal(null.cov_xy, np.zeros((8, 6)))
    assert np.linalg.norm(null.cov_xx - np.eye(8)) > 1


def test_factor_samples_recover_planted_correlations_and_marginal_covariance():
    data = make_cca_data(60000, 5, 4, [.8, .5], rng=993,
                         latent_rank=3)
    u, v = data.x @ data.x_weights, data.y @ data.y_weights
    actual = [np.corrcoef(u[:, i], v[:, i])[0, 1] for i in range(2)]
    assert_allclose(actual, [.8, .5], atol=.015)
    for observations, covariance in [(data.x, data.cov_xx), (data.y, data.cov_yy)]:
        relative = np.linalg.norm(np.cov(observations, rowvar=False) - covariance) / np.linalg.norm(covariance)
        assert relative < .025


def test_population_evaluation_uses_marginal_covariances():
    from types import SimpleNamespace

    from benchmarks.methods import Projection
    from benchmarks.run_experiments import evaluate

    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(30, 2)), rng.normal(size=(30, 2))
    data = SimpleNamespace(cov_xx=np.diag([4., 1.]), cov_yy=np.diag([9., 1.]),
                           cov_xy=np.diag([3.6, 0.]), correlations=np.array([.6]),
                           x_weights=np.eye(2)[:, :1], y_weights=np.eye(2)[:, :1])
    model = Projection(np.zeros(2), np.zeros(2), np.eye(2)[:, :1], np.eye(2)[:, :1])
    result = evaluate(model, x, y, data=data)
    assert_allclose(result['population_correlations_of_fitted_projections'], [.6])


def test_reproducibility_and_no_global_rng_mutation():
    state = np.random.get_state()
    a = make_cca_data(20, 6, 4, [0.7], rng=1, latent_rank=3)
    b = make_cca_data(20, 6, 4, [0.7], rng=1, latent_rank=3)
    assert_array_equal(a.x, b.x)
    assert_array_equal(a.y, b.y)
    assert_array_equal(np.random.get_state()[1], state[1])


@pytest.mark.parametrize('n,p,q,rhos', [
    (1, 4, 3, []), (10, 0, 3, []), (10, 4, 3, [-0.1]),
    (10, 4, 3, [1.1]), (10, 4, 3, [np.nan]),
    (10, 2, 3, [0.8, 0.6, 0.4]), (10, 4, 3, [0.3, 0.8]), (10, 6, 5, [.95]),
])
def test_invalid_population_configuration(n, p, q, rhos):
    with pytest.raises(ValueError):
        make_cca_data(n, p, q, rhos, rng=1, latent_rank=min(3, p, q))
