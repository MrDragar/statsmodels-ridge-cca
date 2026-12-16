"""Gaussian paired data with prespecified population canonical correlations."""

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticCCAData:
    """Paired observations and their exact population cross-covariance."""

    x: np.ndarray
    y: np.ndarray
    correlations: np.ndarray
    x_weights: np.ndarray
    y_weights: np.ndarray
    cov_xy: np.ndarray
    cov_xx: np.ndarray
    cov_yy: np.ndarray
    x_population_basis: np.ndarray
    y_population_basis: np.ndarray


def make_cca_data(n, p, q, correlations, rng=None, *, structure='factor',
                  latent_rank=5, factor_variance=9.):
    """Generate Gaussian CCA data with exact population correlations.

    X=sqrt(v)*Zx*Ux.T+Ex and Y=sqrt(v)*Zy*Uy.T+Ey, with orthonormal
    loadings and independent unit-variance noise. Marginal covariances are
    I+v*U*U.T. Coupling the first k latent coordinates at rho*(1+v)/v
    makes the observed population canonical correlations exactly rho.
    The same marginal factor structure is used under the global null.

    Parameters
    ----------
    n, p, q : int
        Number of paired observations and feature counts in each view.
    correlations : array_like
        Nonincreasing population canonical correlations in [0, 1).
        An empty sequence generates the global null.
    rng : int or numpy.random.Generator, optional
        Seed or local random generator. Global NumPy state is not modified.
    structure : {'factor'}
        Identifies the latent-factor model in saved experiment configurations.
    latent_rank : int
        Number of within-view factors, including linked and unlinked factors.
    factor_variance : float
        Added variance in each factor direction, over noise variance one.
        Factor correlations must be strictly below factor_variance/(1+factor_variance).

    Returns
    -------
    SyntheticCCAData
        Observations, population correlations, canonical directions and
        all three population covariance blocks. ``x_population_basis`` and
        ``y_population_basis`` retain all latent factor directions normalized
        to population variance one, including unlinked factors. They are
        diagnostic oracle information and must not enter any fitted method.
    """
    for value, minimum in [(n, 2), (p, 1), (q, 1)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError("n must be at least 2; p and q must be positive integers")
    rho = np.asarray(correlations, dtype=float)
    if (rho.ndim != 1 or len(rho) > min(p, q) or not np.isfinite(rho).all()
            or np.any(rho < 0) or np.any(rho >= 1) or np.any(np.diff(rho) > 0)):
        raise ValueError("correlations must be finite, nonincreasing, in [0, 1), and fit both views")
    if structure != 'factor':
        raise ValueError("Only the factor model is supported")
    if (isinstance(latent_rank, (bool, np.bool_))
            or not isinstance(latent_rank, (int, np.integer))
            or not len(rho) <= latent_rank <= min(p, q) or latent_rank < 1):
        raise ValueError('latent_rank must fit both views and contain every linked factor')
    if not np.isfinite(factor_variance) or factor_variance <= 0:
        raise ValueError('factor_variance must be finite and positive')
    if np.any(rho >= factor_variance / (1 + factor_variance)):
        raise ValueError('Requested correlation exceeds the factor signal-to-noise limit')
    generator = np.random.default_rng(rng)
    qx = np.linalg.qr(generator.standard_normal((p, p)))[0]
    qy = np.linalg.qr(generator.standard_normal((q, q)))[0]
    zx = generator.standard_normal((n, p))
    zy = generator.standard_normal((n, q))
    k = len(rho)
    ux, uy = qx[:, :latent_rank], qy[:, :latent_rank]
    latent_rho = rho * (1 + factor_variance) / factor_variance
    zy[:, :k] = zx[:, :k] * latent_rho + zy[:, :k] * np.sqrt(1 - latent_rho ** 2)
    x = np.sqrt(factor_variance) * zx[:, :latent_rank] @ ux.T + generator.standard_normal((n, p))
    y = np.sqrt(factor_variance) * zy[:, :latent_rank] @ uy.T + generator.standard_normal((n, q))
    cov_xx = np.eye(p) + factor_variance * ux @ ux.T
    cov_yy = np.eye(q) + factor_variance * uy @ uy.T
    ax, ay = qx[:, :k] / np.sqrt(1 + factor_variance), qy[:, :k] / np.sqrt(1 + factor_variance)
    cov_xy = (qx[:, :k] * (rho * (1 + factor_variance))) @ qy[:, :k].T
    return SyntheticCCAData(x, y, rho.copy(), ax, ay, cov_xy, cov_xx, cov_yy,
                            ux / np.sqrt(1 + factor_variance),
                            uy / np.sqrt(1 + factor_variance))
