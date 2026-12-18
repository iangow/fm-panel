"""Two-way clustered WLS for a chosen Fama-MacBeth coefficient."""

import numpy as np
from statsmodels.regression.linear_model import WLS
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups


def fm_cl2(y, X, firm, period, target):
    """Return the FM estimate and CL-2 standard error for X[:, target].

    Pass complete observations only, with at most one row per firm and period.
    Include an explicit constant in X if the cross-sections have an intercept.
    Each period must identify all coefficients. The panel may be unbalanced.

    Give all columns except the target a separate coefficient in each period.
    Absorb those controls before fitting the weighted common coefficient.
    Count the absorbed coefficients in the finite-sample adjustment.
    The result is for one coefficient. Separate fits do not give joint tests.
    """
    x = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or not 0 <= target < x.shape[1]:
        raise ValueError(
            "Supply a response vector, a design matrix and a column index."
        )
    n, p = x.shape
    if any(np.shape(a) != (n,) for a in (y, firm, period)):
        raise ValueError("The input row counts must agree.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Exclude missing observations before fitting.")
    _, i = np.unique(firm, return_inverse=True)
    dates, t = np.unique(period, return_inverse=True)
    if len(dates) < 2 or len(np.unique(i)) < 2:
        raise ValueError("Each dimension must have at least two clusters.")
    if np.unique(i * len(dates) + t).size != n:
        raise ValueError("Expected distinct firm-period pairs.")
    k = 1 + len(dates) * (p - 1)
    if n <= k:
        raise ValueError("No residual degrees of freedom.")
    controls = np.delete(x, target, axis=1)
    partial = np.column_stack((x[:, target], y))
    weights = np.empty(n)
    order = np.argsort(t, kind="stable")
    for rows in np.split(order, np.cumsum(np.bincount(t))[:-1]):
        if np.linalg.matrix_rank(x[rows]) < p:
            raise ValueError("A period has a rank-deficient design.")
        if p > 1:
            other = controls[rows]
            partial[rows] -= (
                other @ np.linalg.lstsq(other, partial[rows], rcond=None)[0]
            )
        z = partial[rows, 0]
        weights[rows] = 1 / (z @ z)
    fit = WLS(partial[:, 1], partial[:, :1], weights=weights).fit()
    covariance = cov_cluster_2groups(fit, i, t, use_correction=True)[0]
    # statsmodels sees one column. Count the absorbed period-specific controls.
    variance = covariance[0, 0] * (n - 1) / (n - k)
    if variance < 0:
        raise ValueError("The two-way variance is negative.")
    return float(fit.params[0]), float(np.sqrt(variance))


def verify_multivariate():
    """Check all three targets on an unbalanced panel against explicit WLS."""
    rng = np.random.default_rng(9845)
    firm, period = np.indices((80, 12)).reshape(2, -1)
    keep = rng.random(firm.size) > 0.2
    firm, period = firm[keep], period[keep]
    x1 = rng.normal(size=firm.size) * (period + 1) ** 0.5
    x2 = 0.4 * x1 + rng.normal(size=firm.size)
    X = np.column_stack((np.ones(firm.size), x1, x2))
    y = X @ [0.7, -0.2, 1.1] + rng.normal(size=firm.size)
    rows = [period == j for j in np.unique(period)]
    fm = np.mean([np.linalg.lstsq(X[r], y[r], rcond=None)[0] for r in rows], axis=0)
    for j in range(X.shape[1]):
        b, se = fm_cl2(y, X, firm, period, j)
        other = np.delete(X, j, axis=1)
        full = np.column_stack([X[:, j]] + [other * r[:, None] for r in rows])
        # The jth diagonal element of the inverse cross-product gives 1/S_t.
        weights = np.empty(len(y))
        for r in rows:
            weights[r] = np.linalg.inv(X[r].T @ X[r])[j, j]
        fit = WLS(y, full, weights=weights).fit()
        var = cov_cluster_2groups(fit, firm, period, use_correction=True)[0][0, 0]
        np.testing.assert_allclose(
            [b, b, se**2], [fm[j], fit.params[0], var], atol=1e-12, rtol=0
        )


if __name__ == "__main__":
    verify_multivariate()
    print(
        "Intercept and both slopes agree with separate cross-sections and explicit WLS."
    )
