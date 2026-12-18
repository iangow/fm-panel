"""Compare coefficient and matched-firm lag products with identical bandwidths.

Run from the project's Python environment. The standalone simulator uses the
innovation order of era_pl.get_got_data and checks it against that function.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter
from scipy.stats import norm, t

N, G = 500, 50
PERIODS = (40, 600)
LOADING = 0.75
SEED = 20261218
# Firm persistence, industry variance share, industry persistence
DESIGNS = [(r, 0.25, 0.0) for r in (0.0, 0.5, 0.8)] + [
    (0.5, 0.5, r) for r in (0.0, 0.5, 0.8)
]


def generate(rng, n, periods, rho):
    """Vectorized Chapter 5 draw, returning matrices of x and y by firm."""
    u = rng.standard_normal((n + 1, 2, periods))
    v = LOADING * u[0] + np.sqrt(1 - LOADING**2) * u[1:]
    if rho:
        v[:, :, 1:] *= np.sqrt(1 - rho**2)
        v = lfilter([1.0], [1.0, -rho], v, axis=-1)
    return v[:, 0], v[:, 0] + v[:, 1]


def combined(streams, periods, design, draw=generate):
    rho, share, rho_g = design
    firms = draw(streams[0], N, periods, rho)
    industries = draw(streams[1], G, periods, rho_g)
    return tuple(
        np.sqrt(1 - share) * f + np.sqrt(share) * np.repeat(g, N // G, axis=0)
        for f, g in zip(firms, industries, strict=True)
    )


def streams_for(periods):
    seed = np.random.SeedSequence([SEED, N, periods, G])
    return [np.random.default_rng(s) for s in seed.spawn(2)]


def squares(a):
    return np.einsum("it,it->", a, a)


def bartlett(cumulative, length):
    """Sum squared rolling totals, including both partial windows at the edges.

    Dividing by the window width gives the Bartlett quadratic form with
    bandwidth length. Compute each row's contribution separately, then sum.
    """
    width = length + 1
    left = cumulative[:, :width]
    full = cumulative[:, width:] - cumulative[:, :-width]
    right = cumulative[:, -1:] - cumulative[:, -width:-1]
    return (squares(left) + squares(full) + squares(right)) / width


def lags(periods):
    return sorted({1, 6, 39, periods - 1})


def weighted_cl2(z, v, s):
    """Common-slope WLS on period-demeaned x and y, clustered by firm and time.

    Rows are firms and columns are periods in the balanced panel.
    Weights are 1/s_t, where s_t is the within-period sum of squares of x.
    Count the absorbed period intercepts in GOT's finite-sample factors.
    """
    firms, periods = z.shape
    n, k = z.size, periods + 1
    weighted_x = z / s
    bread = 1 / np.einsum("it,it->", weighted_x, z)
    slope = bread * np.einsum("it,it->", weighted_x, v)
    score = weighted_x * (v - slope * z)
    by_firm = (score.sum(axis=1) ** 2).sum()
    by_time = (score.sum(axis=0) ** 2).sum()
    intersection = squares(score)

    def correction(groups):
        return (n - 1) / (n - k) * groups / (groups - 1)

    variance = bread**2 * (
        correction(firms) * by_firm
        + correction(periods) * by_time
        - correction(n) * intersection
    )
    # Retain the common scaling from the original note to isolate the
    # difference between the WLS residuals and the cross-sectional residuals.
    scaled = bread**2 * (by_firm + by_time - intersection) * periods / (periods - 1)
    return slope, variance, scaled


def fit(x, y):
    """Estimate an equal-weighted slope and its variances without group labels."""
    periods = x.shape[1]
    z = x - x.mean(axis=0)
    v = y - y.mean(axis=0)
    s = np.einsum("it,it->t", z, z)
    b = np.einsum("it,it->t", z, v) / s
    q = z * (v - b * z) / s
    d = b - b.mean()
    denom = periods * (periods - 1)
    fm = (d @ d) / denom
    out = {"FM-t": fm}
    cum_d = d.cumsum()[None, :]
    cum_q = q.cumsum(axis=1)
    diag = squares(q)
    for length in lags(periods):
        out[f"FM-NW({length})"] = bartlett(cum_d, length) / denom
        # Subtract the within-year term, retaining the whole FM-t variance.
        out[f"Firm({length})"] = fm + (bartlett(cum_q, length) - diag) / denom
    end = cum_q[:, -1]
    out["Firm(all)"] = fm + (end @ end - diag) / denom
    pooled, out["CL-2 (WLS)"], out["WLS two-way"] = weighted_cl2(z, v, s)
    if abs(pooled - b.mean()) > 1e-12:
        raise ArithmeticError("WLS and the average cross-sectional slope differ.")
    return b.mean(), out, q


def diagnostic(var, q):
    """Only this diagnostic receives the industry partition."""
    periods = q.shape[1]
    grouped = q.reshape(G, N // G, periods).sum(axis=1)
    cumulative = grouped.cumsum(axis=1)
    diag = squares(grouped)
    denom = periods * (periods - 1)
    return {
        f"Industry({length})": var["FM-t"]
        + (bartlett(cumulative, length) - diag) / denom
        for length in lags(periods)
    }


def verify():
    """Check the simulator and each variance formula against direct calculations."""
    from era_pl import get_got_data
    import statspai as sp

    def direct(rng, n, periods, rho):
        data = get_got_data(
            rng, N=n, T=periods, Xvol=LOADING, Evol=LOADING, rho_X=rho, rho_E=rho
        ).sort("firm", "year")
        return tuple(data[c].to_numpy().reshape(n, periods) for c in ("x", "y"))

    def check(a, b):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

    for periods, design in [(n, d) for n in PERIODS for d in (DESIGNS[2], DESIGNS[-1])]:
        x, y = combined(streams_for(periods), periods, design)
        check((x, y), combined(streams_for(periods), periods, design, direct))
        coef, var, scores = fit(x, y)
        z = x - x.mean(axis=0)
        v = y - y.mean(axis=0)
        s = (z * z).sum(axis=0)
        slopes = (z * v).sum(axis=0) / s
        q = z * (v - z * slopes) / s
        cov = q.T @ q
        time = np.arange(periods)
        lag = np.abs(time[:, None] - time)
        ind = q.reshape(G, N // G, periods).sum(axis=1)
        ind_cov = ind.T @ ind
        ind_var = diagnostic(var, scores)
        for L in [*lags(periods), np.inf]:
            label = "all" if np.isinf(L) else str(L)
            w = np.maximum(1 - lag / (L + 1), 0)
            if np.isfinite(L):
                d = slopes - slopes.mean()
                check(var[f"FM-NW({label})"], (d @ w @ d) / (periods * (periods - 1)))
                np.fill_diagonal(w, 0)
                check(
                    ind_var[f"Industry({label})"],
                    slopes.var(ddof=1) / periods
                    + (w * ind_cov).sum() / (periods * (periods - 1)),
                )
            else:
                np.fill_diagonal(w, 0)
            check(
                var[f"Firm({label})"],
                slopes.var(ddof=1) / periods
                + (w * cov).sum() / (periods * (periods - 1)),
            )
        check(q, scores)
        check(coef, slopes.mean())
        from statsmodels.regression.linear_model import WLS
        from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

        year = np.tile(time, N)
        firm = np.repeat(np.arange(N), periods)
        # Absorb the year intercepts to avoid constructing a large dummy matrix.
        wls = WLS(v.ravel(), z.ravel()[:, None], weights=1 / s[year]).fit()
        two_way = cov_cluster_2groups(wls, firm, year, use_correction=False)[0]
        check(wls.params[-1], coef)
        check(var["WLS two-way"], two_way[-1, -1] * periods / (periods - 1))
        # The absorbed fit counts one parameter. Restore the T intercepts in
        # the common residual degrees-of-freedom factor of the corrected fit.
        corrected = cov_cluster_2groups(wls, firm, year, use_correction=True)[0]
        n = x.size
        check(var["CL-2 (WLS)"], corrected[0, 0] * (n - 1) / (n - periods - 1))
        if periods == 40:
            # With the full design matrix, no additional factor is needed.
            full = WLS(
                y.ravel(),
                np.column_stack((np.eye(periods)[year], x.ravel())),
                weights=1 / s[year],
            ).fit()
            direct_cl2 = cov_cluster_2groups(full, firm, year, use_correction=True)[0]
            check(full.params[-1], coef)
            check(direct_cl2[-1, -1], var["CL-2 (WLS)"])
        if design == DESIGNS[2]:
            frame = pl.DataFrame(dict(x=x.ravel(), y=y.ravel(), year=year))
            for L in [0, *lags(periods)]:
                method = f"FM-NW({L})" if L else "FM-t"
                model = sp.fama_macbeth("y ~ x", data=frame, time="year", lags=L)
                check(model.params["x"], coef)
                check(model.std_errors["x"] ** 2, var[method])


def simulate(periods, design, draws):
    rho, share, rho_g = design
    streams = streams_for(periods)
    samples = []
    for _ in range(draws):
        coef, variances, q = fit(*combined(streams, periods, design))
        variances.update(diagnostic(variances, q))
        samples.append({"slope": coef, **variances})
    values = pl.DataFrame(samples)
    slope = values["slope"].to_numpy()
    rows = []
    # Pair rejections on the same draw when comparing sources at a fixed lag.
    reference = {}
    for method in values.columns[1:]:
        var = values[method].to_numpy()
        positive = np.isfinite(var) & (var > 0)
        se = np.sqrt(var[positive])
        stat = abs(slope[positive] - 1) / se
        reject = stat > t.ppf(0.975, periods - 1)
        diff, mcse = None, None
        if method.startswith("FM-NW"):
            reference[method[5:]] = (positive, reject)
        elif method.startswith("Firm(") and method != "Firm(all)":
            mask, other = reference[method[4:]]
            if np.array_equal(mask, positive):
                pair = other.astype(float) - reject
                diff, mcse = pair.mean(), pair.std(ddof=1) / np.sqrt(len(pair))
        rows.append(
            dict(
                periods=periods,
                rho=rho,
                share=share,
                rho_g=rho_g,
                method=method,
                draws=draws,
                invalid=int((~positive).sum()),
                mean=slope.mean(),
                sd=slope.std(ddof=1),
                mean_se=se.mean(),
                mean_var=var.mean(),
                t05=reject.mean(),
                gap=diff,
                gap_mcse=mcse,
                t01=(stat > t.ppf(0.995, periods - 1)).mean(),
                z05=(stat > norm.ppf(0.975)).mean(),
                z01=(stat > norm.ppf(0.995)).mean(),
            )
        )
    print(f"Completed {periods} periods, design {design}, {draws} draws.", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    verify()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [
            pool.submit(simulate, periods, design, args.draws)
            for periods in PERIODS
            for design in DESIGNS
        ]
        rows = [row for task in tasks for row in task.result()]
    pl.DataFrame(rows).write_csv(Path(__file__).with_name("firm_note.csv"))
