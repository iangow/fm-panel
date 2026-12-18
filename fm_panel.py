"""Monte Carlo for the FM slope in the balanced era_pl teaching panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from era_pl import get_got_data
from scipy.stats import norm, t


def panel_arrays(data: pl.DataFrame | pl.LazyFrame, n: int, periods: int):
    """Extract aligned firm-by-year matrices from one get_got_data draw."""
    frame = data.select("firm", "year", "x", "y").sort("firm", "year")
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    firms = frame["firm"].to_numpy().reshape(n, periods)
    years = frame["year"].to_numpy().reshape(n, periods)
    if not (
        (firms == np.arange(n)[:, None]).all() and (years == np.arange(periods)).all()
    ):
        raise ValueError("Expected a complete zero-based firm-by-year panel.")
    return tuple(frame[col].to_numpy().reshape(n, periods) for col in ("x", "y"))


def annual_fit(x, y):
    """Return yearly slopes, firm contributions and normalized squared x."""
    z = x - x.mean(axis=0)
    v = y - y.mean(axis=0)
    s = (z * z).sum(axis=0)
    if np.any(s == 0):
        raise ValueError("Every year needs cross-sectional variation in x.")
    b = (z * v).sum(axis=0) / s
    g = z * (v - z * b) / s
    return b, g, z * z / s


def pooled_nw(x, y):
    """GOT's pooled OLS slope and Bartlett variance with L = T - 1."""
    z = x - x.mean()
    v = y - y.mean()
    s = (z * z).sum()
    beta = (z * v).sum() / s
    score = z * (v - beta * z) / s
    time = np.arange(x.shape[1])
    weights = 1 - np.abs(time[:, None] - time) / len(time)
    var = (weights * (score.T @ score)).sum() * x.size / (x.size - 2)
    return {"estimate": beta, "Pooled NW(T-1)": var}


def variances(b, g, shares):
    """Variance estimates for the same equally weighted average slope."""
    n, periods = g.shape
    cr1 = n / (n - 1) * (n * periods - 1) / (n * periods - 2 * periods)
    d = b - b.mean()
    denom = periods * (periods - 1)
    c = g.T @ g
    lag = np.abs(np.subtract.outer(np.arange(periods), np.arange(periods)))
    w = g + shares * d
    off_w = np.square(w.sum(axis=1)).sum() - np.square(w).sum()
    nw = (c * (1 - lag / periods)).sum() / periods**2
    return {
        "FM-t": (d @ d) / denom,
        "FM-NW(1)": (d @ d + d[1:] @ d[:-1]) / denom,
        "Firm NW(1)": (np.trace(c) + c.diagonal(1).sum()) / periods**2,
        "Firm NW(T-1)": nw,
        "Firm NW(T-1) adjusted": nw * n / (n - 2),
        "Firm cluster": c.sum() / periods**2,
        "Firm cluster (CR1)": cr1 * c.sum() / periods**2,
        "WLS two-way": (d @ d + off_w) / denom,
        "FM + firm covariances": (d @ d + c.sum() - np.trace(c)) / denom,
    }


def simulate(n, periods, rho, draws, seed):
    """Use the same generated observations for every method in each draw."""
    base, extra = np.random.SeedSequence([seed, n, periods, int(100 * rho)]).spawn(2)
    rng = np.random.default_rng(base)
    shocks = np.random.default_rng(extra)
    scenarios = {"Additive": [], "Pooled": []}
    if (n, periods, rho) == (500, 10, 0.5):
        scenarios.update({"IID slope": [], "AR slope": []})
        lag = np.abs(np.subtract.outer(np.arange(periods), np.arange(periods)))
        root = np.linalg.cholesky(0.8**lag)

    for _ in range(draws):
        data = get_got_data(
            rng, N=n, T=periods, Xvol=0.75, Evol=0.75, rho_X=rho, rho_E=rho
        )
        x, y = panel_arrays(data, n, periods)
        scenarios["Pooled"].append(pooled_nw(x, y))
        b, g, shares = annual_fit(x, y)
        cases = {"Additive": b}
        if "IID slope" in scenarios:
            # Adding delta_t * x_it to y changes b_t by delta_t and leaves
            # the fully interacted residuals and hence g exactly unchanged.
            delta = 0.05 * shocks.standard_normal(periods)
            cases.update({"IID slope": b + delta, "AR slope": b + root @ delta})
        for case, slopes in cases.items():
            scenarios[case].append(
                {"estimate": slopes.mean(), **variances(slopes, g, shares)}
            )

    rows = []
    for case, samples in scenarios.items():
        values = pl.DataFrame(samples)
        estimates = values["estimate"].to_numpy()
        error = abs(estimates - 1)
        for method in values.columns[1:]:
            var = values[method].to_numpy()
            valid = var > 0
            se = np.sqrt(var[valid])
            stat = error[valid] / se
            # Keep the common normal comparison separate from the t tests.
            df = n - 1 if method.startswith("Firm") else periods - 1
            if case == "Pooled":
                df = n * periods - 2
            rows.append(
                dict(
                    n=n,
                    periods=periods,
                    rho=rho,
                    case=case,
                    method=method,
                    draws=draws,
                    seed=seed,
                    invalid=int((~valid).sum()),
                    mean=estimates.mean(),
                    sd=estimates.std(ddof=1),
                    mean_se=se.mean(),
                    mean_var=var.mean(),
                    df=df,
                    z_01=(stat > norm.ppf(0.995)).mean(),
                    z_05=(stat > norm.ppf(0.975)).mean(),
                    t_01=(stat > t.ppf(0.995, df)).mean(),
                    t_05=(stat > t.ppf(0.975, df)).mean(),
                )
            )
    return rows


def run(draws=10_000, seed=20261217, workers=1):
    """Generate a summary table, with reproducible streams per design."""
    designs = product(((500, 10), (200, 40)), (0.0, 0.5, 0.8))
    jobs = [(n, periods, rho, draws, seed) for (n, periods), rho in designs]
    if workers == 1:
        results = [simulate(*args) for args in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(simulate, *args) for args in jobs]
            results = [task.result() for task in tasks]
    return pl.DataFrame([row for result in results for row in result])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    output = Path(__file__).with_name("simulation.csv")
    run(**vars(args)).write_csv(output)
    print(output)
