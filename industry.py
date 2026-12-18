"""Constant-slope Fama–MacBeth simulations with industry-year shocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from era_pl import get_got_data
from scipy.stats import norm, t

from fm_panel import annual_fit, panel_arrays

# Firms, years, industries, firm persistence. Each row uses the same firm
# histories across all its industry specifications.
DESIGNS = [
    (500, 10, 50, 0.5),
    (500, 10, 50, 0.0),
    (500, 10, 50, 0.8),
    (500, 10, 25, 0.5),
    (200, 40, 20, 0.5),
]
SEED = 20261218
LOADING = 0.75


def draw(rng, n, periods, rho):
    """Use the chapter generator for either firms or industries."""
    data = get_got_data(
        rng, N=n, T=periods, Xvol=LOADING, Evol=LOADING, rho_X=rho, rho_E=rho
    )
    return panel_arrays(data, n, periods)


def mix(firms, industries, share):
    """Combine independent panels with the same slope and innovation loadings."""
    n, periods = firms[0].shape
    groups = industries[0].shape[0]
    if n % groups or industries[0].shape[1] != periods or not 0 <= share <= 1:
        raise ValueError(
            "Expected balanced, equal-sized industries and share in [0,1]."
        )
    return tuple(
        np.sqrt(1 - share) * firm
        + np.sqrt(share) * np.repeat(industry, n // groups, axis=0)
        for firm, industry in zip(firms, industries, strict=True)
    )


def totals(values, groups):
    """Sum over firms in consecutive equal-sized industries within each year."""
    return values.reshape(groups, -1, values.shape[1]).sum(axis=1)


def exact_covariance(x, groups, share, rho_f, rho_g):
    """Conditional covariance of the annual slopes, for validation only."""
    z = x - x.mean(axis=0)
    a = z / (z * z).sum(axis=0)
    ag = totals(a, groups)
    times = np.arange(x.shape[1])
    lag = np.abs(times[:, None] - times)
    return (1 - LOADING**2) * (
        (1 - share) * (a.T @ a) * rho_f**lag + share * (ag.T @ ag) * rho_g**lag
    )


def estimates(x, y, groups):
    """All feasible estimates use only x, y and the industry membership."""
    n, periods = x.shape
    slopes, score, shares = annual_fit(x, y)
    d = slopes - slopes.mean()
    denom = periods * (periods - 1)
    fm = (d @ d) / denom
    times = np.arange(periods)
    lag = np.abs(times[:, None] - times)
    bartlett = 1 - lag / periods
    firm = score.T @ score
    grouped = totals(score, groups)
    industry = grouped.T @ grouped
    small = (n * periods - 1) / (n * periods - 2 * periods)
    result = {
        "FM-t": fm,
        "FM-NW(1)": (d @ d + d[1:] @ d[:-1]) / denom,
        "FM-NW(T-1)": (d @ bartlett @ d) / denom,
        "Firm NW(T-1)": (firm * bartlett).sum() / periods**2 * n / (n - 2),
        "Firm cluster": firm.sum() / periods**2 * small * n / (n - 1),
        "Industry cluster": industry.sum() / periods**2 * small * groups / (groups - 1),
    }
    # Keep FM-t intact. Only the terms pairing DIFFERENT years are replaced.
    for label, cov in (("firm", firm), ("industry", industry)):
        off = cov.sum() - np.trace(cov)
        result[f"FM + {label} NW(1)"] = fm + cov.diagonal(1).sum() / denom
        result[f"FM + {label} NW(T-1)"] = (
            fm + ((cov * bartlett).sum() - np.trace(cov)) / denom
        )
        result[f"FM + {label} all"] = fm + off / denom
    # A scale-free alternative uses the panel only for the ratio of
    # the target variance to the expected FM-t variance.
    for label, cov in (("NW(T-1)", industry * bartlett), ("all", industry)):
        ratio = (periods - 1) * cov.sum() / (periods * np.trace(cov) - cov.sum())
        result[f"FM scaled {label}"] = fm * ratio
    w = totals(score + shares * d, groups)
    result["WLS industry and year"] = (
        fm + (np.square(w.sum(axis=1)).sum() - np.square(w).sum()) / denom
    )
    return slopes.mean(), result


def simulate(design, draws, seed):
    n, periods, groups, rho_f = design
    # Equal seeds for industry streams match their innovations across rho_g.
    # The industry stream is independent of the firm stream.
    seeds = np.random.SeedSequence([seed, n, periods, groups]).spawn(2)
    firm_rng = np.random.default_rng(seeds[0])
    industry_rngs = {rho: np.random.default_rng(seeds[1]) for rho in (0.0, 0.5, 0.8)}
    samples = {}
    for _ in range(draws):
        firms = draw(firm_rng, n, periods, rho_f)
        for rho_g, rng in industry_rngs.items():
            industries = draw(rng, groups, periods, rho_g)
            for share in (0.0, 0.25, 0.5) if rho_g == 0 else (0.25, 0.5):
                x, y = mix(firms, industries, share)
                b, vals = estimates(x, y, groups)
                omega = exact_covariance(x, groups, share, rho_f, rho_g)
                vals["Known variance"] = omega.sum() / periods**2
                vals["FM + known covariances"] = vals["FM-t"] + (
                    omega.sum() - np.trace(omega)
                ) / (periods * (periods - 1))
                samples.setdefault((share, rho_g), []).append({"estimate": b, **vals})

    rows = []
    for (share, rho_g), records in samples.items():
        sample = pl.DataFrame(records)
        b = sample["estimate"].to_numpy()
        for method in sample.columns[1:]:
            var = sample[method].to_numpy()
            valid = np.isfinite(var) & (var > 0)
            se = np.sqrt(var[valid])
            stat = np.abs(b[valid] - 1) / se
            df = {
                "Firm cluster": n - 1,
                "Firm NW(T-1)": n - 1,
                "Industry cluster": groups - 1,
            }.get(method, periods - 1)
            rows.append(
                dict(
                    n=n,
                    periods=periods,
                    groups=groups,
                    rho_f=rho_f,
                    share=share,
                    rho_g=rho_g,
                    method=method,
                    seed=seed,
                    draws=draws,
                    invalid=int((~valid).sum()),
                    mean=b.mean(),
                    sd=b.std(ddof=1),
                    mean_se=se.mean(),
                    mean_var=var.mean(),
                    rms_true_se=np.sqrt(sample["Known variance"].mean()),
                    df=df,
                    t_05=(stat > t.ppf(0.975, df)).mean(),
                    t_01=(stat > t.ppf(0.995, df)).mean(),
                    z_05=(stat > norm.ppf(0.975)).mean(),
                    z_01=(stat > norm.ppf(0.995)).mean(),
                )
            )
    return rows


def run(draws=10_000, seed=SEED, workers=1):
    if workers == 1:
        results = [simulate(design, draws, seed) for design in DESIGNS]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(simulate, design, draws, seed) for design in DESIGNS]
            results = [task.result() for task in tasks]
    return pl.DataFrame([row for result in results for row in result])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    output = Path(__file__).with_name("industry.csv")
    run(**vars(parser.parse_args())).write_csv(output)
    print(output)
