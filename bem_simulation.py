"""Calibrate the 600-period experiment to the monthly BEM replications."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter
from scipy.stats import norm, t

from firm_note import N, G, fit

HERE = Path(__file__).resolve().parent
T = 600
SHARE = 0.25
METHODS = ["FM-t", "FM-NW(6)", "Firm(6)", "FM-NW(39)", "Firm(39)", "CL-2 (WLS)"]
SEED = 1337985


def ar1(innovations, rho):
    """Stationary AR(1) with unit variance, including at the initial date."""
    if rho == 0:
        return innovations
    innovations[:, 1:] *= np.sqrt(1 - rho**2)
    return lfilter([1.0], [1.0, -rho], innovations, axis=1)


def firm_error_ar(rho_e):
    # After cross-sectional demeaning, a stock's firm and industry components
    # have variances proportional to A and B. Industry errors are serially iid.
    a = (1 - SHARE) * (1 - 1 / N)
    b = SHARE * (1 - 1 / G)
    return rho_e * (a + b) / a


def draw(rng, rho_x, rho_e):
    """Match the population lag-one correlations of the demeaned variables.

    A common time effect would vanish on demeaning. Units are normalized
    after omitting that effect. X innovations are independent of errors.
    """

    def variable(firm_ar, industry_ar):
        f = ar1(rng.standard_normal((N, T)), firm_ar)
        g = ar1(rng.standard_normal((G, T)), industry_ar)
        return np.sqrt(1 - SHARE) * f + np.sqrt(SHARE) * np.repeat(g, N // G, axis=0)

    x = variable(rho_x, rho_x)
    e = variable(firm_error_ar(rho_e), 0.0)
    return x, x + e


def summarize(signal, periods, slope, variances, null):
    """Compare the same samples using a common cutoff for each method."""
    rows = []
    for name, v in variances.items():
        v = np.asarray(v)
        valid = np.isfinite(v) & (v > 0)
        se = np.sqrt(v[valid])
        test = np.abs(slope[valid] - null) / se
        reject = test > t.ppf(0.975, periods - 1)
        rows.append(
            dict(
                signal=signal,
                periods=periods,
                method=name,
                draws=slope.size,
                invalid=int((~valid).sum()),
                null=null,
                mean=slope.mean(),
                sd=slope.std(ddof=1),
                mean_se=se.mean(),
                t05=reject.mean(),
                z05=(test > norm.ppf(0.975)).mean(),
                t01=(test > t.ppf(0.995, periods - 1)).mean(),
                z01=(test > norm.ppf(0.995)).mean(),
            )
        )
    return rows


def simulate(signal, rho_x, rho_e, draws):
    # Reuse the innovation stream across calibrations to isolate the AR choices.
    rng = np.random.default_rng(SEED)
    slope = np.empty(draws)
    slope_rho = np.empty(draws)
    variances = {m: np.empty(draws) for m in METHODS}
    for j in range(draws):
        x, y = draw(rng, rho_x, rho_e)
        slope[j], v, _ = fit(x, y)
        z = x - x.mean(axis=0)
        b = np.einsum("it,it->t", z, y) / np.einsum("it,it->t", z, z)
        if abs(b.mean() - slope[j]) > 1e-12:
            raise ArithmeticError("Monthly slopes and FM estimate disagree.")
        slope_rho[j] = np.corrcoef(b[:-1], b[1:])[0, 1]
        for method in METHODS:
            variances[method][j] = v[method]
    print("Completed", signal, draws, flush=True)
    rows = summarize(signal, T, slope, variances, 1.0)
    for row in rows:
        row.update(rho_x=rho_x, rho_e=rho_e, firm_error_ar=firm_error_ar(rho_e))
        row.update(mean_rho_b=slope_rho.mean(), sd_rho_b=slope_rho.std(ddof=1))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--inputs", type=Path, default=HERE / "bem_monthly.csv")
    args = parser.parse_args()
    inputs = pl.read_csv(args.inputs).select("signal", "rho_x", "rho_e")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(simulate, *row, args.draws) for row in inputs.iter_rows()]
        out = [r for job in jobs for r in job.result()]
    pl.DataFrame(out).write_csv(HERE / "bem_simulation.csv")
