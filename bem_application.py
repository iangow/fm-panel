"""Monthly stock return applications. Run from the eap_py repository root."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.stats import t as student

from bem_simulation import METHODS, summarize

HERE = Path(__file__).resolve().parent
KEYS = ["permno", "month"]
SIGNALS = ["beta", "log_cap", "bm", "mom", "rev"]


def build_panel():
    """Rebuild the companion's monthly samples without exporting stock data."""
    from eap_pl import build_bm, build_momentum, build_sizes, monthly_panel
    from era_pl import load_parquet

    first, last = pl.date(1963, 6, 1), pl.date(2012, 11, 1)
    sizes = build_sizes().select(*KEYS, "common", "cap", "log_cap").collect()
    # Chapter 10 uses a different link rule from the controls in Chapters 11-12.
    value = build_bm(
        sizes.lazy(),
        linktypes=("LC", "LU", "LS", "LN"),
        ccm_date=["fiscal_year_end", "december"],
        cusip_fallback=None,
    ).select(*KEYS, "bm")
    control = build_bm(sizes.lazy()).select(*KEYS, bm_control="bm")
    reversal = (
        load_parquet("msf", "crsp")
        .filter(pl.col("date").is_between(first, last.dt.month_end()))
        .select(
            "permno",
            month=pl.col("date").dt.month_start(),
            rev=pl.when(pl.col("ret").is_finite()).then(100 * pl.col("ret")),
        )
    )
    momentum = build_momentum(first, last).select(*KEYS, "mom")
    panel = (
        monthly_panel(
            sizes.lazy().filter(pl.col("common")), first, last, vintage="201406"
        )
        .join(value, on=KEYS, how="left", validate="1:1")
        .join(control, on=KEYS, how="left", validate="1:1")
        .join(momentum.lazy(), on=KEYS, how="left", validate="1:1")
        .join(reversal, on=KEYS, how="left", validate="1:1")
        .select(*KEYS, "excess", *SIGNALS, "bm_control")
        .with_columns(
            pl.col(*SIGNALS, "bm_control").eap.winsorize(prob=0.005).over("month")
        )
        .filter(pl.col("excess").is_finite())
        .sort("month", "permno")
        .collect()
    )
    return panel


def codes(data):
    """Number stocks and consecutive formation months in sorted observations."""
    months = data["month"].to_numpy().astype("datetime64[M]")
    dates, t = np.unique(months, return_inverse=True)
    assert dates[0] == np.datetime64("1963-06") and dates[-1] == np.datetime64(
        "2012-11"
    )
    assert dates.size == 594 and np.all(np.diff(t) >= 0)
    _, i = np.unique(data["permno"].to_numpy(), return_inverse=True)
    return i, t


def center(x, t):
    means = np.bincount(t, x) / np.bincount(t)
    return x - means[t]


def matched_pairs(i, t):
    """Row indices one calendar month apart for the same stock."""
    order = np.lexsort((t, i))
    idx = np.flatnonzero((np.diff(i[order]) == 0) & (np.diff(t[order]) == 1))
    return order[idx], order[idx + 1]


def lag_one(v, a, b):
    return np.corrcoef(v[a], v[b])[0, 1]


def inputs(data, name, controls):
    sample = data.select(*KEYS, "excess", name, *controls).drop_nulls()
    i, t = codes(sample)
    x = sample[name].to_numpy()
    y = sample["excess"].to_numpy()
    z = center(x, t)
    v = center(y, t)
    if controls:
        # Frisch-Waugh-Lovell separately in each formation month.
        other = sample.select(controls).to_numpy()
        starts = np.r_[0, np.cumsum(np.bincount(t))]
        for lo, hi in zip(starts[:-1], starts[1:], strict=True):
            X = other[lo:hi]
            X = X - X.mean(axis=0)
            target = np.column_stack((z[lo:hi], v[lo:hi]))
            partial = target - X @ np.linalg.lstsq(X, target, rcond=None)[0]
            z[lo:hi], v[lo:hi] = partial.T
    s = np.bincount(t, z * z)
    slopes = np.bincount(t, z * v) / s
    e = v - z * slopes[t]
    q = z * e / s[t]
    return i, t, x, y, z, s, slopes, e, q, sample


def diagnostics(name, i, t, x, y, z, slopes, e, q):
    a, b = matched_pairs(i, t)
    return dict(
        signal=name,
        n=len(i),
        periods=len(slopes),
        stocks=i.max() + 1,
        pairs=len(a),
        rho_x=lag_one(center(x, t), a, b),
        rho_partial=lag_one(z, a, b),
        rho_x_raw=lag_one(x, a, b),
        rho_y=lag_one(y, a, b),
        rho_e=lag_one(e, a, b),
        rho_q=lag_one(q, a, b),
        rho_b=np.corrcoef(slopes[:-1], slopes[1:])[0, 1],
        slope=slopes.mean(),
        se_fm=slopes.std(ddof=1) / np.sqrt(len(slopes)),
    )


def moments(i, t, z, s, slopes, q, n_controls):
    """Sufficient statistics for all sign draws. Missing stock-months contribute zero."""
    periods = len(slopes)

    def matrix(values):
        return csr_matrix((values, (i, t)), shape=(int(i.max()) + 1, periods))

    def gram(m):
        return (m.T @ m).toarray()

    d = slopes - slopes.mean()
    h = z * z / s[t]
    w = q + d[t] * h
    # If signs are r_t, a stock's WLS score is r_t w_it - b* h_it.
    W = matrix(w)
    h_sum = np.bincount(i, h)
    return dict(
        d=d,
        q_cross=gram(matrix(q)),
        w_cross=gram(W),
        n=len(i),
        firms=len(h_sum),
        k=periods * (1 + n_controls) + 1,
        w_h=W.T @ h_sum,
        h_h=h_sum @ h_sum,
        wh=np.bincount(t, w * h),
        hh=h @ h,
    )


def estimates(stats, signs):
    """Each row of signs defines an entire sign-randomized panel."""
    d = stats["d"]
    T = len(d)
    n = stats["n"]
    raw = signs * d
    mean = raw.mean(axis=1)
    dev = raw - mean[:, None]
    denom = T * (T - 1)
    ss = np.einsum("ij,ij->i", dev, dev)
    variances = {"FM-t": ss / denom}
    for L in (6, 39):
        series = np.zeros(len(signs))
        matched = np.zeros(len(signs))
        for h in range(1, L + 1):
            weight = 1 - h / (L + 1)
            series += weight * np.einsum("ij,ij->i", dev[:, h:], dev[:, :-h])
            matched += weight * np.einsum(
                "ij,ij,j->i", signs[:, h:], signs[:, :-h], stats["q_cross"].diagonal(h)
            )
        variances[f"FM-NW({L})"] = (ss + 2 * series) / denom
        variances[f"Firm({L})"] = (ss + 2 * matched) / denom

    def c(groups):
        return (n - 1) / (n - stats["k"]) * groups / (groups - 1)

    w = stats["w_cross"]
    firm = (
        np.einsum("ij,ij->i", signs @ w, signs)
        - 2 * mean * (signs @ stats["w_h"])
        + mean**2 * stats["h_h"]
    )
    cell = w.trace() - 2 * mean * (signs @ stats["wh"]) + mean**2 * stats["hh"]
    variances["CL-2 (WLS)"] = (
        c(stats["firms"]) * firm + c(T) * ss - c(n) * cell
    ) / T**2
    return mean, variances


def placebo(name, stats, block, draws):
    """Flip the sign of the characteristic together for all stocks in a block."""
    periods = len(stats["d"])
    rng = np.random.default_rng(np.random.SeedSequence([20261219, block]))
    # Randomize the origin, keeping both partial end blocks. Never wrap dates.
    offset = rng.integers(block, size=(draws, 1))
    ids = (np.arange(periods) + offset) // block
    flips = rng.choice([-1.0, 1.0], size=(draws, ids.max() + 1))
    signs = np.take_along_axis(flips, ids, axis=1)
    b, var = estimates(stats, signs)
    results = summarize(name, periods, b, var, 0.0)
    # Exact conditional variance from the probability of sharing a block.
    d = stats["d"]
    variance = d @ d + 2 * sum(
        (1 - h / block) * (d[h:] @ d[:-h]) for h in range(1, block)
    )
    for row in results:
        row.update(block=block, exact_sd=np.sqrt(variance) / periods)
    return results


def direct_checks(i, t, x, y, slopes, stats):
    """Refit a sign draw from stock observations, including the pooled WLS fit."""
    from fm_cl2 import fm_cl2

    periods = slopes.size
    signs = np.random.default_rng(651).choice([-1.0, 1.0], size=periods)
    signed = x * signs[t]
    adjusted = y - x * slopes.mean()
    z = center(signed, t)
    v = center(adjusted, t)
    s = np.bincount(t, z * z)
    b = np.bincount(t, z * v) / s
    q = z * (v - b[t] * z) / s[t]
    simulated, var = estimates(stats, signs[None, :])
    np.testing.assert_allclose(b, signs * stats["d"], atol=1e-11, rtol=0)
    b_w, se = fm_cl2(adjusted, np.column_stack([np.ones(len(i)), signed]), i, t, 1)
    np.testing.assert_allclose(
        [b_w, se], [simulated[0], np.sqrt(var["CL-2 (WLS)"][0])], atol=1e-11, rtol=0
    )
    # Directly match stock identifiers at each calendar lag, independently of the Gram matrix.
    mat = csr_matrix((q, (i, t)))
    for L in (6, 39):
        lagged = sum(
            (1 - h / (L + 1)) * mat[:, h:].multiply(mat[:, :-h]).sum()
            for h in range(1, L + 1)
        )
        direct = b.var(ddof=1) / periods + 2 * lagged / (periods * (periods - 1))
        np.testing.assert_allclose(direct, var[f"Firm({L})"][0], atol=1e-13, rtol=0)


def analyze(panel, name, draws, controls=()):
    import statspai as sp

    i, t, x, y, z, s, slopes, e, q, sample = inputs(panel, name, controls)
    row = diagnostics(name, i, t, x, y, z, slopes, e, q)
    stats = moments(i, t, z, s, slopes, q, len(controls))
    periods = slopes.size
    _, var = estimates(stats, np.ones((1, periods)))
    for key in METHODS:
        row["se_" + key] = np.sqrt(var[key][0])
        row["t_" + key] = row["slope"] / row["se_" + key]
        row["p_" + key] = 2 * student.sf(abs(row["t_" + key]), periods - 1)
    # Verify actual estimates and both FM standard errors on identical rows.
    formula = "excess ~ " + " + ".join([name, *controls])
    for L, method in [(0, "FM-t"), (6, "FM-NW(6)")]:
        model = sp.fama_macbeth(formula, data=sample, time="month", lags=L)
        np.testing.assert_allclose(
            [model.params[name], model.std_errors[name]],
            [row["slope"], row["se_" + method]],
            atol=1e-10,
            rtol=0,
        )
    if name == "bm_control":
        from fm_cl2 import fm_cl2

        design = np.column_stack(
            [np.ones(len(i)), x, sample.select(controls).to_numpy()]
        )
        b_w, se = fm_cl2(y, design, i, t, 1)
        np.testing.assert_allclose(
            [b_w, se], [row["slope"], row["se_CL-2 (WLS)"]], atol=1e-10, rtol=0
        )
    if name == "bm":
        direct_checks(i, t, x, y, slopes, stats)
    print(
        name, controls, {k: round(float(row["t_" + k]), 4) for k in METHODS}, flush=True
    )
    results = [
        r for block in (1, 6, 12, 24, 36) for r in placebo(name, stats, block, draws)
    ]
    return row, results


def run_set(panel, draws, joint):
    names = ["beta", "log_cap", "bm_control", "mom", "rev"] if joint else SIGNALS
    emp = []
    placebo_rows = []
    for name in names:
        controls = [key for key in names if key != name] if joint else []
        row, results = analyze(panel, name, draws, controls)
        emp.append(row)
        placebo_rows.extend(results)
    table = "bem_joint" if joint else "bem_monthly"
    simulations = "bem_joint_placebo" if joint else "bem_placebo"
    pl.DataFrame(emp).write_csv(HERE / (table + ".csv"))
    pl.DataFrame(placebo_rows).write_csv(HERE / (simulations + ".csv"))


def main(panel, draws):
    for joint in [False, True]:
        run_set(panel, draws, joint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    main(build_panel(), args.draws)
