"""Validate the note against the simulation output and reference estimators."""

import csv
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student

import bem_tables
from bem_application import direct_checks, estimates, moments
from bem_simulation import firm_error_ar
from firm_note import DESIGNS, PERIODS, G, N, combined, fit, lags, streams_for, verify
from fm_cl2 import fm_cl2, verify_multivariate

HERE = Path(__file__).resolve().parent
RHO = (0.0, 0.5, 0.8)


def read_results():
    with (HERE / "firm_note.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    runs = {
        (
            int(r["periods"]),
            float(r["rho"]),
            float(r["share"]),
            float(r["rho_g"]),
            r["method"],
        ): r
        for r in rows
    }
    assert (
        len(rows)
        == len(runs)
        == sum((4 + 3 * len(lags(n))) * len(DESIGNS) for n in PERIODS)
    )
    for n in PERIODS:
        for design in DESIGNS:
            group = {k[-1]: r for k, r in runs.items() if k[:-1] == (n, *design)}
            assert len(group) == 4 + 3 * len(lags(n))
            assert len({(r["sd"], r["mean"]) for r in group.values()}) == 1
            for r in group.values():
                assert int(r["draws"]) == 10_000 and int(r["invalid"]) == 0
                for cutoff in ["t01", "t05", "z01", "z05"]:
                    assert 0 <= float(r[cutoff]) <= 1
            for length in lags(n):
                series = group[f"FM-NW({length})"]
                firm = group[f"Firm({length})"]
                gap = float(series["t05"]) - float(firm["t05"])
                assert abs(gap - float(firm["gap"])) < 1e-12
                assert 0 < float(firm["gap_mcse"]) < 0.01
    return runs


def check_tables():
    text = (HERE / "firm-note.qmd").read_text()
    tables = re.findall(r"(?:^\|.*\|\n)+", text, re.MULTILINE)
    assert len(tables) == 9
    assert [block.strip() for block in tables[4:8]] == bem_tables.tables()
    assert (N, G, PERIODS) == (500, 50, (40, 600))
    runs = read_results()

    def content(index):
        return [
            [x.strip() for x in row.strip("|").split("|")]
            for row in tables[index].splitlines()[2:]
        ]

    # Published values transcribed from GOT Table 1, panels A-C.
    assert content(0) == [
        ["0", "1.7%", "1.9%"],
        ["0.5", "4.9%", "3.2%"],
        ["0.8", "24.3%", "16.0%"],
    ]

    def main(method, rho=0.8, n=40):
        return runs[n, rho, 0.25, 0.0, method]

    def stress(method, rho_g=0.8, n=40):
        return runs[n, 0.5, 0.5, rho_g, method]

    def percent(r, key="t05"):
        return f"{float(r[key]):.2%}"

    def decimal(r, key="mean_se"):
        return f"{float(r[key]):.5f}"

    labels = {
        "FM-t": "FM-t",
        "FM-NW, one lag": "FM-NW(1)",
        "Same firm, one lag": "Firm(1)",
        "FM-NW, six lags": "FM-NW(6)",
        "Same firm, six lags": "Firm(6)",
        "FM-NW, 39 lags": "FM-NW(39)",
        "Same firm, 39 lags": "Firm(39)",
        "Same firm, all pairs at full weight": "Firm(all)",
        "CL-2, weighted regression": "CL-2 (WLS)",
    }
    assert len(content(1)) == len(labels)
    for label, *values in content(1):
        r = main(labels[label])
        assert values == [decimal(r), percent(r, "z05"), percent(r)], label

    expected = []
    for test, cutoff in [("5%", "t05"), ("1%", "z01")]:
        for rho in RHO:
            methods = ["FM-t", "FM-NW(6)", "Firm(6)", "Firm(39)", "CL-2 (WLS)"]
            expected.append(
                [str(rho), test] + [percent(main(m, rho), cutoff) for m in methods]
            )
    assert content(2) == expected

    for i, lookup in [(3, main), (8, stress)]:
        methods = ["FM-t", "FM-NW(6)", "Firm(6)", "FM-NW(39)", "Firm(39)", "CL-2 (WLS)"]
        if i == 8:
            methods.append("Industry(39)")
        expected = [
            [str(rho), str(n)] + [percent(lookup(method, rho, n)) for method in methods]
            for rho in RHO
            for n in PERIODS
        ]
        assert content(i) == expected, i

    narrative = re.sub(r"^\|.*$", "", text, flags=re.MULTILINE)
    check_application(narrative)
    for method in [
        "FM-t",
        "FM-NW(6)",
        "Firm(6)",
        "Firm(39)",
        "Firm(all)",
        "WLS two-way",
    ]:
        assert percent(main(method)) in narrative
    for method in ["FM-NW(6)", "Firm(6)", "FM-NW(39)", "Firm(39)"]:
        assert percent(main(method, n=600)) in narrative, method
    for periods in PERIODS:
        r = main("Firm(6)", n=periods)
        for key in ["gap", "gap_mcse"]:
            assert f"{float(r[key]) * 100:.2f}" in narrative
        normal_gap = float(main("FM-NW(6)", n=periods)["z05"]) - float(r["z05"])
        assert f"{normal_gap * 100:.2f}" in narrative
    for value in (
        decimal(main("FM-t"), "sd"),
        decimal(main("CL-2 (WLS)")),
        decimal(main("FM-t", n=600), "sd"),
        decimal(main("FM-NW(6)", n=600)),
        decimal(main("Firm(6)", n=600)),
        percent(main("FM-NW(6)", rho=0.5, n=600)),
        percent(main("FM-NW(599)", n=600)),
        percent(main("Firm(599)", n=600)),
        percent(main("WLS two-way", n=600)),
        percent(main("Firm(all)", n=600)),
        percent(main("CL-2 (WLS)")),
        percent(main("CL-2 (WLS)", n=600)),
        percent(stress("CL-2 (WLS)")),
        percent(stress("CL-2 (WLS)", n=600)),
        percent(stress("FM-NW(6)", n=600)),
        percent(stress("Firm(6)", n=600)),
    ):
        assert value in narrative, value
    base, firm, industry = (
        float(stress(k)["mean_var"]) for k in ["FM-t", "Firm(39)", "Industry(39)"]
    )
    assert f"{(industry - firm) / (industry - base):.0%}" in narrative
    for periods in PERIODS:
        for length in [6, 39]:
            total = sum(
                (periods - h) * (1 - h / (length + 1)) for h in range(1, length + 1)
            )
            assert f"{1 - 2 * total / (periods * (periods - 1)):.1%}" in narrative


def check_application(narrative):
    single = bem_tables.monthly("bem_monthly")
    joint = bem_tables.monthly("bem_joint")
    assert single.keys() == joint.keys() == bem_tables.LABELS.keys()
    for r in [*single.values(), *joint.values()]:
        assert int(r["periods"]) == 594
        decisions = []
        for m in ("FM-t", "FM-NW(6)", "Firm(6)", "CL-2 (WLS)"):
            t = float(r["slope"]) / float(r["se_" + m])
            p = 2 * student.sf(abs(t), 593)
            np.testing.assert_allclose([t, p], [float(r["t_" + m]), float(r["p_" + m])])
            decisions.append(p < 0.05)
        assert len(set(decisions)) == 1
    bm = joint["bm"]
    fm, nw = (float(bm["se_" + m]) for m in ("FM-t", "FM-NW(6)"))
    for v in (
        f"{fm:.4f}",
        f"{nw:.4f}",
        f"{nw / fm - 1:.0%}",
        f"{float(single['beta']['p_FM-NW(6)']):.5f}",
        f"{float(bm['rho_e']):.3f}",
        f"{float(bm['rho_b']):.3f}",
        f"{float(single['bm']['rho_b']):.3f}",
    ):
        assert v in narrative, v

    for name in ("bem_simulation", "bem_placebo", "bem_joint_placebo"):
        rows = bem_tables.rejection_rates(name)
        sim = name == "bem_simulation"
        blocks = [0] if sim else [1, 6, 12, 24, 36]
        assert len(rows) == len(bem_tables.load(name)) == 5 * len(blocks) * 6
        for key in single:
            for block in blocks:
                group = [rows[key, block, m] for m in bem_tables.MODELS]
                assert len({(r["mean"], r["sd"]) for r in group}) == 1
                for r in group:
                    assert int(r["periods"]) == (600 if sim else 594)
                    assert int(r["draws"]) == 10000 and int(r["invalid"]) == 0
                    assert float(r["null"]) == float(sim)
                    assert all(
                        0 <= float(r[k]) <= 1 for k in ("t05", "t01", "z05", "z01")
                    )
                    if sim:
                        for k in ("rho_x", "rho_e"):
                            assert float(r[k]) == float(single[key][k])
                        assert np.isclose(
                            float(r["firm_error_ar"]), firm_error_ar(float(r["rho_e"]))
                        )
                    else:
                        assert abs(float(r["sd"]) / float(r["exact_sd"]) - 1) < 0.035
                        assert abs(float(r["mean"]) / float(r["exact_sd"])) < 0.05
        if sim:
            rates = [float(rows[key, 0, "FM-NW(6)"]["t05"]) for key in single]
            for rate in (min(rates), max(rates)):
                assert f"{rate:.2%}" in narrative
            assert f"{float(rows['bm', 0, 'FM-t']['mean_rho_b']):.3f}" in narrative
        if name == "bem_joint_placebo":
            for block in (1, 12, 24):
                for m in ("FM-t", "FM-NW(6)", "CL-2 (WLS)"):
                    assert f"{float(rows['bm', block, m]['t05']):.2%}" in narrative


def check_sign_draws():
    """Refit a placebo without needing any of the licensed stock observations."""
    rng = np.random.default_rng(4789)
    i, t = np.indices((80, 60)).reshape(2, -1)
    keep = rng.random(i.size) > 0.15
    i, t = i[keep], t[keep]
    x = rng.normal(size=len(t))
    y = x + rng.normal(size=len(t))
    z = x - (np.bincount(t, x) / np.bincount(t))[t]
    s = np.bincount(t, z * z)
    slopes = np.bincount(t, z * y) / s
    e = y - (np.bincount(t, y) / np.bincount(t))[t] - z * slopes[t]
    stats = moments(i, t, z, s, slopes, z * e / s[t], 0)
    direct_checks(i, t, x, y, slopes, stats)
    signs = rng.choice([-1.0, 1.0], size=(3, len(slopes)))
    estimates_b, v = estimates(stats, signs)
    for j, b in enumerate(signs * (slopes - slopes.mean())):
        np.testing.assert_allclose(estimates_b[j], b.mean())
        for lag in (0, 6, 39):
            method = f"FM-NW({lag})" if lag else "FM-t"
            kernel = np.maximum(
                1
                - abs(np.subtract.outer(np.arange(len(b)), np.arange(len(b))))
                / (lag + 1),
                0,
            )
            dev = b - b.mean()
            expected = dev @ kernel @ dev / (len(b) * (len(b) - 1))
            np.testing.assert_allclose(v[method][j], expected)


def check_weighted_regression():
    verify_multivariate()
    for n in PERIODS:
        for design in (DESIGNS[2], DESIGNS[-1]):
            x, y = combined(streams_for(n), n, design)
            b, variances, _ = fit(x, y)
            X = np.column_stack([np.ones(x.size), x.ravel()])
            firm, period = np.indices(x.shape).reshape(2, -1)
            slope, se = fm_cl2(y.ravel(), X, firm, period, target=1)
            np.testing.assert_allclose(
                [slope, se**2], [b, variances["CL-2 (WLS)"]], atol=1e-12, rtol=0
            )


if __name__ == "__main__":
    verify()
    check_sign_draws()
    check_weighted_regression()
    check_tables()
    print("Reference estimators, placebo calculations and all nine tables checked.")
