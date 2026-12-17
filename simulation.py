"""Regenerate the five known-law experiments with 256 replicates each."""

from pathlib import Path
import numpy as np
import pandas as pd
from repax import Repax
from repax.metrics import kernel
from bootstrap import weights, interval
from scipy.spatial.distance import pdist


def energy(samples, observed):
    return (
        np.linalg.norm(samples - observed, axis=1).mean() - 0.5 * pdist(samples).mean()
    )


def cross_variogram(samples, observed, split):
    """Equally weighted cross-block coordinate pairs, with exponent 1/2."""
    second = samples[:, None, split:]
    total = 0.0
    for start in range(0, split, 12):
        end = min(start + 12, split)
        predicted = np.sqrt(np.abs(samples[:, start:end, None] - second)).mean(axis=0)
        target = np.sqrt(np.abs(observed[start:end, None] - observed[None, split:]))
        total += np.square(predicted - target).sum()
    return total / (split * (samples.shape[1] - split))


def correct(model, samples, split, order):
    first, second = (
        (samples[:, :split], samples[:, split:])
        if order == "BC"
        else (samples[:, split:], samples[:, :split])
    )
    corrected = model.correct(order, first, second)
    observed = corrected[:, :split] if order == "BC" else corrected[:, split:]
    np.testing.assert_array_equal(observed, first)
    return corrected


def joint_summary(rows):
    metrics = ["joint_es", "cross_vs"]
    matrix = rows.groupby(["dataset", "order", "method", "date_index"])[metrics].mean()
    by_domain = dict(zip(("fr", "ett", "aq"), weights()))
    output = []
    for order in ("BC", "CB"):
        results = {}
        for domain, w in by_domain.items():
            base, fitted = [
                w @ matrix.loc[domain, order, method].sort_index().to_numpy()
                for method in ("B0", "Repax")
            ]
            results[domain] = (base, fitted, 100 * (fitted / base - 1))
        results["csdi"] = tuple(
            np.mean(pair, axis=0) for pair in zip(results["fr"], results["ett"])
        )
        for domain, (base, fitted, relative) in results.items():
            for i, metric in enumerate(metrics):
                est, low, high = interval(relative[:, i])
                output.append(
                    dict(
                        dataset=domain,
                        order=order,
                        metric=metric,
                        b0=base[0, i],
                        repax=fitted[0, i],
                        percent=est,
                        low=low,
                        high=high,
                    )
                )
    return pd.DataFrame(output)


def draws(rng, n, scenario, antithetic=False):
    rho = 0.65
    if antithetic:
        u = rng.normal(size=(n // 4, 2, 2))
        u = np.concatenate((u, -u), axis=1).reshape(n, 2)
    else:
        u = rng.normal(size=(n, 2))
    q = np.column_stack((u[:, 0], rho * u[:, 0] + np.sqrt(1 - rho**2) * u[:, 1]))
    if antithetic:
        parent = q[np.arange(n) ^ 1]
    else:
        noise = rng.normal(size=(n, 2))
        parent = np.column_stack(
            (noise[:, 0], rho * noise[:, 0] + np.sqrt(1 - rho**2) * noise[:, 1])
        )
    a, b = (
        (0.25, 0.85)
        if scenario in ("dependence_only", "dependence_and_shift")
        else (rho, rho)
    )
    c_new = a * parent[:, 0] + np.sqrt(1 - a**2) * u[:, 1]
    b_new = b * parent[:, 1] + np.sqrt(1 - b**2) * u[:, 0]
    if scenario == "scale_only":
        c_new *= 1.4
        b_new *= 0.75
    if scenario == "dependence_and_shift":
        c_new += 0.25
        b_new -= 0.25
    p = np.column_stack((parent[:, 0], c_new))
    r = np.column_stack((b_new, parent[:, 1]))
    if scenario == "compatible_nonlinear":
        q, p, r = (np.exp(0.65 * x) for x in (q, p, r))
    return q, p, r


def simulate(scenario, rng, repeats):
    # Q is an independently generated ensemble from the analytically specified truth.
    h = 2.0

    def mmd(x, y):
        return kernel(x, x, h)[0] + kernel(y, y, h)[0] - 2 * kernel(x, y, h)[0]

    rows = []
    for replicate in range(repeats):
        q, p, r = draws(rng, 32, scenario, antithetic=True)
        model = Repax(q, np.column_stack((p[:, 1], r[:, 0])), [0], [0])
        q, _, _ = draws(rng, 256, scenario)
        _, p, r = draws(rng, 256, scenario)
        fitted_p, fitted_r = correct(model, p, 1, "BC"), correct(model, r, 1, "CB")
        for method, a, b in (("B0", p, r), ("Repax", fitted_p, fitted_r)):
            rms = np.sqrt(
                (np.square(a - p).sum() + np.square(b - r).sum()) / (2 * len(p))
            )
            if scenario == "compatible_affine" and rms != 0:
                raise AssertionError("Compatible affine control must be unchanged")
            rows.append(
                dict(
                    scenario=scenario,
                    replicate=replicate,
                    method=method,
                    mmd_to_truth=(mmd(a, q) + mmd(b, q)) / 2,
                    mmd_between=mmd(a, b),
                    rms_displacement=rms,
                    moved=int(rms > 0),
                )
            )
    return rows


def run(output):
    scenarios = (
        "compatible_affine",
        "compatible_nonlinear",
        "scale_only",
        "dependence_only",
        "dependence_and_shift",
    )
    rng = np.random.default_rng(20261209)
    sim = pd.DataFrame(
        [row for scenario in scenarios for row in simulate(scenario, rng, 256)]
    )
    means = (
        sim.groupby(["scenario", "method"])
        .mean(numeric_only=True)
        .drop(columns="replicate")
    )
    means.to_csv(output / "simulation.csv")
    for key in ("compatible_affine", "scale_only", "dependence_only"):
        assert means.loc[(key, "Repax"), "moved"] == 0
    assert means.loc[("compatible_nonlinear", "Repax"), "moved"] == 1
    m = means.loc["dependence_and_shift", ["mmd_to_truth", "mmd_between"]]
    change = 100 * (1 - m.loc["Repax"] / m.loc["B0"])
    print(
        "Simulation: 5 x 256 replicates. Shift + dependence reductions:",
        change.to_list(),
    )
    np.testing.assert_allclose(change, [33.5, 23.2], atol=0.05)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    run(out)
