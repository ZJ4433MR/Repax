"""Paired block bootstrap for energy distances and missing rates."""

import numpy as np
import pandas as pd
from bootstrap import weights, interval


def date_weights(n, block, rng):
    starts = rng.integers(n, size=(10000, (n + block - 1) // block))
    draws = (starts[:, :, None] + np.arange(block)).reshape(10000, -1)[:, :n] % n
    w = np.zeros((10001, n))
    w[0] = 1
    np.add.at(w[1:], (np.arange(len(draws))[:, None], draws), 1)
    return w / n


def summarize(df, full):
    metrics = ["direct", "order"] if full else ["direct", "order", "es_bc", "es_cb"]
    rng = np.random.default_rng(309008)
    domains = ["fr", "ett", "aq"] if full else ["fr", "ett"]
    ws = weights() if full else [date_weights(n, 2, rng) for n in (15, 9)]
    out = []
    for rate, group in df.groupby("rate"):
        strata = [("all", group)] + list(group.groupby("mask"))
        for family, stratum in strata:
            estimates = {}
            for domain, w in zip(domains, ws):
                part = stratum[stratum.dataset == domain]
                cells = part.groupby(["method", "date_index"])[metrics].mean()
                base, corrected = [
                    w @ cells.loc[method].sort_index().to_numpy()
                    for method in ("B0", "Repax")
                ]
                estimates[domain] = (base, corrected)
            estimates["csdi"] = tuple(
                np.mean(pair, axis=0) for pair in zip(estimates["fr"], estimates["ett"])
            )
            for domain, (base, corrected) in estimates.items():
                changes = np.divide(
                    corrected, base, out=np.full_like(base, np.nan), where=base > 0
                )
                changes = 100 * (changes - 1)
                if domain == "csdi" and not full:
                    base_fr, corrected_fr = estimates["fr"]
                    base_ett, corrected_ett = estimates["ett"]
                    changes[:, 2:] = 50 * (
                        corrected_fr[:, 2:] / base_fr[:, 2:]
                        + corrected_ett[:, 2:] / base_ett[:, 2:]
                        - 2
                    )
                for i, metric in enumerate(metrics):
                    valid = np.isfinite(changes[:, i]).all()
                    est, low, high = (
                        interval(changes[:, i])
                        if valid
                        else (changes[0, i], np.nan, np.nan)
                    )
                    delta, delta_low, delta_high = interval(
                        corrected[:, i] - base[:, i]
                    )
                    out.append(
                        dict(
                            rate=rate,
                            mask=family,
                            dataset=domain,
                            metric=metric,
                            b0=base[0, i],
                            repax=corrected[0, i],
                            percent=est,
                            low=low,
                            high=high,
                            delta=delta,
                            delta_low=delta_low,
                            delta_high=delta_high,
                            relative_interval_valid=valid,
                        )
                    )
    return pd.DataFrame(out)
