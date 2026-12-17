"""Fast CPU checks for the estimators and four matched controls."""

import numpy as np
from repax import Repax, AdaptiveRepax, RobustRepax, ProbeEnsemble
from repax.controls import matheron, pools, coral
from repax.solver import JointCorrection


def run():
    rng = np.random.default_rng(2741)
    for b, c in [(6, 12), (11, 1), (17, 18)]:
        a = rng.normal(size=(32, b + c))
        a[0] *= 70
        z = rng.normal(size=(32, b + c))
        z[1] *= 110
        x = rng.normal(size=(16, c))
        w = rng.normal(size=(16, b))
        bt, ct = np.arange(b), np.arange(c)
        model = RobustRepax(a, z, bt, ct)
        reverse = RobustRepax(
            np.c_[a[:, b:], a[:, :b]], np.c_[z[:, c:], z[:, :c]], ct, bt
        )
        assert model.weights[0] < 0.2
        p = model.correct("BC", w, x)
        r = reverse.correct("CB", w, x)
        np.testing.assert_allclose(p, np.c_[r[:, c:], r[:, :c]], atol=1e-9)
        np.testing.assert_allclose(p[:3], model.correct("BC", w[:3], x[:3]), atol=1e-9)
        zz = np.c_[a[:, b:], a[:, :b]]
        zz[1] += 5
        zz[3] -= 5
        neutral = RobustRepax(a, zz, bt, ct)
        np.testing.assert_allclose(neutral.correct("BC", w, x), np.c_[w, x], atol=1e-10)
        fits = [model] + [
            RobustRepax(rng.normal(size=a.shape), rng.normal(size=z.shape), bt, ct)
            for _ in range(3)
        ]
        for fit in [
            Repax(a, z, bt, ct),
            AdaptiveRepax(a, z, bt, ct),
            model,
            ProbeEnsemble(fits[:2]),
            ProbeEnsemble(fits),
        ]:
            np.testing.assert_array_equal(fit.correct("BC", w, x)[:, :b], w)
            np.testing.assert_array_equal(fit.correct("CB", x, w)[:, b:], x)
        for variant in [
            "NoSpectrum",
            "NoWitness",
            "NoInteraction",
            "NoFeedback",
            "CheckRaw",
        ]:
            fit = JointCorrection(a, z, bt, ct, variant)
            assert np.isfinite(fit.correct("BC", w, x)).all()
        np.testing.assert_allclose(coral(z[:, :c], z[:, :c], x), x, atol=1e-10)
        y = matheron(a[:, :b], a[:, b:], w, w, x)
        np.testing.assert_allclose(y, x)
        for result in pools(x, y, rng).values():
            np.testing.assert_allclose(result, x)
    from repax.extended import compare

    banks = [tuple(rng.normal(size=(32, 7)) for _ in range(2)) for _ in range(4)]
    for held in (True, False):
        stats = compare(
            banks,
            range(3),
            range(4),
            *(rng.normal(size=(64, 7)) for _ in range(3)),
            rng.normal(size=7),
            2.0,
            held,
        )
        assert len(stats) == 6 and np.isfinite(list(stats.values())).all()
    print(
        "PASS: order symmetry, first-block invariance, zero radius, outliers, budgets, ablations and controls"
    )


if __name__ == "__main__":
    run()
