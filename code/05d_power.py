"""
05d_power.py
Design-based power of the FLD-3 permutation test in the P2 cross-section, where only two
of sixty firms carry the label. Simulates from the fitted model with a known effect and
applies the same permutation test as 05b_robustness.py. Effects are set on a fixed grid,
not at the estimate, so the result describes the design rather than restating the p-value.
Residuals are resampled by sign flip, which keeps each firm's own scale.
Output: results/cs_power.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from common import *

NSIM, NPERM, ALPHA = 4000, 1999, 0.05
SPECS = {"MES": ("mes", "beta_P1", [1, 2, 3, 4, 5, 6]),
         "ES5": ("es5", "es5_P1", [1, 2, 3, 4, 5, 6]),
         "LTD": ("ltd", "beta_P1", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])}

cs = pd.read_csv(OUT / "cross_section_P2.csv", index_col=0)
d = cs.dropna(subset=["beta_P1", "logmcap", "lev", "es5_P1"])
ai = np.flatnonzero((d.fld >= 1).values)
k, n = int(d.fld3.sum()), len(d)
true3 = np.flatnonzero(d.fld3.values == 1)
rng = np.random.default_rng(31)


def dummies(pick):
    """FLD dummies for a relabelling, exactly as 05b builds them."""
    f3 = np.zeros(n); f3[pick] = 1
    orig2 = d.fld2.values == 1
    f1 = ((d.fld.values >= 1) & (f3 == 0) & ~orig2).astype(float)
    f2 = orig2.astype(float); f2[pick] = 0
    return f3, f2, f1


def design(pick, ctrl):
    f3, f2, f1 = dummies(pick)
    return np.column_stack([np.ones(n), f3, f2, f1, d[ctrl].values, d.logmcap.values, d.lev.values])


rows = []
for nm, (yc, ctrl, grid) in SPECS.items():
    y = d[yc].values
    b_obs = np.linalg.pinv(design(true3, ctrl))[1] @ y
    sign = -1.0 if b_obs < 0 else 1.0

    # one row of the pseudo-inverse per relabelling: the coefficient is then a dot product
    picks = [rng.choice(ai, k, replace=False) for _ in range(NPERM)]
    A = np.vstack([np.linalg.pinv(design(p, ctrl))[1] for p in picks])
    F3 = np.vstack([dummies(p)[0] for p in picks])

    Xn = np.delete(design(true3, ctrl), 1, axis=1)
    bn = np.linalg.lstsq(Xn, y, rcond=None)[0]
    fit0, resid = Xn @ bn, y - Xn @ bn

    def reject_rate(delta):
        j = rng.integers(0, NPERM, NSIM)
        E = resid[:, None] * rng.choice([-1.0, 1.0], (n, NSIM))
        Y = fit0[:, None] + delta * F3[j].T + E
        C = np.abs(A @ Y)                      # every relabelling's coefficient, every draw
        obs = C[j, np.arange(NSIM)]
        return float(((C >= obs).mean(axis=0) <= ALPHA).mean())

    size = reject_rate(0.0)
    pw = {g: reject_rate(sign * g) for g in grid}
    hit = [g for g in grid if pw[g] >= 0.80]
    rows.append(dict(spec=nm, observed_coef=b_obs, size_at_null=size,
                     mde_80pct=min(hit) if hit else np.nan, alpha=ALPHA,
                     n=n, n_treated=k, n_ai=len(ai), nsim=NSIM,
                     **{f"power_{g}": pw[g] for g in grid}))
    print(f"{nm}: size {size:.3f} | " + " ".join(f"{g}:{pw[g]:.2f}" for g in grid))

P = pd.DataFrame(rows); P.to_csv(OUT / "cs_power.csv", index=False)
print(P.round(3).to_string(index=False))
