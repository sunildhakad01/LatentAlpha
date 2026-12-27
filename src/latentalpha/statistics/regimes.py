"""H4: does rank correlation differ between volatility regimes or horizons?"""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2

from latentalpha.statistics.inference import hac_lags


def regime_test(ic: np.ndarray, turbulent: np.ndarray, horizon: int) -> dict:
    """Difference in mean IC between turbulent and calm sessions, with HAC errors."""
    ok = np.isfinite(ic)
    ic, turbulent = ic[ok], turbulent[ok].astype(float)
    out = {"turbulent_sessions": int(turbulent.sum()), "calm_sessions": int((1 - turbulent).sum())}
    if min(out.values()) < 20:
        return out | {"calm_ic": None, "turbulent_ic": None, "p": None}
    fit = sm.OLS(ic, sm.add_constant(turbulent)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags(len(ic), horizon), "use_correction": True}
    )
    return out | {
        "calm_ic": float(fit.params[0]),
        "turbulent_ic": float(fit.params.sum()),
        "p": float(fit.pvalues[1]),
    }


def horizon_test(ics: dict[int, np.ndarray]) -> dict:
    """Wald test that the mean IC is the same at every horizon, on shared sessions."""
    table = np.array(list(ics.values()))
    table = table[:, np.isfinite(table).all(axis=0)]
    gaps = (table[1:] - table[0]).T
    n, lags = len(gaps), hac_lags(table.shape[1], max(ics))
    mean, centred = gaps.mean(axis=0), gaps - gaps.mean(axis=0)
    long_run = centred.T @ centred / n
    for k in range(1, lags + 1):
        joint = centred[k:].T @ centred[:-k] / n
        long_run += (1 - k / (lags + 1)) * (joint + joint.T)
    wald = float(n * mean @ np.linalg.solve(long_run, mean))
    return {
        "sessions": n,
        "mean_ic": {str(h): float(v) for h, v in zip(ics, table.mean(axis=1), strict=True)},
        "wald": wald,
        "p": float(chi2.sf(wald, gaps.shape[1])),
    }
