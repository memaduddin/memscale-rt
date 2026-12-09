"""Calibration of the detectors from recorded increments (the same procedure as inject_eval.py).

  sigma^2   median squared distance between reference frames, per unit (median heuristic)
  mu0, sd0  mean and standard deviation of the raw increment h per unit on calibration years
  H         common threshold, by bisection, such that a continuous run with restart on the
            calibration years gives the target number of false alarms per year; the alarm
            statistic is the maximum of Z over units (regions), and the ensemble members act
            as independent replays
"""
import numpy as np


def cusum_restart(g, H):
    """g (n, K, U) normalized increments minus kappa.  Alarms per replay (restart after each)."""
    n, K, U = g.shape
    Z = np.zeros((n, U))
    alarms = np.zeros(n)
    for k in range(K):
        Z = np.maximum(0.0, Z + g[:, k])
        hit = Z.max(1) > H
        alarms += hit
        Z[hit] = 0.0
    return alarms


def calibrate_threshold(g, per_year_target, years):
    lo, hi = 1e-3, 1e4
    target = per_year_target * years
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if cusum_restart(g, mid).mean() > target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.01:
            break
    return float(hi)


def fit(increments, sigma2, kappa, per_year_target, updates_per_year):
    """increments: {detector: (E, K, U) raw h}; sigma2: {detector: (U,)}.
    Returns {detector: {"sigma2", "mu0", "sd0", "H", "fa_per_year_calibration"}}."""
    out = {}
    for det, h in increments.items():
        E, K, U = h.shape
        mu0 = h.mean(axis=(0, 1))
        sd0 = h.std(axis=(0, 1))
        sd0 = np.where(sd0 > 0, sd0, 1.0)
        g = (h - mu0) / sd0 - kappa
        years = K / updates_per_year
        H = calibrate_threshold(g, per_year_target, years)
        rate = cusum_restart(g, H).mean() / years
        out[det] = {"sigma2": np.asarray(sigma2[det], "f8"), "mu0": mu0, "sd0": sd0,
                    "H": H, "fa_per_year_calibration": float(rate)}
    return out


def save(path, params, kappa, signature):
    flat = {"kappa": kappa, "signature": np.array(list(signature.items()), dtype=object)}
    for det, p in params.items():
        for k, v in p.items():
            flat[f"{det}__{k}"] = np.asarray(v)
    np.savez(path, **flat)


def load(path):
    z = np.load(path, allow_pickle=True)
    params = {}
    for key in z.files:
        if "__" in key:
            det, k = key.split("__", 1)
            params.setdefault(det, {})[k] = z[key] if z[key].ndim else float(z[key])
    sig = dict(z["signature"].tolist())
    return params, float(z["kappa"]), sig
