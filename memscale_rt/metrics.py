"""Latency metrics and the real-time verdict.

Definitions (as in the paper draft):
  arrival     a_j = t0 + j * tau,  tau = 86400 / (SYPD * frames_per_year)
  completion  time at which the alarm decision for instant j is known on every rank
  lag         completion - arrival
  real time   p99 lag <= L (default L = tau) and the lag does not grow over the run
Lag growth is tested by comparing the median lag of the last quarter of the measured
instants with that of the first quarter: growth <= 0.25 L passes.  A queue that cannot
keep up shows lag rising roughly linearly, so the two quarters differ by about
(service - tau) * n / 2, far above the tolerance.
"""
import numpy as np

STAGES = ("read", "pack", "wait", "exchange", "standardize", "compute", "combine", "checkpoint")
# "wait" is time spent waiting for the slowest reader; it is separated from "exchange" only
# when the run uses --profile-barriers true (otherwise it is included in "exchange").


def summarize(lag, service, tau, L=None, frames_per_year=1460, stages=None):
    lag = np.asarray(lag, "f8")
    service = np.asarray(service, "f8")
    L = tau if L is None else L
    n = len(lag)
    q = lambda a, p: float(np.quantile(a, p)) if len(a) else float("nan")
    out = {"instants": int(n), "tau_s": tau, "L_s": L,
           "lag_p50_s": q(lag, 0.5), "lag_p90_s": q(lag, 0.9), "lag_p99_s": q(lag, 0.99),
           "lag_max_s": float(lag.max()) if n else float("nan"),
           "service_mean_s": float(service.mean()) if n else float("nan"),
           "service_p99_s": q(service, 0.99)}
    if n >= 8:
        k = max(1, n // 4)
        growth = float(np.median(lag[-k:]) - np.median(lag[:k]))
    else:
        growth = float("nan")
    out["lag_growth_s"] = growth
    out["utilization"] = out["service_mean_s"] / tau if tau > 0 else float("nan")
    # throughput bound: the largest SYPD whose tau still exceeds the mean service time
    out["sustainable_sypd_mean"] = 86400.0 / (frames_per_year * out["service_mean_s"]) if n else float("nan")
    out["sustainable_sypd_p99"] = 86400.0 / (frames_per_year * out["service_p99_s"]) if n else float("nan")
    ok_p99 = out["lag_p99_s"] <= L
    ok_growth = (not np.isfinite(growth)) or growth <= 0.25 * L
    out["real_time"] = bool(ok_p99 and ok_growth)
    out["verdict"] = ("real time" if out["real_time"] else
                      ("p99 lag exceeds L" if not ok_p99 else "lag grows"))
    if stages is not None and len(stages):
        st = np.asarray(stages, "f8")
        out["stage_mean_s"] = {s: float(st[:, i].mean()) for i, s in enumerate(STAGES) if i < st.shape[1]}
    return out


def modeled_lag(service, tau):
    """Completion times of a single-server queue with deterministic arrivals j * tau."""
    c = np.empty(len(service))
    prev = 0.0
    for j, s in enumerate(service):
        a = j * tau
        prev = max(a, prev) + s
        c[j] = prev
    return c - tau * np.arange(len(service))


def rss_bytes():
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
