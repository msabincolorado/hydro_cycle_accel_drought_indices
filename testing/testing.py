"""
Monte Carlo check: false-positive rate of the Trend-Free Pre-Whitening
Mann-Kendall test (TFPW-MK; Yue et al., 2002) when applied to overlapping
30-year running means of data that contain NO trend.

For each simulation:
  1. Generate a trendless annual series (white noise or AR(1) noise).
  2. Compute the 30-year running mean (the paper's approach).
  3. Apply TFPW-MK to the running-mean series.
  4. For comparison, apply ordinary MK and TFPW-MK to the annual series.

Because the true trend is zero, the rejection rate at alpha = 0.05 should be
about 5% for a well-behaved test. Anything much higher is inflated Type I error.

Requires only numpy and scipy.
"""

import numpy as np
from scipy.stats import norm

try:
    import pymannkendall as pmk
except ImportError:
    pmk = None

# ----------------------------------------------------------------------------
# Settings: edit these to match the paper
# ----------------------------------------------------------------------------
FIRST_YEAR = 1957
LAST_YEAR = 2025          # last year of annual data
WINDOW = 30               # running-mean window length (years)
N_SIMS = 1000
ALPHA = 0.05
AR1_PHIS = [0.0, 0.2, 0.5, 0.7, 0.9, 0.95]  # lag-1 autocorrelation of the annual noise
ALWAYS_PREWHITEN = True   # True = always pre-whiten, matching pymannkendall.
                          # False = Yue et al. (2002): only pre-whiten if r1 is
                          # significant.
USE_PYMANNKENDALL = True  # Use pymannkendall's own function for the TFPW test
                          # if the package is installed (pip install pymannkendall).
                          # Falls back to the built-in implementation otherwise.s
SEED = 42


# ----------------------------------------------------------------------------
# Test functions
# ----------------------------------------------------------------------------
def mann_kendall(x):
    """Two-sided Mann-Kendall test. Returns (Z, p)."""
    # x = np.asarray(x, dtype=float)
    # n = len(x)
    # i, j = np.triu_indices(n, k=1)
    # s = np.sign(x[j] - x[i]).sum()

    # # Variance with tie correction
    # _, counts = np.unique(x, return_counts=True)
    # ties = counts[counts > 1]
    # var_s = (n * (n - 1) * (2 * n + 1)
    #          - np.sum(ties * (ties - 1) * (2 * ties + 1))) / 18.0

    # if s > 0:
    #     z = (s - 1) / np.sqrt(var_s)
    # elif s < 0:
    #     z = (s + 1) / np.sqrt(var_s)
    # else:
    #     z = 0.0
    # p = 2 * (1 - norm.cdf(abs(z)))
    # res = pmk.original_test(x)
    res = pmk.pre_whitening_modification_test(x)
    z = res.z
    p = res.p
    return z, p


def sen_slope(x):
    """Theil-Sen slope: median of all pairwise slopes."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    i, j = np.triu_indices(n, k=1)
    return np.median((x[j] - x[i]) / (j - i))


def lag1_autocorr(x):
    """Lag-1 sample autocorrelation."""
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    return np.sum(d[1:] * d[:-1]) / np.sum(d ** 2)


def tfpw_mk(x, always_prewhiten=ALWAYS_PREWHITEN, z_crit=1.96):
    """Trend-Free Pre-Whitening Mann-Kendall test. Returns (Z, p, r1)."""
    x = np.asarray(x, dtype=float)
    if USE_PYMANNKENDALL and pmk is not None:
        res = pmk.trend_free_pre_whitening_modification_test(x)
        beta = sen_slope(x)
        r1 = lag1_autocorr(x - beta * np.arange(len(x)))
        return res.z, res.p, r1
    n = len(x)
    t = np.arange(n)

    beta = sen_slope(x)          # Step 1: trend
    y_detr = x - beta * t        # Step 2: detrend
    r1 = lag1_autocorr(y_detr)   # Step 3: lag-1 autocorrelation

    # Significance bounds for r1 (Anderson, 1941)
    lo = (-1 - z_crit * np.sqrt(n - 2)) / (n - 1)
    hi = (-1 + z_crit * np.sqrt(n - 2)) / (n - 1)
    if not always_prewhiten and lo <= r1 <= hi:
        z, p = mann_kendall(x)   # no significant autocorrelation
        return z, p, r1

    y_white = y_detr[1:] - r1 * y_detr[:-1]  # Step 4: pre-whiten
    y_blend = y_white + beta * t[1:]         # Step 5: add trend back
    z, p = mann_kendall(y_blend)             # Step 6: MK test
    return z, p, r1


# ----------------------------------------------------------------------------
# Data generation
# ----------------------------------------------------------------------------
def ar1_series(n, phi, rng, burn_in=200):
    """Trendless AR(1) series with unit marginal variance."""
    e = rng.standard_normal(n + burn_in) * np.sqrt(1 - phi ** 2)
    x = np.empty(n + burn_in)
    x[0] = rng.standard_normal()
    for k in range(1, n + burn_in):
        x[k] = phi * x[k - 1] + e[k]
    return x[burn_in:]


def running_mean(x, window):
    """Trailing running mean; output length is len(x) - window + 1."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[window:] - c[:-window]) / window


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def main():
    # rng = np.random.default_rng(SEED)
    rng = np.random.default_rng()
    n_annual = LAST_YEAR - FIRST_YEAR + 1
    n_rm = n_annual - WINDOW + 1

    print(f"Annual series: {FIRST_YEAR}-{LAST_YEAR} (n = {n_annual})")
    print(f"{WINDOW}-yr running means: n = {n_rm} "
          f"(first window {FIRST_YEAR}-{FIRST_YEAR + WINDOW - 1})")
    if USE_PYMANNKENDALL and pmk is not None:
        impl = f"pymannkendall {pmk.__version__}"
    else:
        impl = f"built-in (always pre-whiten = {ALWAYS_PREWHITEN})"
    print(f"Simulations per scenario: {N_SIMS}, alpha = {ALPHA}")
    print(f"TFPW implementation: {impl}")
    print("True trend = 0, so a valid test should reject ~"
          f"{ALPHA:.0%} of the time.\n")

    header = (f"{'annual phi':>10} | {'MK annual':>10} | {'TFPW annual':>11} | "
              f"{'TFPW run-mean':>13} | {'MK run_mean':>11} | {'median r1 (RM)':>14}")
    print(header)
    print("-" * len(header))

    for phi in AR1_PHIS:
        rej_mk_ann = rej_tfpw_ann = rej_tfpw_rm = rej_rm = 0
        r1_rm = np.empty(N_SIMS)

        for k in range(N_SIMS):
            x = ar1_series(n_annual, phi, rng)
            rm = running_mean(x, WINDOW)

            rej_mk_ann += mann_kendall(x)[1] < ALPHA
            rej_tfpw_ann += tfpw_mk(x)[1] < ALPHA
            _, p_rm, r1_rm[k] = tfpw_mk(rm)
            _, p_rm_no_pw= mann_kendall(rm)  # for comparison
            rej_tfpw_rm += p_rm < ALPHA
            rej_rm += p_rm_no_pw < ALPHA

        print(f"{phi:>10.2f} | {rej_mk_ann / N_SIMS:>10.1%} | "
              f"{rej_tfpw_ann / N_SIMS:>11.1%} | "
              f"{rej_tfpw_rm / N_SIMS:>13.1%} | " 
               f"{rej_rm/N_SIMS:11.1%} {np.median(r1_rm):>14.2f}")


if __name__ == "__main__":
    main()