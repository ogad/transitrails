"""Day-block bootstrap shared by the manuscript scripts.

Observations on the same day share weather, so they are not independent.
Every uncertainty in the papers therefore resamples whole calendar days (UTC)
with replacement: each replicate draws D days from the D observed days, and
every count entering a statistic -- detections, images, counterfactual
flights, labelled frames -- is summed over that same draw, so numerators and
denominators stay consistent. For COBALT a day carries all four cameras.

Usage:
    bs = DayBootstrap(image_times)             # the days of one site
    k = bs.total(det_times, det_mask)          # (B+1,) replicate sums
    n = bs.total(image_times)
    rate, (lo, hi) = bs.ci(k / n)              # row 0 is the point estimate

Row 0 of every replicate array uses unit weights, i.e. the full data, so the
point estimate comes out of the same code path as the replicates.
"""
import numpy as np
import pandas as pd

N_BOOT = 1000
SEED = 0
CI_LEVEL = 0.95


def _days(times):
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(times))).normalize().values.astype("datetime64[D]")


class DayBootstrap:
    def __init__(self, *time_arrays, n_boot=N_BOOT, seed=SEED):
        self.days = np.unique(np.concatenate([_days(t) for t in time_arrays]))
        n_days = len(self.days)
        draws = np.random.default_rng(seed).multinomial(
            n_days, np.full(n_days, 1.0 / n_days), size=n_boot
        )
        self.W = np.vstack([np.ones(n_days), draws]).astype(float)  # (B+1, D)

    @property
    def n_days(self):
        return len(self.days)

    def day_index(self, times):
        d = _days(times)
        idx = np.searchsorted(self.days, d)
        if np.any(idx >= self.n_days) or np.any(self.days[np.minimum(idx, self.n_days - 1)] != d):
            raise ValueError("times fall on days outside this bootstrap's day set")
        return idx

    def per_day(self, times, weights=None, bins=None, n_bins=None):
        """Counts per day (D,), or per day and bin (D, n_bins) if `bins` given."""
        idx = self.day_index(times)
        w = np.ones(len(idx)) if weights is None else np.asarray(weights, float)
        if bins is None:
            return np.bincount(idx, weights=w, minlength=self.n_days)
        out = np.zeros((self.n_days, n_bins))
        b = np.asarray(bins)
        ok = (b >= 0) & (b < n_bins)
        np.add.at(out, (idx[ok], b[ok]), w[ok])
        return out

    def total(self, times, weights=None, bins=None, n_bins=None):
        """Replicate totals: (B+1,) or (B+1, n_bins)."""
        return self.W @ self.per_day(times, weights, bins, n_bins)

    @staticmethod
    def ci(replicates, level=CI_LEVEL):
        """(point estimate, (low, high)) from a replicate array with row 0 = point."""
        r = np.asarray(replicates, float)
        a = 100 * (1 - level) / 2
        lo, hi = np.nanpercentile(r[1:], [a, 100 - a], axis=0)
        return r[0], (lo, hi)
