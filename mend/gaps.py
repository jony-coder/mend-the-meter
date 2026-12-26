"""Choose stretches of real data to hide."""
import numpy as np

from .data import DAY, WEEK

LENGTHS = {"1 h": 4, "6 h": 24, "1 day": DAY, "3 days": 3 * DAY}
BEFORE, AFTER_MIN = 4 * WEEK, 3 * DAY
TRAIN, CALIB, TEST = (2018, 2019, 2020), (2021,), (2022, 2023)


def _all_true(flag, length):
    """r[t] is True when flag[t : t + length] is all True."""
    c = np.r_[0, np.cumsum(flag)]
    r = np.zeros(len(flag), bool)
    r[:len(flag) - length + 1] = c[length:] - c[:-length] == length
    return r


def candidates(df, series, length, years):
    """Starts whose hidden values and copy source are real measurements, with mostly real context."""
    ok = df[f"{series}_ok"].to_numpy()
    good = _all_true(ok, length)
    c = np.r_[0, np.cumsum(ok)]
    year = df["year"].to_numpy()
    t = np.arange(BEFORE, len(df) - length - AFTER_MIN)
    keep = good[t] & good[t - WEEK] & (c[t] - c[t - BEFORE] >= 0.9 * BEFORE)
    keep &= c[t + length + DAY] - c[t + length] >= 0.9 * DAY
    keep &= np.isin(year[t], years) & np.isin(year[t + length], years)
    return t[keep]


def holiday_affected(df, starts, length):
    """The gap, or the week-earlier stretch that would be copied into it, touches a closed day."""
    c = np.r_[0, np.cumsum(df["closed"].to_numpy())]
    return (c[starts + length] > c[starts]) | (c[starts + length - WEEK] > c[starts - WEEK])


def sample(df, series, length, years, n_random, n_holiday, seed=0):
    """Random gaps, plus a separate extra sample around closed days."""
    rng = np.random.default_rng([seed, length, years[0], sum(map(ord, series))])
    t = candidates(df, series, length, years)
    if len(t) == 0:
        raise ValueError(f"no usable gaps for {series}, {length} slots, {years}")
    rnd = rng.choice(t, min(n_random, len(t)), replace=False)
    hol = t[holiday_affected(df, t, length)]
    hol = rng.choice(hol, min(n_holiday, len(hol)), replace=False)
    return np.sort(rnd), np.sort(hol)
