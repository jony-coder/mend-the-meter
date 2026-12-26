"""Repair methods that need no training here. Each returns (point, quantiles or None)."""
import numpy as np

from .data import DAY, WEEK
from .gaps import BEFORE

LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 1)


def rows(y, starts, length, shift=0):
    return y[starts[:, None] + np.arange(length) + shift]


def scale(y, starts):
    """Spread of the four weeks before each gap; errors are reported in this unit."""
    return np.array([y[t - BEFORE:t].std() for t in starts]) + 1e-6


def copy_week(df, series, starts, length):
    """Honda's rule for gaps of 15 minutes or more: copy n = 1 + floor(gap / 7 days) weeks earlier."""
    n = 1 + length // WEEK
    return rows(df[series].to_numpy(), starts, length, -n * WEEK), None


def interpolate(df, series, starts, length):
    y = df[series].to_numpy()
    a, b = y[starts - 1][:, None], y[starts + length][:, None]
    return a + (b - a) * (np.arange(1, length + 1) / (length + 1)), None


def mean_4_weeks(df, series, starts, length):
    y = df[series].to_numpy()
    return np.mean([rows(y, starts, length, -k * WEEK) for k in range(1, 5)], 0), None


_PIPE, DEVICE = None, "cpu"


def _pipe():
    global _PIPE
    if _PIPE is None:
        from chronos import Chronos2Pipeline
        _PIPE = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
    return _PIPE


def _forecast(items, length, batch=48):
    import torch
    with torch.inference_mode():
        q, _ = _pipe().predict_quantiles(items, prediction_length=length, quantile_levels=LEVELS.tolist(),
                                         batch_size=batch)
    return np.stack([a[0].float().cpu().numpy() for a in q])     # gaps x slots x levels


def chronos_past(df, series, starts, length):
    """Foundation model as a plain forecaster: only what was measured before the gap."""
    y = df[series].to_numpy()
    q = _forecast([y[t - BEFORE:t] for t in starts], length)
    return q[..., 4], q


COVARIATES = ("Ta", "Igm", "closed")


def chronos_both(df, series, starts, length):
    """Foundation model used for repair: forecast into the gap from both sides, with weather and closed days,
    and trust each side more the closer it is."""
    y = df[series].to_numpy()
    cov = {k: df[k].to_numpy().astype("float32") for k in COVARIATES}

    def item(past, future):
        return {"target": y[past], "past_covariates": {k: v[past] for k, v in cov.items()},
                "future_covariates": {k: v[future] for k, v in cov.items()}}

    fwd, bwd = [], []
    for t in starts:
        gap = np.arange(t, t + length)
        fwd.append(item(np.arange(t - BEFORE, t), gap))
        bwd.append(item(np.arange(t + length, min(t + length + BEFORE, len(y)))[::-1], gap[::-1]))
    a, b = _forecast(fwd, length), _forecast(bwd, length)[:, ::-1]
    w = ((np.arange(length) + 0.5) / length)[None, :, None]
    q = (1 - w) * a + w * b
    return q[..., 4], q
