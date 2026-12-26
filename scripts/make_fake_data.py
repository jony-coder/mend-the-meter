"""FAKE data in Honda's file layout, only for testing the code. Never report numbers from it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import _path
from mend.data import TZ, closed_days


def make(root, seed=0):
    root, rng = Path(root), np.random.default_rng(seed)
    idx = pd.date_range("2017-12-31 23:00", "2023-12-31 22:45", freq="15min", tz="UTC")
    n, loc = len(idx), idx.tz_convert(TZ)
    h = loc.hour + loc.minute / 60
    closed = np.array([d in closed_days(d.year) for d in loc.date]) | (loc.dayofweek >= 5)

    def ar(phi, sd):
        from scipy.signal import lfilter
        return lfilter([sd], [1, -phi], rng.standard_normal(n))

    ta = 11 - 9 * np.cos(2 * np.pi * (loc.dayofyear - 15) / 365) - 4 * np.cos(2 * np.pi * (h - 3) / 24) + ar(0.999, 0.1)
    sun = np.clip(np.sin(np.pi * (h - 6) / 13), 0, None) * 700 * np.exp(-np.abs(ar(0.99, 0.08)))
    work = np.where(closed, 0.1, np.exp(-((h - 12.5) / 4.5) ** 4))
    el = 250 + 300 * work - 0.25 * sun + ar(0.97, 5)
    co = 20 + np.clip(ta - 15, 0, None) * (3 + 6 * work) + np.abs(ar(0.95, 1.5))
    he = np.clip(16 - ta, 0, None) * (15 + 15 * work) + np.abs(ar(0.95, 5))
    d = root / "reduced_data" / "corrected_resampled_15min"
    d.mkdir(parents=True, exist_ok=True)
    for f, c in {"electricity_P": {"total": el * 1e3, "PV": -sun * 250, "CHP": 0 * el}, "heating_P": {"total": he * 1e3},
                 "cooling_P": {"total": co * 3e3, "cool_elec": co * 1e3},
                 "weather": {"WeatherStation.Weather.Ta": ta, "WeatherStation.Weather.Igm": sun}}.items():
        x = pd.DataFrame(c, index=idx)
        x.index.name = "datetime_utc"
        x.to_csv(d / f"{f}.csv.gz")
    i = root / "issues" / "automatic"
    i.mkdir(parents=True, exist_ok=True)
    for m in ("V.Z81", "H1.Z16", "H1.W11"):
        s = idx[np.sort(rng.integers(0, n, 150))].as_unit("s").asi8
        (i / f"{m}_issues_automatic.yaml").write_text(yaml.safe_dump(
            {f"{m}@gap@{a}": {"reason": "gap", "reference": m, "time_start": int(a), "time_end": int(a + 60 * rng.integers(1, 400))} for a in s}))


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else _path.ROOT / "data_fake")
