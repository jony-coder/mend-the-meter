"""Load the series and mark every value that Honda had already repaired."""
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml

from . import meters as single

TZ = "Europe/Berlin"
STEP = 900          # seconds in one 15-minute slot
DAY, WEEK = 96, 672  # slots

# series name -> (file, column, meters behind it). Meter lists follow HRI-EU/MonitoringDatasetAnalysis.
SERIES = {
    "electricity": ("electricity_P", "total", ["V.Z81", "V.Z82", "H2.Z35", "H2.Z351", "H2.Z36", "H2.Z361"]),
    "cooling_power": ("cooling_P", "cool_elec", ["H1.Z16", "H1.Z11", "H1.Z12", "H1.Z24", "H1.Z25"]),
    "heating": ("heating_P", "total", ["H1.W11"]),
}
# A wrong conversion factor was rescaled, not invented, so those values still carry real information.
NOT_INVENTED = {"transformer_factor"}


def unzip(root):
    """Unpack the two Dryad files if that has not been done yet."""
    for name in ("reduced_data", "issues"):
        z, target = Path(root) / f"{name}.zip", Path(root) / name
        if z.exists() and not target.exists():
            print(f"Unpacking {z.name} ...")
            ZipFile(z).extractall(target)
        if not target.exists():
            raise FileNotFoundError(f"{z} is missing. See the README, 'Get the data'.")


def _find(root, name):
    hits = [p for p in Path(root).rglob(f"{name}.csv.gz") if "15min" in str(p.parent) and "__MACOSX" not in str(p)]
    if not hits:
        raise FileNotFoundError(f"{name}.csv.gz (15min) not found under {root}. See the README, 'Get the data'.")
    return hits[0]


def _read(root, name):
    df = pd.read_csv(_find(root, name))
    df.index = pd.to_datetime(df.pop("datetime_utc"), utc=True)
    df = df[~df.index.duplicated()].sort_index()
    return df


def _seconds(x):
    return pd.Timestamp(x).timestamp() if not isinstance(x, (int, float)) else float(x)


def load_issues(root, meters):
    """(start, end) in unix seconds for every invented stretch of the given meters."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    out = []
    for p in sorted(Path(root).rglob("*.yaml")):
        if p.name.split("_")[0] not in meters or "__MACOSX" in str(p):
            continue
        for e in (yaml.load(p.read_text(), Loader=loader) or {}).values():
            if e.get("reason") in NOT_INVENTED or e.get("time_start") is None:
                continue
            a = _seconds(e["time_start"])
            b = _seconds(e["time_end"]) if e.get("time_end") is not None else a
            out.append((a, max(b, a + 60)))
    return np.array(out, float).reshape(-1, 2)


def repaired_share(index, issues):
    """Share of each slot covered by repaired stretches (summed over meters, capped at 1)."""
    t0, n = index[0].timestamp(), len(index)
    cover = np.zeros(n + 1)
    for a, b in (issues - t0) / STEP:
        a, b = max(a, 0.0), min(b, float(n))
        if b <= a:
            continue
        i, j = int(a), int(b)
        if i == j:
            cover[i] += b - a
        else:
            cover[i] += i + 1 - a
            cover[i + 1:j] += 1
            cover[j] += b - j
    return np.minimum(cover[:n], 1)


@lru_cache
def closed_days(year):
    """Public holidays in Hesse, plus 24 and 27 to 31 December."""
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    easter = pd.Timestamp(year, month, day + 1)
    moving = [easter + pd.Timedelta(days=d) for d in (-2, 1, 39, 50, 60)]
    fixed = [(1, 1), (5, 1), (10, 3)] + [(12, d) for d in (24, 25, 26, 27, 28, 29, 30, 31)]
    return frozenset(d.date() for d in moving) | frozenset(pd.Timestamp(year, m, d).date() for m, d in fixed)


def load_dryad(root, max_repaired=1 / 3):
    """Honda's reduced dataset with its own issue labels (the original files, Dryad login needed)."""
    unzip(root)
    frames = {f: _read(root, f) for f in {v[0] for v in SERIES.values()} | {"weather"}}
    lo = max(f.index[0] for f in frames.values())
    hi = min(f.index[-1] for f in frames.values())
    idx = pd.date_range(lo.ceil("15min"), hi, freq="15min")
    raw = {}
    for name, (file, col, meters) in SERIES.items():
        y = frames[file][col].reindex(idx)
        issues = load_issues(root, set(meters))
        if not len(issues):
            raise ValueError(f"no issue labels found for {name}; without them repaired values would count as real")
        raw[name] = y.to_numpy()
        raw[f"{name}_ok"] = y.notna().to_numpy() & (repaired_share(idx, issues) <= max_repaired)
    w = frames["weather"]
    for key in ("Ta", "Igm"):
        raw[key] = w[next(c for c in w.columns if c.split(".")[-1].startswith(key))].reindex(idx).to_numpy()
    return idx, raw


def load(root="data"):
    """One table on a 15-minute grid, in kW. `<series>_ok` is False where values are missing or were repaired.
    Uses the Zenodo copy when it is there, otherwise the Dryad files."""
    root = Path(root)
    if (root / single.CACHE).exists():
        idx, raw = single.GRID, dict(np.load(root / single.CACHE))
    elif (root / single.ZIP).exists():
        print("Reading single meters, about a minute, only the first time ...")
        idx, raw = single.GRID, single.build(root)
    else:
        idx, raw = load_dryad(root)
    out = pd.DataFrame(index=idx)
    for name in SERIES:
        out[f"{name}_ok"] = raw[f"{name}_ok"]
        out[name] = (pd.Series(raw[name], idx) / 1000).interpolate(limit_direction="both").astype("float32")
    for key in ("Ta", "Igm"):
        v = pd.Series(raw[key], idx).interpolate(limit=8)
        for back in range(1, 15):       # weather gaps are not filled in the source: use the same time on earlier days
            v = v.fillna(v.shift(DAY * back))
        out[key] = v.ffill().bfill().astype("float32")
    local = idx.tz_convert(TZ)
    out["closed"] = np.array([d in closed_days(d.year) for d in local.date])
    out["dow"], out["slot"] = local.dayofweek, local.hour * 4 + local.minute // 15
    out["year"] = local.year
    return out
