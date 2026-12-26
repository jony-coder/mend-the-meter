"""Read single meters from the Zenodo copy of Honda's data and find the values that Honda had already repaired.

That copy has no issue labels. But Honda filled longer gaps by copying all channels of a meter from whole weeks earlier.
Grid voltage and frequency (or water temperatures) never repeat to the last digit by themselves, so an exact repeat in two
channels at once, the same number of weeks back, marks a copy. Power alone would miss most copies: Honda rescaled it."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

WEEK = 672
ZIP, CACHE = "final_windows-x64.zip", "meters.npz"
GRID = pd.date_range("2017-12-31 23:00", "2023-12-31 22:45", freq="15min", tz="UTC")
MAINS = ["V.Z81", "V.Z82"]
OFFICE_OLD, OFFICE_NEW = ["H2.Z35", "H2.Z36"], ["H2.Z351", "H2.Z361"]      # replaced in September 2020
COOLING = ["H1.Z16", "H1.Z11", "H1.Z12", "H1.Z24", "H1.Z25"]


def same(a, b):
    return np.abs(a - b) <= 1e-9 * np.abs(a) + 1e-12


def copied(channels, max_weeks=30):
    """True where at least two channels exactly repeat their value from the same number of weeks earlier.
    One slot is added on both sides, because gaps start and end inside a slot."""
    out = np.zeros(len(channels[0]), bool)
    for k in range(1, max_weeks + 1):
        hits = sum(same(x[k * WEEK:], x[:-k * WEEK]).astype(int) for x in channels)
        out[k * WEEK:] |= hits >= 2
    return widen(out)


def frozen(channels):
    """True where at least two channels do not move at all from one slot to the next."""
    hits = sum(same(x[1:], x[:-1]).astype(int) for x in channels)
    return widen(np.r_[False, hits >= 2])


def widen(flag):
    return flag | np.r_[flag[1:], False] | np.r_[False, flag[:-1]]


class Source:
    def __init__(self, path):
        self.zip = ZipFile(path)
        state = json.loads(self.zip.read("final_windows-x64/app/facility-editor-state.json").decode("utf-8-sig"))
        self.path = {(b["meterUrn"], b["exactSignalCode"]): b["storageRelativePath"] for b in state["importedBindings"]}

    def read(self, meter, signal):
        d = pd.read_csv(self.zip.open("final_windows-x64/app/" + self.path[meter, signal]))
        s = pd.Series(d["value"].to_numpy(float), pd.to_datetime(d["timestamp"], utc=True))
        return s[~s.index.duplicated()].reindex(GRID).to_numpy()

    def meter(self, name):
        """Power in W and a flag for real measurements."""
        p = self.read(name, "P")
        fp = [self.read(name, s) for s in (("Tvl", "Trl") if (name, "Tvl") in self.path else ("U1", "U2", "f"))]
        # water in an idle heating circuit may truly stand still, so only grid channels are tested for freezing
        bad = copied(fp) | (frozen(fp) if len(fp) == 3 else False)
        return p, ~np.isnan(p) & ~bad


def build(root):
    """Extract the three series and the weather once, and keep them in a small file."""
    src = Source(Path(root) / ZIP)
    M = {m: src.meter(m) for m in MAINS + OFFICE_OLD + OFFICE_NEW + COOLING + ["H1.W11"]}
    ok = lambda names: np.all([M[m][1] for m in names], 0)
    total = lambda names: np.nansum([M[m][0] for m in names], 0)
    out = {
        "electricity": total(MAINS + OFFICE_OLD + OFFICE_NEW),
        # needs both mains and one complete pair of office meters: the days of the swap have neither pair
        "electricity_ok": ok(MAINS) & (ok(OFFICE_OLD) ^ ok(OFFICE_NEW)),
        "cooling_power": total(COOLING), "cooling_power_ok": ok(COOLING),
        "heating": M["H1.W11"][0], "heating_ok": M["H1.W11"][1],
        "Ta": src.read("WeatherStation.Weather", "Ta"), "Igm": src.read("WeatherStation.Weather", "Igm")}
    np.savez_compressed(Path(root) / CACHE, **out)
    return out
