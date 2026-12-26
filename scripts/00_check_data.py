"""Can the data be used? Shows how much of each series is real, before anything is modelled."""
import argparse

import _path
from mend import gaps
from mend.data import SERIES, load

a = argparse.ArgumentParser()
a.add_argument("--data", default=str(_path.ROOT / "data"))
df = load(a.parse_args().data)
print(f"{len(df):,} quarter-hours, {df.index[0]} to {df.index[-1]}\n")
print("Share of quarter-hours that are real measurements (not missing, not repaired by Honda):")
print(df.groupby("year")[[f"{s}_ok" for s in SERIES]].mean().iloc[:, :].mul(100).round(1).to_string())
print("\nTypical level in kW:")
print(df[list(SERIES)].describe().loc[["mean", "std", "min", "max"]].round(1).to_string())
print("\nPlaces where a gap can be hidden (training / calibration / test):")
for s in SERIES:
    for name, n in gaps.LENGTHS.items():
        c = [len(gaps.candidates(df, s, n, y)) for y in (gaps.TRAIN, gaps.CALIB, gaps.TEST)]
        print(f"  {s:14s}{name:8s}" + " / ".join(f"{x:,}" for x in c))
