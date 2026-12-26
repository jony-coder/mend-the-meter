"""Pick random test gaps and pack them with their saved repairs into one small file for the demo app."""
import argparse

import numpy as np
import pandas as pd

import _path
from mend import gaps, methods
from mend.data import DAY, SERIES, load
from mend.metrics import cluster_ratio

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(_path.ROOT / "data"))
p.add_argument("--random", type=int, default=20)
p.add_argument("--holiday", type=int, default=10)
a = p.parse_args()
rep, app = _path.ROOT / "results" / "full" / "repairs", _path.ROOT / "app"
app.mkdir(exist_ok=True)
SIMPLE = {"copy_week": methods.copy_week, "mean_4_weeks": methods.mean_4_weeks, "interpolate": methods.interpolate}
SAVED = {"chronos_past": "chronos_past", "chronos_both": "chronos_both", "quantile_net": "quantile_net-0", "flow": "flow-0"}
PAD = 4 * DAY
df, out = load(a.data), {}
for series in SERIES:
    y = df[series].to_numpy()
    for n in gaps.LENGTHS.values():
        T = np.load(rep / f"truth__test__{series}__{n}.npz")
        rng = np.random.default_rng([1, n, len(series)])
        # drawn at random, not chosen by how well any method does
        pick = np.r_[rng.permutation(np.flatnonzero(~T["holiday_sample"]))[:a.random],
                     rng.permutation(np.flatnonzero(T["holiday_sample"]))[:a.holiday]]
        # same examples, ordered so that the most typical comes first (closest to the median of all gaps)
        both = np.load(rep / f"chronos_both__test__{series}__{n}.npz")["point"]
        copy = methods.copy_week(df, series, T["start"], n)[0]
        ratio = np.abs(both - T["y"]).mean(1) / np.maximum(np.abs(copy - T["y"]).mean(1), 1e-6)
        typical = np.abs(ratio - np.median(ratio[~T["holiday_sample"]]))
        pick = pick[np.argsort(typical[pick], kind="stable")]
        t, k = T["start"][pick], f"{series}/{n}/"
        assert np.allclose(methods.rows(y, t, n), T["y"][pick], atol=1e-3)
        out[k + "start"] = df.index[t].tz_localize(None).values.astype("datetime64[m]").astype("int64")   # UTC minutes
        out[k + "closed"] = T["holiday_sample"][pick]
        out[k + "y"] = methods.rows(np.r_[y, np.full(PAD, np.nan)], t, n + 2 * PAD, -PAD)   # blank after the last day
        for m, f in SIMPLE.items():
            out[k + m] = f(df, series, t, n)[0]
        for m, file in SAVED.items():
            R = np.load(rep / f"{file}__test__{series}__{n}.npz")
            out[k + m] = R["point"][pick]
            out[k + m + "/band"] = R["q"][pick][..., [0, -1]]
np.savez_compressed(app / "examples.npz", **{k: v.astype("float32") if v.dtype.kind == "f" else v for k, v in out.items()})

G = pd.read_csv(_path.ROOT / "results" / "full" / "per_gap.csv.gz")
G = G[~G.holiday_sample.astype(bool)]
W = G.pivot_table(index=["series", "gap", "start", "week"], columns="method", values="mae").reset_index()
rows = []
for name, d in {"All gaps": W, **{g: W[W.gap == g] for g in gaps.LENGTHS}}.items():
    for m in [*SIMPLE, *SAVED]:
        rows.append((name, m, *cluster_ratio(d[m].to_numpy(), d["copy_week"].to_numpy(), d["week"].to_numpy())))
pd.DataFrame(rows, columns=["gap", "method", "ratio", "low", "high"]).round(4).to_csv(app / "results.csv", index=False)
print(f"{(app / 'examples.npz').stat().st_size / 1e6:.1f} MB, {len(W):,} gaps in results.csv")
