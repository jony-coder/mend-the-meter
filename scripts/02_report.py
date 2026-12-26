"""Turn saved repairs into tables and one figure."""
import argparse

import matplotlib
import numpy as np
import pandas as pd

import _path
from mend import gaps
from mend.data import SERIES, TZ
from mend.meters import GRID
from mend.metrics import cluster_ratio, crps, match_counter, widen

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--out", default="full")
root = _path.ROOT / "results" / p.parse_args().out
rep = root / "repairs"
NAMES = {"copy_week": "Copy last week (Honda's rule)", "interpolate": "Straight line", "mean_4_weeks": "Mean of 4 weeks",
         "chronos_past": "Chronos-2, past only", "chronos_both": "Chronos-2, both sides + weather",
         "quantile_net": "Quantile network", "flow": "Normalizing flow"}
runs = sorted({f.name.split("__")[0] for f in rep.glob("*.npz")} - {"truth"})

recs = []
for series in SERIES:
    for label, n in gaps.LENGTHS.items():
        T = {sp: np.load(rep / f"truth__{sp}__{series}__{n}.npz") for sp in ("calib", "test")}
        for run in runs:
            R = {sp: np.load(rep / f"{run}__{sp}__{series}__{n}.npz") for sp in T}

            def band(sp):
                r = R[sp]
                return (r["q"][..., 0], r["q"][..., -1]) if "q" in r else (r["point"], r["point"])

            keep = ~T["calib"]["holiday_sample"]
            lo, hi = band("calib")
            m = widen(T["calib"]["y"][keep], lo[keep], hi[keep], T["calib"]["s"][keep])
            t, point = T["test"], R["test"]["point"]
            y, s = t["y"], t["s"]
            lo, hi = band("test")
            mm = m * s[:, None]
            has = "q" in R["test"]
            recs.append(pd.DataFrame({
                "method": run.split("-")[0], "run": run, "series": series, "gap": label, "start": t["start"],
                "week": t["start"] // 672, "holiday_sample": t["holiday_sample"], "affected": t["affected"],
                "mae": np.abs(y - point).mean(1) / s,
                "energy": np.abs((y - point).mean(1)) / s,
                "mae_counter": np.abs(y - match_counter(point, y)).mean(1) / s,
                "crps": crps(y, R["test"]["q"]) / s if has else np.nan,
                "cover_raw": ((y >= lo) & (y <= hi)).mean(1) if has else np.nan,
                "cover_cal": ((y >= lo - mm) & (y <= hi + mm)).mean(1),
                "width_cal": (hi - lo + 2 * mm).mean(1) / s}))
D = pd.concat(recs, ignore_index=True)
key = ["method", "series", "gap", "start", "holiday_sample"]
G = D.groupby(key, as_index=False).mean(numeric_only=True)      # average over training seeds, gap by gap
G["week"] = G["start"] // 672
G.to_csv(root / "per_gap.csv.gz", index=False)
order = [m for m in NAMES if m in set(G.method)]


def compare(d, col="mae", ref="copy_week"):
    """Error relative to copying last week, on the same gaps."""
    w = d.pivot_table(index=["series", "gap", "start", "week"], columns="method", values=col).reset_index()
    return {m: cluster_ratio(w[m].to_numpy(), w[ref].to_numpy(), w["week"].to_numpy()) for m in order}


def fmt(r):
    return f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]"


rnd, hol = G[~G.holiday_sample.astype(bool)], G[G.holiday_sample.astype(bool)]
years = " and ".join(str(v) for v in sorted({GRID[int(t)].tz_convert(TZ).year for t in G.start}))
L = ["# Results", "", f"{len(rnd) // len(order):,} random gaps and {len(hol) // len(order):,} gaps around closed days, "
     f"hidden in {years}. Error of a repair divided by the error of copying last week: below 1 is better than "
     "Honda's rule. Brackets: 95 % bootstrap interval over calendar weeks.", "", "## Error by gap length, random gaps", ""]
tab = {lab: compare(rnd[rnd.gap == lab]) for lab in gaps.LENGTHS}
tab["All"] = compare(rnd)
L += [pd.DataFrame({k: {NAMES[m]: fmt(v[m]) for m in order} for k, v in tab.items()}).to_markdown(), ""]
L += ["## Error by series, random gaps", "",
      pd.DataFrame({s: {NAMES[m]: fmt(v) for m, v in compare(rnd[rnd.series == s]).items()} for s in SERIES}).to_markdown(), ""]
calm = rnd[rnd.affected < 0.5]
H = {"Ordinary days": compare(calm), "Around closed days": compare(hol)}
L += ["## Around closed days", "", "The gap, or the week that would be copied into it, touches a public holiday or the "
      "Christmas break.", "", pd.DataFrame({k: {NAMES[m]: fmt(v[m]) for m in order} for k, v in H.items()}).to_markdown(), "",
      "Absolute error (in units of the usual spread):", "",
      pd.DataFrame({"Ordinary days": calm.groupby("method").mae.mean(), "Around closed days": hol.groupby("method").mae.mean()})
      .loc[order].rename(index=NAMES).round(3).to_markdown(), ""]
L += ["## When the meter's counter gives the total energy", "", "After most outages the cumulative counter shows how much "
      "energy was used, only not when. Each repair is shifted to match that total. Ratio to copying last week with the same "
      "shift; the 1-hour gaps are included.", "",
      pd.DataFrame({"Error": {NAMES[m]: fmt(v) for m, v in compare(rnd, "mae_counter").items()}}).to_markdown(), ""]
cov = pd.DataFrame({
    "Raw, random gaps": rnd.groupby("method").cover_raw.mean(), "Calibrated, random gaps": rnd.groupby("method").cover_cal.mean(),
    "Calibrated, closed days": hol.groupby("method").cover_cal.mean(), "Width after calibration": rnd.groupby("method").width_cal.mean(),
    "CRPS": rnd.groupby("method").crps.mean()}).loc[order].rename(index=NAMES)
for c in cov.columns[:3]:
    cov[c] = cov[c].map(lambda v: "" if np.isnan(v) else f"{100 * v:.0f} %")
L += ["## Are the 80 % intervals honest?", "", "Calibrated on 2021. Methods without their own interval get a constant one.", "",
      cov.round(3).astype(object).where(cov.notna(), "").to_markdown(), ""]
sd = D[~D.holiday_sample].groupby(["method", "run"]).mae.mean().groupby("method").agg(["min", "max", "count"])
if (sd["count"] > 1).any():
    L += ["## Spread over training seeds (mean error)", "",
          sd[sd["count"] > 1].rename(index=NAMES).round(3).to_markdown(), ""]
(root / "summary.md").write_text("\n".join(L))
print("\n".join(L))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
show = [m for m in order if m not in ("copy_week", "interpolate")]
colors = dict(zip(show, ["#8a8a8a", "#9ecae1", "#1f6fb4", "#f2a65a", "#c8501e"]))
x = np.arange(len(gaps.LENGTHS))
for i, m in enumerate(show):
    v = np.array([tab[l][m] for l in gaps.LENGTHS])
    off = x + (i - (len(show) - 1) / 2) * 0.13
    ax[0].errorbar(off, v[:, 0], np.abs(v[:, 1:].T - v[:, 0]), fmt="o", color=colors[m], label=NAMES[m], capsize=2)
    for j, k in enumerate(H):
        r = H[k][m]
        ax[1].errorbar(j + (i - (len(show) - 1) / 2) * 0.13, r[0], [[r[0] - r[1]], [r[2] - r[0]]], fmt="o", color=colors[m], capsize=2)
ax[0].set_xticks(x, gaps.LENGTHS), ax[1].set_xticks([0, 1], H), ax[1].set_xlim(-0.6, 1.6)
ax[0].set_title("By gap length"), ax[1].set_title("Ordinary days and closed days")
ax[0].set_ylabel("Error relative to copying last week")
for z in ax:
    z.axhline(1, color="black", lw=0.8, ls="--"), z.set_ylim(bottom=0)
    z.spines[["top", "right"]].set_visible(False)
fig.legend(loc="outside lower center", ncols=3, frameon=False)
fig.savefig(root / "repair_error.png", dpi=160)
