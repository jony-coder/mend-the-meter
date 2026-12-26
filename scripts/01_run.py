"""Hide real measurements, repair them with every method, save the repairs. Can be stopped and restarted."""
import argparse
import time

import numpy as np

import _path
from mend import gaps, learned, methods
from mend.data import SERIES, load

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(_path.ROOT / "data"))
p.add_argument("--out", default="full")
p.add_argument("--random", type=int, default=150, help="random gaps per series and length")
p.add_argument("--holiday", type=int, default=75, help="extra gaps around closed days")
p.add_argument("--train", type=int, default=6000, help="training windows per series and length")
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--pilot", action="store_true", help="hide gaps in 2021 only, so the test years stay unseen")
p.add_argument("--device", default="cpu", help="for Chronos-2: cpu, mps (Apple) or cuda")
p.add_argument("--no-chronos", action="store_true")
a = p.parse_args()

methods.DEVICE = a.device
out = _path.ROOT / "results" / a.out / "repairs"
out.mkdir(parents=True, exist_ok=True)
df = load(a.data)
simple = {"copy_week": methods.copy_week, "interpolate": methods.interpolate, "mean_4_weeks": methods.mean_4_weeks}
if not a.no_chronos:
    simple |= {"chronos_past": methods.chronos_past, "chronos_both": methods.chronos_both}


def cells():
    for split, years in (("calib", gaps.CALIB), ("test", gaps.CALIB if a.pilot else gaps.TEST)):
        for series in SERIES:
            yield split, years, series


def save(path, **k):
    tmp = path.with_name("tmp_" + path.name)
    np.savez_compressed(tmp, **k)
    tmp.replace(path)


for label, n in gaps.LENGTHS.items():
    chosen = {}
    for split, years, series in cells():
        rnd, hol = gaps.sample(df, series, n, years, a.random, a.holiday if split == "test" else 0,
                               seed=int(a.pilot and split == "test"))
        t = np.r_[rnd, hol]
        chosen[split, series] = t
        y = df[series].to_numpy()
        save(out / f"truth__{split}__{series}__{n}.npz", y=methods.rows(y, t, n), s=methods.scale(y, t), start=t,
             holiday_sample=np.r_[np.zeros(len(rnd), bool), np.ones(len(hol), bool)],
             affected=gaps.holiday_affected(df, t, n))
    for name, f in simple.items():
        for split, _, series in cells():
            path = out / f"{name}__{split}__{series}__{n}.npz"
            if path.exists():
                continue
            tic = time.time()
            point, q = f(df, series, chosen[split, series], n)
            save(path, point=point, **({} if q is None else {"q": q}))
            print(f"{label:7s}{name:14s}{split:6s}{series:14s}{time.time() - tic:6.1f} s", flush=True)
    data = None
    for kind in ("quantile_net", "flow"):
        for seed in range(a.seeds):
            paths = {(sp, se): out / f"{kind}-{seed}__{sp}__{se}__{n}.npz" for sp, _, se in cells()}
            if all(x.exists() for x in paths.values()):
                continue
            tic = time.time()
            if data is None:
                data = learned.training_set(df, n, a.train, gaps.TRAIN, np.random.default_rng([7, n]))
            model = learned.fit(kind, *data, seed=seed, epochs=a.epochs)
            for (sp, se), path in paths.items():
                point, q = learned.predict(model, df, se, chosen[sp, se], n, seed=seed)
                save(path, point=point, q=q)
            print(f"{label:7s}{kind:14s}seed {seed}  {time.time() - tic:6.1f} s", flush=True)
