import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parents[1] / "scripts")]
from make_fake_data import make
from mend import gaps, learned, metrics, methods
from mend.meters import GRID, copied, frozen
from mend.data import SERIES, WEEK, closed_days, load, repaired_share


@pytest.fixture(scope="session")
def df(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake")
    make(d)
    return load(d)


def test_easter_holidays():
    assert pd.Timestamp("2023-04-07").date() in closed_days(2023)      # Good Friday
    assert pd.Timestamp("2022-06-16").date() in closed_days(2022)      # Corpus Christi
    assert pd.Timestamp("2023-06-07").date() not in closed_days(2023)


def test_repaired_share_is_exact():
    idx = pd.date_range("2020-01-01", periods=5, freq="15min", tz="UTC")
    t = idx[0].timestamp()
    s = repaired_share(idx, np.array([[t + 450, t + 1800], [t + 3600, t + 9e9]]))
    assert np.allclose(s, [0.5, 1, 0, 0, 1])


def test_repaired_values_are_marked(df):
    for s in SERIES:
        assert 0.8 < df[f"{s}_ok"].mean() < 1


@pytest.mark.parametrize("n", gaps.LENGTHS.values())
def test_hidden_values_and_copy_source_are_real(df, n):
    for s in SERIES:
        r, h = gaps.sample(df, s, n, gaps.TEST, 50, 20)
        ok = df[f"{s}_ok"].to_numpy()
        for t in np.r_[r, h]:
            assert ok[t:t + n].all() and ok[t - WEEK:t - WEEK + n].all()
            assert set(df["year"].iloc[[t, t + n]]) <= set(gaps.TEST)
        assert gaps.holiday_affected(df, h, n).all()


@pytest.mark.parametrize("n", gaps.LENGTHS.values())
def test_no_method_sees_the_hidden_values(df, n):
    s = "electricity"
    t = gaps.sample(df, s, n, gaps.TEST, 1, 0)[0]
    bad = df.copy()
    bad.iloc[t[0]:t[0] + n, bad.columns.get_loc(s)] = 1e6
    for f in (methods.copy_week, methods.interpolate, methods.mean_4_weeks):
        assert np.array_equal(f(df, s, t, n)[0], f(bad, s, t, n)[0])
    for a, b in zip(learned.inputs(df, s, t, n), learned.inputs(bad, s, t, n)):
        assert np.array_equal(a, b)


def test_chronos_does_not_see_the_hidden_values(df, monkeypatch):
    seen = []
    monkeypatch.setattr(methods, "_forecast", lambda items, n: seen.append(items) or np.zeros((len(items), n, 9)))
    n = 96
    t = gaps.sample(df, "heating", n, gaps.TEST, 3, 0)[0]
    bad = df.copy()
    for k in t:
        bad.iloc[k:k + n, bad.columns.get_loc("heating")] = np.nan
    methods.chronos_past(bad, "heating", t[:1], n), methods.chronos_both(bad, "heating", t[:1], n)
    first = seen[0][0]
    assert len(first) == gaps.BEFORE
    fwd, bwd = seen[1][0], seen[2][0]
    y = df["heating"].to_numpy()
    assert fwd["target"][-1] == y[t[0] - 1] and bwd["target"][-1] == y[t[0] + n]
    assert bwd["future_covariates"]["Ta"][0] == df["Ta"].iloc[t[0] + n - 1]


def test_copy_rule():
    df = pd.DataFrame({"x": np.arange(5000.0)})
    assert np.array_equal(methods.copy_week(df, "x", np.array([3000]), 4)[0][0], np.arange(3000, 3004) - WEEK)
    assert methods.copy_week(df, "x", np.array([3000]), WEEK)[0][0, 0] == 3000 - 2 * WEEK


def test_flow_density_matches_its_samples():
    torch.manual_seed(0)
    f = learned.Flow(4, 3).eval()
    for q in f.parameters():
        q.data += 0.05 * torch.randn_like(q)
    c = torch.randn(1, 3)
    x = f.sample(c.expand(2, 3))[:1].detach()

    def z_of(v):
        a, t = f.first(c).chunk(2, 1)
        z = (v - t) * torch.exp(-3 * torch.tanh(a / 3))
        for net, m in zip(f.nets, f.masks):
            a, t = f._coupling(net, m, z, c)
            z = (z - t) * torch.exp(-a)
        return z
    J = torch.autograd.functional.jacobian(lambda v: z_of(v)[0], x)[:, 0]
    want = -(torch.distributions.Normal(0, 1).log_prob(z_of(x)).sum() + torch.linalg.slogdet(J)[1]) / 4
    assert torch.isclose(f.nll(x, c), want, atol=1e-4)


def test_calibration_reaches_80_percent():
    r = np.random.default_rng(0)
    y, z, s = r.normal(size=(500, 24)), np.zeros((500, 24)), np.ones(500)
    m = metrics.widen(y, z, z, s)
    new = r.normal(size=(500, 24))
    assert abs((np.abs(new) <= m).mean() - 0.8) < 0.02


def test_counter_matches_energy_and_ratio():
    y, p = np.random.default_rng(0).random((2, 5, 8))
    assert np.allclose(metrics.match_counter(p, y).sum(1), y.sum(1))
    a = np.arange(1.0, 9)
    assert metrics.cluster_ratio(a, 2 * a, np.arange(8) // 2) == pytest.approx((0.5, 0.5, 0.5))


def test_copies_are_found_and_real_values_are_not():
    r = np.random.default_rng(0)
    x = [230 + r.normal(size=20000), 50 + r.normal(size=20000)]
    for c in x:
        c[9000:9100] = c[9000 - WEEK:9100 - WEEK]                  # one week back
        c[15000:15900] = c[15000 - 2 * WEEK:15900 - 2 * WEEK]      # longer than a week: two weeks back
    f = copied(x)
    assert f[8999:9101].all() and f[14999:15901].all() and f.sum() == 102 + 902
    x[0][500:510] = 1
    assert not frozen(x).any()                                      # one still channel is not enough
    x[1][500:510] = 1
    assert frozen(x)[501:510].all()


def test_grid_covers_six_years():
    assert len(GRID) == 6 * 365 * 96 + 96
