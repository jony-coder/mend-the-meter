from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app" / "streamlit_app.py"


@pytest.mark.parametrize("meter", range(3))
@pytest.mark.parametrize("gap", ["1 hour", "6 hours", "1 day", "3 days"])
def test_every_choice_opens(meter, gap):
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.selectbox[0].select_index(meter)
    at.radio[0].set_value(gap).run()
    at.sidebar.toggle[0].set_value(True)
    at.toggle(key="reveal").set_value(True)
    at.button[0].click().run()
    assert not at.exception and len(at.metric) == 2


def test_app_errors_match_the_report():
    import pandas as pd
    root = APP.parents[1]
    G = pd.read_csv(root / "results" / "full" / "per_gap.csv.gz")
    with np.load(APP.parent / "examples.npz") as D:
        for s, lab, n in (("electricity", "1 day", 96), ("heating", "6 h", 24)):
            k = f"{s}/{n}/"
            truth = D[k + "y"][:, 384:384 + n]
            r = np.abs(D[k + "chronos_both"] - truth).mean(1) / np.abs(D[k + "copy_week"] - truth).mean(1)
            t = pd.to_datetime(D[k + "start"] * 60, unit="s", utc=True)
            i = (t - pd.Timestamp("2017-12-31 23:00", tz="UTC")) // pd.Timedelta("15min")
            g = G[(G.series == s) & (G.gap == lab)].drop_duplicates(["method", "start"]).pivot(index="start", columns="method", values="mae").loc[i]
            assert np.allclose(r, g.chronos_both / g.copy_week, rtol=1e-3)
