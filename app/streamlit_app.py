"""Demo: hide a stretch of a real energy meter, repair it, then reveal the truth. Uses saved repairs only."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
REPO = "https://github.com/jony-coder/mend-the-meter"
METERS = {"Electricity (whole building)": "electricity", "Electricity for cooling": "cooling_power", "Heating": "heating"}
GAPS = {"1 hour": 4, "6 hours": 24, "1 day": 96, "3 days": 288}
VIEW = {4: 48, 24: 144, 96: 288, 288: 384}      # quarter-hours shown on each side
METHODS = {
    "copy_week": ("Copy last week (Honda's rule)", "#d1495b"),
    "chronos_both": ("Chronos-2, both sides + weather", "#1f6fb4"),
    "chronos_past": ("Chronos-2, past only", "#63b3e4"),
    "flow": ("Normalizing flow", "#e08a1e"),
    "quantile_net": ("Quantile network", "#7b5ea7"),
    "mean_4_weeks": ("Mean of 4 weeks", "#5b8c5a"),
    "interpolate": ("Straight line", "#8a8a8a"),
}
PAD = 384


@st.cache_data
def load():
    with np.load(HERE / "examples.npz") as z:
        return dict(z), pd.read_csv(HERE / "results.csv")


def figure(D, k, i, n, chosen, band, reveal):
    v = VIEW[n]
    y = D[k + "y"][i]
    t = pd.to_datetime(D[k + "start"][i] * 60, unit="s", utc=True).tz_convert("Europe/Berlin")
    time = pd.date_range(t - pd.Timedelta(minutes=15 * PAD), periods=len(y), freq="15min").tz_localize(None)
    a, b = PAD, PAD + n
    f = go.Figure()
    f.add_vrect(x0=time[a], x1=time[b], fillcolor="#f0c808", opacity=0.13, line_width=0)
    f.add_scatter(x=time[a - v:a], y=y[a - v:a], line=dict(color="#222", width=1.6), name="Measured")
    f.add_scatter(x=time[b:b + v], y=y[b:b + v], line=dict(color="#222", width=1.6), showlegend=False, name="Measured")
    for m in chosen:
        name, color = METHODS[m]
        if band and k + m + "/band" in D:
            lo, hi = D[k + m + "/band"][i].T
            f.add_scatter(x=[*time[a:b], *time[a:b][::-1]], y=[*hi, *lo[::-1]], mode="lines", fill="toself",
                          fillcolor=color, opacity=0.18, line_width=0, showlegend=False, hoverinfo="skip")
        f.add_scatter(x=time[a:b], y=D[k + m][i], line=dict(color=color, width=2.4), name=name,
                      mode="lines+markers" if n == 4 else "lines")
    if reveal:
        f.add_scatter(x=time[a:b], y=y[a:b], line=dict(color="#222", width=2.4, dash="dot"), name="Truth",
                      mode="lines+markers" if n == 4 else "lines")
    f.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified", yaxis_title="Power in kW",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), plot_bgcolor="white")
    f.update_xaxes(showgrid=False)
    f.update_yaxes(gridcolor="#eee", zeroline=False)
    return f, t, y[a:b]


st.set_page_config(page_title="Mend the Meter", page_icon="🔌", layout="wide")
D, R = load()
st.title("Mend the Meter")
st.markdown("**When an energy meter goes silent, can a repair be trusted?** Real measurements from Honda Research Institute "
            "Europe's open building dataset were hidden, then repaired in seven ways.")
demo, results, how = st.tabs(["Try it", "Results", "How it works"])

with st.sidebar:
    st.header("Hide a stretch")
    series = METERS[st.selectbox("Meter", METERS)]
    n = GAPS[st.radio("How long is it silent?", GAPS, index=2, horizontal=True)]
    closed = st.toggle("Only around public holidays")
    k = f"{series}/{n}/"
    pool = np.flatnonzero(D[k + "closed"] == closed)
    if "example" not in st.session_state:
        st.session_state.example = 0
    if st.button("Another example", type="primary", width="stretch"):
        st.session_state.example += 1
    number = st.session_state.example % len(pool)
    st.caption(f"Example {number + 1} of {len(pool)}, drawn at random, most typical first")
    st.header("Repair it")
    chosen = st.multiselect("Methods", METHODS, ["copy_week", "chronos_both"], format_func=lambda m: METHODS[m][0])
    band = st.toggle("Show 80 % range", True, help="The true value should lie inside about 80 % of the time. "
                     "Only for methods that give a range.")

with demo:
    reveal = st.toggle("Reveal the truth", key="reveal")
    i = pool[number]
    fig, t, truth = figure(D, k, i, n, chosen, band, reveal)
    st.markdown(f"Meter silent from **{t:%A, %d %B %Y, %H:%M}** (yellow)")
    st.plotly_chart(fig, width="stretch", key="example_chart")
    if not chosen:
        st.info("Choose at least one method on the left.")
    elif reveal:
        err = {m: np.abs(D[k + m][i] - truth).mean() for m in METHODS}
        ref = err["copy_week"]
        cols = st.columns(max(len(chosen), 3))
        for c, m in zip(cols, sorted(chosen, key=err.get)):
            change = None if m == "copy_week" or ref == 0 else f"{100 * (err[m] / ref - 1):+.0f} % vs copying"
            c.metric(METHODS[m][0], f"{err[m]:.1f} kW off", change, delta_color="inverse")
            if k + m + "/band" in D:
                lo, hi = D[k + m + "/band"][i].T
                c.caption(f"{100 * ((truth >= lo) & (truth <= hi)).mean():.0f} % of true values inside its 80 % range")
        st.caption("Average distance from the truth in this one example. Single examples vary: see Results for all gaps.")
    else:
        st.caption("Which repair looks right to you? Then reveal the truth.")

with results:
    st.subheader("1,800 random gaps hidden in 2022 and 2023")
    which = st.selectbox("Gap length", R.gap.unique(), key="which")
    d = R[(R.gap == which) & (R.method != "copy_week")].sort_values("ratio", ascending=False)
    f = go.Figure(go.Bar(x=d.ratio, y=[METHODS[m][0] for m in d.method], orientation="h",
                         marker_color=[METHODS[m][1] for m in d.method],
                         error_x=dict(array=d.high - d.ratio, arrayminus=d.ratio - d.low, color="#444"),
                         hovertemplate="%{x:.2f}<extra></extra>"))
    f.add_vline(x=1, line_dash="dash", line_color="#d1495b", annotation_text="Copy last week", annotation_position="top")
    f.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                    xaxis=dict(title="Error relative to copying last week (lower is better)", range=[0, 1.1], gridcolor="#eee"))
    st.plotly_chart(f, width="stretch", key="result_chart")
    st.markdown("""
- **The foundation model wins without training on this building**: 56 % less error than copying last week.
- **Its ranges are honest**: 80 % intervals covered 80 % of the true values.
- **The normalizing flow did not beat a simpler network** with the same inputs.
- **Copying was not worse around public holidays**, although I expected it to be.

Bars show 95 % bootstrap intervals over calendar weeks. The flow and the quantile network are averaged over 3 training runs here;
the examples show the first run.""")

with how:
    st.markdown(f"""
1. **Find real values.** The published data has no gaps, because Honda filled them by copying earlier weeks. Grid voltage never
   repeats exactly by itself, so an exact repeat gives a copy away. Those values are excluded.
2. **Hide a stretch** of 1 hour to 3 days in 2022 or 2023, years no model was trained on here.
3. **Repair it.** Chronos-2 is a pretrained time-series foundation model. "Both sides" means it forecasts into the gap from
   before and from after, with weather and holidays. The flow and the network learned from 2018 to 2020.
4. **Compare** with the hidden truth.

**Limits.** One building, simulated gaps, and offline repair that uses data from after the gap. This app shows saved repairs; it
does not run the models.

[Code, analysis plan and all results]({REPO}) · Data: Engel et al., [Scientific Data 2025](https://doi.org/10.1038/s41597-025-05186-3)
(CC0), in the copy by [M. Klíbr](https://doi.org/10.5281/zenodo.20115384) · Independent project, not affiliated with Honda.
""")
