# mend-the-meter

**When an energy meter goes silent, can a repair be trusted?** [**Try the live demo**](https://mend-the-meter.streamlit.app/)

Building meters lose data. A common fix is to copy the same hours from the week before, which keeps the series complete but
cannot show that demand changed. This project hides real measurements from
[Honda Research Institute Europe's open building dataset](https://doi.org/10.5061/dryad.73n5tb363), repairs them in seven
ways, and checks which repair comes closest and whether its uncertainty is honest.

**Answer:** a pretrained foundation model, never trained on this building, cuts the error of copying last week by 56 %, and its
80 % intervals cover 80 % of the true values. A generative model trained on the building also beats copying, but not a simpler
network with the same inputs.

![](results/full/repair_error.png)

## Demo

[**Open the app**](https://mend-the-meter.streamlit.app/), hide a stretch, compare the repairs, then reveal the truth. It uses saved repairs, so it needs neither the dataset nor the models.
To run it on your own computer:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

![Demo app: heating meter silent for 1 day, Chronos-2 and copying last week compared with the truth](app/screenshot.png)

*Heating meter, silent for 1 day. Yellow: the hidden stretch. Dotted: what really happened. Copying last week is 96 kW off on
average, Chronos-2 is 48 kW off.*

The same meter with other gap lengths (click to enlarge):

| 1 hour | 6 hours | 3 days |
|---|---|---|
| [![1-hour gap](app/screenshot_1_hour.png)](app/screenshot_1_hour.png) | [![6-hour gap](app/screenshot_6_hours.png)](app/screenshot_6_hours.png) | [![3-day gap](app/screenshot_3_days.png)](app/screenshot_3_days.png) |
| Copy: 308 kW off<br>Chronos-2: 116 kW off | Copy: 117 kW off<br>Chronos-2: 52 kW off | Copy: 124 kW off<br>Chronos-2: 67 kW off |

These are single examples, the first that the app shows for each length. Even a good repair can miss: in the 1-hour example only
one of the four true values lies inside the 80 % range of Chronos-2. The tables below cover all gaps.

## Results

1,800 random gaps hidden in 2022 and 2023, 600 per series. Error relative to copying last week; below 1 is better. Brackets:
95 % bootstrap interval over calendar weeks. All tables: [summary.md](results/full/summary.md).

| Repair | 1 hour | 3 days | All gaps |
|---|---|---|---|
| Copy last week (Honda's rule) | 1.00 | 1.00 | 1.00 |
| Mean of 4 weeks | 0.92 | 0.93 | 0.93 [0.89, 0.97] |
| Straight line | 0.46 | 0.89 | 0.70 [0.66, 0.74] |
| Quantile network, trained here | 0.46 | 0.74 | 0.60 [0.57, 0.63] |
| Normalizing flow, trained here | 0.47 | 0.73 | 0.60 [0.57, 0.62] |
| Chronos-2, past only | 0.33 | 0.70 | 0.53 [0.50, 0.55] |
| **Chronos-2, both sides + weather** | **0.29** | **0.56** | **0.44 [0.42, 0.46]** |

1. **The foundation model wins without training**, for every series and every gap length. It is closer to the truth than copying
   in 94 % of the gaps.
2. **Generating whole curves added almost nothing.** The flow's error is 0.6 % below that of the quantile network.
3. **Knowing the total energy does not replace a good repair.** Meters often report the energy used during an outage afterwards.
   With every repair matched to that total, Chronos-2 still has 40 % less error than copying.
4. **Honest ranges.** Its raw 80 % intervals covered 80 %. The flow's covered 73 %, and 77 % after calibration.
5. **An expectation that was wrong.** Copying was expected to do worst around public holidays. It did not: its error was 0.86
   there and 0.89 on ordinary days (in units of the usual spread). Copying is poor on ordinary days already.

## Design

| Part | Choice |
|---|---|
| Series | grid electricity, electricity for cooling, heating; 15-minute values, 2018 to 2023 |
| Truth | only real measurements: values that Honda had already repaired are found and excluded |
| Gaps | 1 hour, 6 hours, 1 day, 3 days; random, plus an extra set around closed days |
| Simple repairs | copy last week (Honda's rule), straight line, mean of 4 weeks |
| Foundation model | Chronos-2 without training: as a forecaster, and from both sides with weather and closed days |
| Trained models | conditional normalizing flow, and a quantile network with the same inputs as a control |
| Uncertainty | 80 % intervals before and after conformal calibration on 2021 |

The analysis was planned before the real data was opened. The data source and the way repaired values are found changed after a
first look, but before any gap was hidden in the test years. Every change is listed in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## Finding values that were already repaired

The published series contain no gaps, because Honda filled them by copying earlier weeks. Testing a repair against such a copy
would be meaningless, and would favour copying. Voltage and frequency never repeat exactly by themselves, so an exact repeat
from whole weeks earlier gives a copy away. Check: this dates one outage to 14 May 2018, lasting 21.0 days; the dataset paper
reports it as 14 May to 4 June 2018.

## Get the data

Download `final_windows-x64.zip` (2.2 GB) from [Zenodo](https://zenodo.org/records/20115384) into `data/`. Do not unpack it: the
scripts read only the data files inside and never run the program. The first run extracts a 6 MB file (`meters.npz`).

The original files on [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.73n5tb363) (`reduced_data.zip` and `issues.zip`,
login needed) also work, with Honda's own issue labels.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python scripts/00_check_data.py
python scripts/01_run.py --pilot --out pilot --random 10 --holiday 5 --seeds 1   # only a check, on 2021
python scripts/01_run.py            # full run, can be stopped and restarted
python scripts/02_report.py
python scripts/03_demo_data.py      # rebuilds the small file behind the demo
```

## Limits

- Chronos-2 with both sides also gets weather and closed days, so its gain over "past only" cannot be split between them.
- The exact training data of Chronos-2 was not checked against this dataset, which has been public since 2025.
- One building. The hidden gaps are simulated; real outages may cluster at unusual moments.
- Repairs use data from after the gap and measured weather, so this is offline repair, not live monitoring.
- Repairs shorter than about half an hour cannot be detected in 15-minute data and may remain in the truth.
- It repairs known gaps. It does not detect faulty readings.

## Credit

Data: Engel et al., [Scientific Data 2025](https://doi.org/10.1038/s41597-025-05186-3), in the copy published by
[Matěj Klíbr](https://doi.org/10.5281/zenodo.20115384). Meter lists follow
[HRI-EU/MonitoringDatasetAnalysis](https://github.com/HRI-EU/MonitoringDatasetAnalysis). Foundation model:
[Chronos-2](https://arxiv.org/abs/2510.15821). This project is independent and not affiliated with Honda.
