# Analysis plan

Written on 26 December 2026, before the real data was downloaded. The code had only been run on fake data
(`scripts/make_fake_data.py`). Any later change is listed at the bottom.

**Question.** When a building's energy meter goes silent, how close does a repair come to what really happened, does it
survive days when demand really changes, and is its stated uncertainty honest?

**Data.** Honda Research Institute Europe's company building, 2018 to 2023, 15-minute values: grid electricity, electricity
used for cooling, and heating. The published series are already repaired, so every value that Honda's issue labels mark as
repaired is excluded, both as truth and as the source of a copy. A quarter-hour counts as repaired when more than a third
of it was, in any meter behind the series.

**Hidden gaps.** 1 hour, 6 hours, 1 day and 3 days. Per series and length: 150 random gaps, plus a separate 75 where the gap,
or the week-earlier stretch that would be copied, touches a public holiday in Hesse or 24 and 27 to 31 December.

**Years.** Train 2018 to 2020, calibrate intervals on 2021, test on 2022 and 2023.

**Methods.**
1. Copy last week: the rule Honda used for gaps of 15 minutes and more.
2. Straight line. 3. Mean of the last 4 weeks.
4. Chronos-2, a pretrained time-series foundation model, used as a plain forecaster.
5. Chronos-2 from both sides of the gap, with weather and closed days. No training on this building.
6. Conditional normalizing flow, trained on this building (3 seeds).
7. Quantile network with exactly the flow's inputs (3 seeds). If it matches the flow, generating whole curves adds nothing.

**Measures.** Mean absolute error relative to copying last week, on the same gaps. 95 % bootstrap over calendar weeks. CRPS,
and coverage of 80 % intervals before and after conformal calibration. No correction for multiple comparisons.
- A. *Main result.* Relative error on random gaps, by gap length.
- B. The same around closed days against ordinary days.
- C. Error when the repair is matched to the energy that the cumulative counter shows after the outage.
- D. Coverage of the intervals, on random gaps and around closed days.

**Expectation.** Methods that see both sides win for short gaps. Copying does worst around closed days. Calibrated intervals
still cover too little there, because 2021 calibration gaps are mostly ordinary days. Reported whatever comes out.

## Changes after seeing real data

Made on 26 December 2026, before any gap was hidden in the test years 2022 and 2023. Until then only the amount of usable
data, the size of the values and one pilot on 2021 had been looked at.

1. **Source.** Dryad blocks downloads for new accounts, so the data comes from a public copy on Zenodo
   (10.5281/zenodo.20115384), which holds each meter separately at 15 minutes. The three series are added up as Honda did.
2. **Repaired values are found by their fingerprint, not by labels**, because that copy has no issue labels. Honda filled longer
   gaps by copying all channels from whole weeks earlier. A quarter-hour is excluded when at least two channels (grid
   voltages and frequency; for heating, the two water temperatures) exactly repeat their value from the same number of weeks
   earlier, or when two grid channels do not move at all. One slot is added on both sides.
   Check: it dates an outage in the design studio to 14 May 2018, 21.0 days, which the dataset paper reports as
   14 May to 4 June 2018. With shifts that are not whole weeks it marks 0.00 to 0.02 % of electricity and 0.2 % of heating.
   It cannot see repairs shorter than about half an hour.
3. **Swapped meters.** Both office transformer meters were replaced in September 2020 and are missing for about six days, which
   makes total electricity falsely low. Those days are excluded.

## Outcome

Full run on 26 December 2026. Partly as expected: seeing both sides
helped for short gaps, but Chronos-2 with past data only still beat the straight line and both trained models there. Not as expected: copying did not do
worse around closed days, and calibrated intervals did not cover less there. No analysis was changed after the full run.
