# Results

1,800 random gaps and 900 gaps around closed days, hidden in 2022 and 2023. Error of a repair divided by the error of copying last week: below 1 is better than Honda's rule. Brackets: 95 % bootstrap interval over calendar weeks.

## Error by gap length, random gaps

|                                 | 1 h               | 6 h               | 1 day             | 3 days            | All               |
|:--------------------------------|:------------------|:------------------|:------------------|:------------------|:------------------|
| Copy last week (Honda's rule)   | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Straight line                   | 0.46 [0.41, 0.52] | 0.61 [0.57, 0.67] | 0.83 [0.77, 0.89] | 0.89 [0.83, 0.95] | 0.70 [0.66, 0.74] |
| Mean of 4 weeks                 | 0.92 [0.86, 0.98] | 0.95 [0.90, 1.00] | 0.92 [0.87, 0.96] | 0.93 [0.88, 0.98] | 0.93 [0.89, 0.97] |
| Chronos-2, past only            | 0.33 [0.29, 0.37] | 0.49 [0.45, 0.52] | 0.60 [0.57, 0.63] | 0.70 [0.67, 0.73] | 0.53 [0.50, 0.55] |
| Chronos-2, both sides + weather | 0.29 [0.26, 0.33] | 0.41 [0.38, 0.44] | 0.50 [0.47, 0.53] | 0.56 [0.53, 0.60] | 0.44 [0.42, 0.46] |
| Quantile network                | 0.46 [0.42, 0.51] | 0.56 [0.53, 0.60] | 0.64 [0.61, 0.67] | 0.74 [0.70, 0.78] | 0.60 [0.57, 0.63] |
| Normalizing flow                | 0.47 [0.42, 0.51] | 0.55 [0.51, 0.59] | 0.64 [0.61, 0.66] | 0.73 [0.70, 0.77] | 0.60 [0.57, 0.62] |

## Error by series, random gaps

|                                 | electricity       | cooling_power     | heating           |
|:--------------------------------|:------------------|:------------------|:------------------|
| Copy last week (Honda's rule)   | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Straight line                   | 0.67 [0.60, 0.75] | 0.81 [0.73, 0.88] | 0.62 [0.58, 0.66] |
| Mean of 4 weeks                 | 0.90 [0.84, 0.96] | 0.98 [0.93, 1.04] | 0.91 [0.85, 0.97] |
| Chronos-2, past only            | 0.52 [0.47, 0.56] | 0.54 [0.50, 0.57] | 0.53 [0.49, 0.56] |
| Chronos-2, both sides + weather | 0.41 [0.37, 0.44] | 0.48 [0.44, 0.51] | 0.44 [0.40, 0.47] |
| Quantile network                | 0.58 [0.54, 0.63] | 0.66 [0.61, 0.71] | 0.56 [0.53, 0.60] |
| Normalizing flow                | 0.57 [0.53, 0.61] | 0.66 [0.61, 0.71] | 0.56 [0.53, 0.60] |

## Around closed days

The gap, or the week that would be copied into it, touches a public holiday or the Christmas break.

|                                 | Ordinary days     | Around closed days   |
|:--------------------------------|:------------------|:---------------------|
| Copy last week (Honda's rule)   | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00]    |
| Straight line                   | 0.68 [0.64, 0.72] | 0.72 [0.64, 0.83]    |
| Mean of 4 weeks                 | 0.92 [0.88, 0.96] | 0.98 [0.88, 1.08]    |
| Chronos-2, past only            | 0.52 [0.50, 0.55] | 0.53 [0.49, 0.57]    |
| Chronos-2, both sides + weather | 0.44 [0.41, 0.46] | 0.43 [0.39, 0.48]    |
| Quantile network                | 0.59 [0.56, 0.62] | 0.61 [0.54, 0.67]    |
| Normalizing flow                | 0.59 [0.56, 0.61] | 0.60 [0.54, 0.66]    |

Absolute error (in units of the usual spread):

| method                          |   Ordinary days |   Around closed days |
|:--------------------------------|----------------:|---------------------:|
| Copy last week (Honda's rule)   |           0.892 |                0.864 |
| Straight line                   |           0.607 |                0.625 |
| Mean of 4 weeks                 |           0.818 |                0.847 |
| Chronos-2, past only            |           0.467 |                0.457 |
| Chronos-2, both sides + weather |           0.389 |                0.373 |
| Quantile network                |           0.526 |                0.523 |
| Normalizing flow                |           0.523 |                0.518 |

## When the meter's counter gives the total energy

After most outages the cumulative counter shows how much energy was used, only not when. Each repair is shifted to match that total. Ratio to copying last week with the same shift; the 1-hour gaps are included.

|                                 | Error             |
|:--------------------------------|:------------------|
| Copy last week (Honda's rule)   | 1.00 [1.00, 1.00] |
| Straight line                   | 0.81 [0.78, 0.84] |
| Mean of 4 weeks                 | 0.82 [0.80, 0.84] |
| Chronos-2, past only            | 0.68 [0.66, 0.69] |
| Chronos-2, both sides + weather | 0.60 [0.59, 0.62] |
| Quantile network                | 0.75 [0.73, 0.77] |
| Normalizing flow                | 0.74 [0.73, 0.76] |

## Are the 80 % intervals honest?

Calibrated on 2021. Methods without their own interval get a constant one.

| method                          | Raw, random gaps   | Calibrated, random gaps   | Calibrated, closed days   |   Width after calibration |   CRPS |
|:--------------------------------|:-------------------|:--------------------------|:--------------------------|--------------------------:|-------:|
| Copy last week (Honda's rule)   |                    | 79 %                      | 79 %                      |                     3.024 |        |
| Straight line                   |                    | 79 %                      | 79 %                      |                     2.058 |        |
| Mean of 4 weeks                 |                    | 78 %                      | 77 %                      |                     2.538 |        |
| Chronos-2, past only            | 75 %               | 82 %                      | 82 %                      |                     1.456 |  0.365 |
| Chronos-2, both sides + weather | 80 %               | 82 %                      | 83 %                      |                     1.257 |  0.305 |
| Quantile network                | 75 %               | 77 %                      | 79 %                      |                     1.571 |  0.424 |
| Normalizing flow                | 73 %               | 77 %                      | 79 %                      |                     1.549 |  0.422 |

## Spread over training seeds (mean error)

| method           |   min |   max |   count |
|:-----------------|------:|------:|--------:|
| Normalizing flow | 0.526 | 0.529 |       3 |
| Quantile network | 0.53  | 0.531 |       3 |
