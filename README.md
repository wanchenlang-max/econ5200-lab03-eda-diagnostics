# Pipeline Health Check — EDA, Corruption & Distribution Shift

## Objective
I checked whether a merged economic panel was suitable for prediction and whether new inputs still resembled training data.

## Methodology

- I used the course worked solution to review five issues involving GDP signs, life expectancy in months, duplicate country-years, mixed trade scales and GDP units.
- I compared a minimal ydata-profiling report with explicit range and key checks.
- I used the supplied eda_utils.py functions to summarize data, flag records and measure distribution shift with PSI.
- I tested an AI-assisted dashboard with editable bounds and training versus inference histograms.

## Key findings
GDP PSI reached **2.4589** after the simulated change. The trade and life expectancy warnings also appeared at the lower cutoff even though those variables were unchanged. The key check caught repeated country-years that an exact-row comparison missed.


