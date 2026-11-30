# Integration status

4 of 4 domains are final. Results in this folder are final.

| Domain | Owner | Source | Final | Stub data | Indicators in the score |
|---|---|---|---|---|---|
| climate | Climate member | teammate submission, converted from climate_full_cleaned.csv | yes | no | temp_anomaly, co2_ppm, owid_co2_per_capita, owid_methane, owid_nitrous_oxide |
| mortality | Birth and death rate member | teammate submission, converted from crude-death-rate.csv | yes | no | annual_crude_death_rate |
| disasters | Integrator | integrator's module | yes | no | disaster_deaths_pm_log |
| pandemic | Integrator | integrator's module | yes | no | covid_deaths_pm_log |

## Still to do

- [ ] Run `python -m integration.combine` again and compare `results_summary.json` with the report.
- [ ] Copy every changed number into the report (docs/guide.html, section 5), then rebuild the web page with `python -m tools.build_report_page <report.docx>`.

Index peak year: 2021. Periods: {'calm': 45, 'stressed': 14, 'crisis': 7}.
