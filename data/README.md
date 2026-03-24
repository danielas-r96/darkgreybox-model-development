# Curated Data

This folder contains the minimum data retained for the curated repository.

Main reference dataset:

- `/Users/danielsalinas/Desktop/DTU/darkgreybox-model-development/data/csv files/3 zone - dynamic/three_zone_master_final.csv`

Why this file matters:

- it is the master three-zone time series used by the curated shared-wall and
  six-state workflows
- it contains the exported IDA ICE variables and weather-derived solar channels
  discussed in the report appendix
- it is the target shape that the top-level
  `/Users/danielsalinas/Desktop/DTU/darkgreybox-model-development/scripts/ida_prn_pipeline/`
  workflow rebuilds from fresh exports

If you want the variable-by-variable definitions for that master CSV, see:

- the report appendix table `A.2 Exported variables and their roles`
- the top-level pipeline README in `scripts/ida_prn_pipeline/`
