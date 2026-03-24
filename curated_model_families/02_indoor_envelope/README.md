# 02 Indoor-Envelope

## Purpose

Separate indoor-air dynamics from slower envelope-like dynamics using a `Ti, Te` structure before adding shared-wall coupling.

## Public runnable notebooks

These are the two indoor-envelope notebooks that should be treated as the public, reproducible representatives of this family:

- `notebooks/darkgrey_TiTeQgain_FULLYEAR.ipynb`
  - Reproducible, end-to-end runnable notebook using the preserved 5-minute no-cooling `Ti, Te` + lumped-gain dataset.
  - Good reference for the basic indoor-envelope fit with historical metrics reproduced from a fresh fit.

- `notebooks/darkgrey_TiTeQsolar_CLEAN.ipynb`
  - Reproducible, end-to-end runnable notebook using the preserved 5-minute no-cooling dataset with an explicit solar term.
  - Best companion to `Qgain` when showing how the solar-input branch was explored within the `Ti, Te` family.

## Supporting notebooks

- `supporting/darkgrey_poc_demo_03.ipynb`
- `supporting/darkgrey_poc_demo_03_realdata.ipynb`
- `supporting/demo_01_TiTe_realdata_READY.ipynb`

These are useful context notebooks, but they are no longer the public face of the family.

## Historical unresolved notebooks

- `historical_unresolved/darkgrey_TiTeQdistQhc_FULLYEAR_REPORTREADY.ipynb`
  - Historical disturbance-aggregation + HVAC-scaling variant (`TiTeQdistQhc`).
  - Depends on a missing one-minute cooling export that is not present in the curated repo.

- `historical_unresolved/darkgrey_TiTeQgainsQhc_FULLYEAR_REPORTREADY.ipynb`
  - Historical split-gains + HVAC notebook preserved for lineage, but not part of the public runnable set.

## Recommendation for the public repo

Treat `Qgain` and `Qsolar` as the only public runnable indoor-envelope notebooks.
Keep the other notebooks as secondary or historical context.

## Why this family matters

This is the first family that becomes strongly physically interpretable while still staying simpler than the final shared-wall and six-state families.
