# DarkGreyBox Model Development

This repository is a curated, presentation-ready copy of a grey-box building
thermal modeling project centered on model-structure development, comparison,
 and reproducibility.

It is intentionally smaller than the original working repository and is
organized to make three things easy to understand:

1. the progression across model families
2. the strongest representative notebooks inside each family
3. the code and autonomous-search outputs that a future contributor would need to continue the work

## Open first

- `curated_model_families/README.md`
- `curated_model_families/04_implemented_six_state_family/README.md`
- `curated_model_families/04_implemented_six_state_family/notebooks/implemented_six_state_family_tradeoff_notebook.ipynb`
- `scripts/ida_prn_pipeline/README.md`

## Project framing

This curated copy no longer treats the project as a single-winner story.

The main value of the work is the documented progression:
- early single-zone behavior,
- indoor-envelope separation,
- explicit shared-wall RC structure,
- and the implemented six-state family found through autonomous search.

Inside the implemented six-state family, the repository now keeps **three canonical variants** rather than one universal final answer:
- a balanced tradeoff row,
- an annual specialist,
- and a late-year specialist.

## Quickstart

If you are reviewing the project for the first time:

1. Read `curated_model_families/README.md`.
2. Step through the four family folders in order.
3. Open the implemented six-state tradeoff notebook once the four-family
   progression is clear.
4. If you want to continue the work, inspect
   `darkgreybox/darkgreybox/models.py`, `autonomous_research_loop/`, and
   `scripts/ida_prn_pipeline/`.

## Minimal environment setup

The curated repository is easiest to run from a fresh virtual environment with
the bundled `darkgreybox` package installed in editable mode.

```bash
cd darkgreybox-model-development
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./darkgreybox[dev]
```

After that:

- use `scripts/ida_prn_pipeline/` to rebuild a master CSV from fresh IDA ICE
  exports
- use `curated_model_families/` as the main review path
- use `curated_model_families/` plus the six-state tradeoff notebook if you
  want the clearest public-facing review path

## Repo structure

- `curated_model_families/`: the model-development story, organized by family
- `autonomous_research_loop/`: the implemented autonomous search code
- `autonomous_research_loop_output/`: copied branch outputs used by the curated notebooks
- `darkgreybox/`: package/library code, including the curated family model definitions
- `data/`: minimal data subset needed by the curated notebooks
- `scripts/ida_prn_pipeline/`: top-level PRN/CSV pipeline for rebuilding a master CSV from IDA ICE exports
- `notebooks/`: legacy supporting notebook material retained for provenance; not the recommended entry point
- `final experiment/`: legacy validation utilities retained for provenance; not part of the main curated story

## Family review order

1. `01_early_single_zone`
2. `02_indoor_envelope`
3. `03_shared_wall_rc`
4. `04_implemented_six_state_family`

## Note on provenance

This curated repository was copied from a larger working archive. The original archive remains unchanged. This copy exists to make the project reviewable by:
- professors / examiners
- public GitHub readers
- future contributors

## Suggested GitHub presentation

If this repository is published, the best landing flow is:

1. open the curated family index
2. inspect the family-by-family progression
3. compare the retained representative notebooks
4. open the implemented six-state family notebook
5. inspect `models.py`, the PRN pipeline, and the autonomous loop code if you
   want to reproduce or extend the work

## Reproducibility notes

- The canonical family implementations live in `darkgreybox/darkgreybox/models.py`.
- The mature six-state family is also used by `autonomous_research_loop/auto_research_loop.py`, which preserves the larger search workflow and scoring logic.
- The master three-zone dataset used throughout the curated repo is in `data/csv files/3 zone - dynamic/three_zone_master_final.csv`.
- The scripts needed to rebuild a similar master CSV from fresh IDA ICE exports are exposed at `scripts/ida_prn_pipeline/`.

## What this public copy excludes

The private LaTeX report workspace was intentionally left out of this public
copy. The repository is meant to stand on its own through:

- the family-by-family notebook progression
- the retained autonomous-search outputs
- the package code in `darkgreybox/`
- the data-preparation pipeline in `scripts/ida_prn_pipeline/`
