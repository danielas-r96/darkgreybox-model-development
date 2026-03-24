# 04 Implemented Six-State Family

This folder collects the strongest retained variants from the implemented `C_6state_lag` family.

It is deliberately organized as a **tradeoff family**, not as a single final winner. The point of this section is to make the strengths and weaknesses of the mature implemented structure easy to review in one place.

## Start here

- `notebooks/implemented_six_state_family_tradeoff_notebook.ipynb`
- `summaries/best_variants_summary.csv`

## Why this family matters

Compared with the earlier families, this one adds the full implemented six-state structure:
- `Ti`, `Ts`, `Tm`, `Te`, `TwL`, `TwR`
- explicit left/right shared-wall states
- split solar gains and split internal gains
- measured HVAC passed through a lag term
- outdoor-air / infiltration scaling retained explicitly

This was the first family where the project had a realistic chance of balancing:
- short-window fit,
- annual replay,
- late-year behavior,
- and physically interpretable wall-coupling behavior.

## Three canonical variants

- **Balanced tradeoff**: `control_ce_moonshot_55k / cycle00_moonshot_55k_hvac / start 0`
  - `rmse_test = 0.644`
  - `full_replay = 0.910`
  - `late_year = 0.910`
  - Use this one when you want the most defensible overall compromise.

- **Annual specialist**: `control_ce_grand_timing_55k / cycle00_grand_timing_55k_hvac_solar / start 3`
  - `rmse_test = 0.785`
  - `full_replay = 0.824`
  - `late_year = 1.153`
  - Use this one when the main objective is the strongest full-year replay.

- **Late-year specialist**: `control_ce_grand_timing_55k / cycle00_grand_timing_55k_hvac_solar / start 0`
  - `rmse_test = 0.553`
  - `full_replay = 1.004`
  - `late_year = 0.895`
  - Use this one when autumn / winter and difficult late-year windows matter most.

No single row dominates every metric. That is the main reason this folder should be read as a family-level tradeoff study rather than a one-model verdict.

## Autonomous research loop context

The retained six-state branch histories copied into `supporting/branch_results/` contain **2,073 recorded proposals** across:
- `control_ce_moonshot_55k`
- `control_ce_grand_timing_55k`
- `control_ce_grand_solar_55k`

That proposal count understates the actual compute effort, because each proposal is itself evaluated many times during optimization. The family therefore represents **thousands of forward simulations**, not one manual parameter sweep.

This matters scientifically: the current variants are the result of repeated structure edits, solar-handling changes, and autonomous search. They work well enough to be strong report candidates, but they are not proof that the family is finished. There is still room to improve identifiability, seasonal balance, and wall-flux realism.

## How to rerun the loop

Run the loop from the curated repo root with the project environment active. A practical pattern is to keep the research branch fixed and write to a fresh output branch while iterating:

```bash
python autonomous_research_loop/auto_research_loop.py \
  --research-branch control_ce_moonshot_55k \
  --output-branch repro_moonshot_55k \
  --resume

python autonomous_research_loop/auto_research_loop.py \
  --research-branch control_ce_grand_timing_55k \
  --output-branch repro_grand_timing_55k \
  --resume

python autonomous_research_loop/auto_research_loop.py \
  --research-branch control_ce_grand_solar_55k \
  --output-branch repro_grand_solar_55k \
  --resume
```

Notes:
- The current runner accepts `--max-parallel`, but the implementation still executes safely in sequential mode inside one process. If you want real throughput, launch separate branch runs in separate terminals or separate agent sessions.
- AI agents such as **Codex** help materially with this workflow: they are useful for tailing progress logs, comparing candidate registries, summarizing seasonal metrics, generating comparison notebooks, and keeping track of which branches are actually improving.

## Supporting material

- `supporting/balanced_anchor_deep_dive_notebook.ipynb`
- `supporting/diagnostics/Autonomous Best Candidate Comparison.ipynb`
- `supporting/branch_results/`
- `supporting/Final_Experiment_Staged_Multistart_Identifiability_Constrained.ipynb`
