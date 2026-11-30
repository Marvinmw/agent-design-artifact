# Reproduction

Use the included inputs to check the core results. For the pipeline from public logs
to trajectory features, see [Process public trajectories](README.md#process-public-trajectories).

## Reproduce the main results

Run from the repository root with Python 3.11–3.14 and the pinned NumPy dependency
in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The script copies `data/` to a temporary directory and compares its generated
outputs with the saved files in `results/`.

## Paper tables and artifact files

**Recompute** means `reproduce.py` calculates the listed values from included inputs.
**Check summary** means it checks a reported count or aggregate against saved estimates.
**Inspect** means the saved values are available for direct comparison with the paper.
The paper rounds displayed values.

| Paper location | Result files | Key fields | Verification |
| --- | --- | --- | --- |
| Abstract and Table 7 | [dataset_by_type.csv](results/corpus/dataset_by_type.csv) | `architecture`, `models`, `trajectories`, `frameworks`, `resolution_rate` | **Check summary** for overall totals. **Inspect** the per-type rows. |
| Table 9 | [tracer_variance.csv](results/rq1/tracer_variance.csv), [tracer_paired_tests.csv](results/rq1/tracer_paired_tests.csv) | `tracer`, `n_trajectories`, `eta_squared`, `kruskal_pvalue`, `framework_a`, `framework_b`, `n_paired`, `wilcoxon_pvalue` | **Check summary** for 25 of 27 large effects. **Inspect** the saved tests and summarize paired significance at p < 0.001 by tracer. |
| Table 10 | [within_type_summary.json](results/rq1/within_type_summary.json), [within_type_comparisons.csv](results/rq1/within_type_comparisons.csv) | `per_type`, `fw_wins`, `total_comparisons`, `fw_gt_llm` | **Check summary** for 40 of 54 comparisons. **Inspect** the per-type results. |
| Table 11 and §5.1 / A.2 interaction contrasts | [cell_intervals.csv](results/factorial/cell_intervals.csv), [interactions.csv](results/factorial/interactions.csv) | `resolved_pct`, `ci_task_lo`, `ci_task_hi`, `sign_reversal`, `interaction_pp`, `se_pp`, `t_stat` | **Recompute** from [normalized run outcomes](data/factorial/run_outcomes_normalized.csv). |
| §5.1 and A.2, partial η² | [raw estimates](results/factorial/variance_decomposition_raw.json), [normalized estimates](results/factorial/variance_decomposition_normalized.json) | `resolved.anova_cell_means.<term>.partial_eta2` for model, framework and interaction | **Inspect** the raw scores. **Recompute** the normalized scores from the included run outcomes. |
| Table 12 | [patterns.csv](results/rq2/patterns.csv), [direction_posterior_summary.csv](results/rq2/direction_posterior_summary.csv), [moderators.csv](results/rq2/moderators.csv) | `n_models`, `weighted_mean`, `i2`, `n_pos_sign`, `n_neg_sign`, `n_no_direction`, `minority_share_sign`, `fw_r2`, `llm_r2`, `fw_perm_p` | **Recompute** pooled effects, heterogeneity and direction counts from `data/effects/rq2_*.csv`. **Inspect** moderator R² and the † permutation test. |
| Table 13 and §5.3 feature totals | [features.csv](results/rq3/features.csv), [summary.json](results/rq3/summary.json), [moderators.csv](results/rq3/moderators.csv) | `K`, `ebar_fixed`, `pos`, `neg`, `no_direction`, `minority`, `i2`, `band`, `pseudo_r2_fw`, `pseudo_r2_llm`, `fw_perm_p`, `llm_perm_p` | **Recompute** the feature table and summary from the per-configuration effects and bundled metadata. **Inspect** the † and ‡ permutation tests. |
| Table 14 | [rule_transfer.csv](results/transfer/rule_transfer.csv) | `pairs`, `median_transferred`, `median_when_above_chance`, `share_no_better_than_chance`, `share_worse_than_chance`, `median_own_ceiling`, `median_gap_to_ceiling` | **Recompute** from the [per-trajectory metrics](data/trajectories/trajectory_cfg_metrics.csv) and [configuration metadata](data/configurations/model_features.csv). |
| Table 17 | [RQ2 directions](results/rq2/direction_posterior_summary.csv), [RQ3 features](results/rq3/features.csv) | Positive, negative and no-direction counts and minority shares listed above | **Recompute** the underlying counts and shares. Select the seven signals shown in the paper. |
| Table 21 | [RQ2 moderators](results/rq2/moderators.csv), [RQ3 moderators](results/rq3/moderators.csv) | `fw_r2`, `llm_r2`, `fw_perm_p`, `llm_perm_p` | **Inspect** the saved R² and permutation p-values. |
| Table 22 | [RQ2 directions](results/rq2/direction_posterior_summary.csv), [RQ3 features](results/rq3/features.csv) | RQ2 `n_pos_sign`, `n_neg_sign`, `n_pos_rope_*`, `n_neg_rope_*`; RQ3 `pos`, `neg`, `rope05`, `rope10` | **Recompute** the underlying counts at the three thresholds. |

## Supplementary analyses (code only)

These scripts cover the supplementary analyses reported in the paper. Their inputs are not
included; the notes below describe the files each script needs.

Install `requirements-extra.txt` (NumPy, SciPy, pandas, statsmodels). Run each command from
the repository root; every script accepts explicit input and output paths.

### Per-trajectory analysis table (input to the next three)

Generate this CSV with `--export-trajectory-table` in
[Process public trajectories](README.md#process-public-trajectories). The table has one
row per included trajectory with at least one turn. The scripts read these columns:

- `subset` (`bash-only` or `verified`) and `model` (submission directory); a configuration
  is `subset/model`
- `instance_id` (SWE-bench task id) and `resolved` (`True`/`False`)
- the 13 continuous features: `mean_turns`, `explore_ratio`, `modify_ratio`, `test_ratio`,
  `error_rate`, `cascade_rate`, `repetition_rate`, `cfg_motif_entropy`,
  `cfg_transition_entropy`, `cfg_self_loop_rate`, `cfg_revisit_rate`, `cfg_backtrack_rate`,
  `cfg_post_error_motif_ratio`
- the seven binary pattern indicators (`True`/`False`): `P1_navigate_before_modify`,
  `P2_moderate_exploration`, `P3_shorter_cascades`, `P4_early_recovery`,
  `P5_shorter_trajectory`, `P6_low_late_entropy`, `P7_test_after_modify`

### Task dependence (high-overlap subsets and difficulty strata)

```sh
python analysis/meta/task_dependence.py --table TABLE.csv --only a5a6   --out-dir OUT/
python analysis/meta/task_dependence.py --table TABLE.csv --only binary --out-dir OUT/
```

`a5a6` covers the 13 continuous features, `binary` the seven patterns. The script imports
`hm_var` from `analysis/meta/imbalance_aware_variance.py`. These two modes use no random
numbers; the seed in the script applies only to the `a3` bootstrap.

### Conditional hierarchical model (task-stratified conditional logit, then a hierarchy)

```sh
H=analysis/hierarchical
python $H/filter_outcome_variation.py --table TABLE.csv --out FILTERED.csv
mkdir -p OUT LOGS
for f in mean_turns error_rate test_ratio explore_ratio modify_ratio repetition_rate \
         cascade_rate cfg_motif_entropy cfg_transition_entropy cfg_self_loop_rate \
         cfg_revisit_rate cfg_backtrack_rate cfg_post_error_motif_ratio; do
  python $H/conditional_two_stage.py --table FILTERED.csv --features $f --core-tasks-only \
      --maxiter 3000 --out-dir OUT/ > LOGS/$f.log
done
python $H/aggregate_two_stage.py OUT/ LOGS/
```

- The filter drops configurations whose resolved or unresolved count is zero.
- `--core-tasks-only` keeps tasks attempted by at least 90% of configurations.
- Stage 2 uses the priors and seed written in the script, and reports direction shares at
  δ = 0 and δ = 0.1.
- Each feature's stage 1 is a large BFGS fit; run features as separate processes and limit
  the BLAS threads of each.
- A few near-separated configurations make the stage-1 information matrix singular in some
  directions. Their standard errors come from a pseudo-inverse, and the script flags
  configurations with implausible slopes or standard errors and excludes them from stage 2.
- The aggregate is written to `OUT/conditional_two_stage_all.csv`.

### Crossed hierarchical model

```sh
python analysis/hierarchical/crossed_glmm.py --table FILTERED.csv --core-tasks-only \
    --vb-maxiter 6000 --out-dir OUT/
```

This is variational Bayes with task and configuration random intercepts and
configuration-specific random slopes. A fit counts as converged unless the optimiser warns
that it did not converge.

### Raw-score factorial ANOVA

```sh
python analysis/factorial/variance_decomposition.py --inventory CELL_INVENTORY.csv \
    --eval-dir EVAL_DIR/ --manifest TASK_MANIFEST.json --patches raw --out-dir OUT/
```

Inputs:

- **Cell inventory:** one row per `replicate, framework, model` cell.
- **Harness reports:** one SWE-bench report per cell, named after the cell
  (`<replicate>__<framework>__<model>`), with `resolved_ids`. A `.normalized` sibling is
  used only under `--patches normalized`.
- **Task manifest:** `{"instances": [...]}` with the 40 task ids.
- **Optional:** per-cell id lists for `has_patch` / `modifies_existing`, next to the
  inventory.

Every cell in the inventory enters the ANOVA. The paper's factorial is the 60 cells of five
models (GLM-4.5-Air, Devstral-Small-2507, gpt-oss-120b, Qwen3-30B-A3B-Instruct-2507,
Qwen3-32B) under four frameworks and three replicates. Under `--patches raw` no
`.normalized` report is read. Outputs: `run_outcomes.csv` and `variance_decomposition.json`.

## Environment record

`reproduce.py` needs only NumPy, pinned in `requirements.txt`.

The supplementary analyses were run for the paper on the project's analysis server with
CPython 3.12.3 (Ubuntu), NumPy 2.5.2, SciPy 1.18.1, pandas 3.0.5 and statsmodels 0.15.0. This
is a record of that environment, not an installation requirement; `requirements-extra.txt`
gives version floors that are installable from PyPI. Results from a different environment
should be compared with the paper, not assumed identical, particularly for the iterative
fits (the conditional model's stage 1 and the crossed model's variational fit).
