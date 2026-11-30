# Data

## Sources

- **Observational corpus.** Public submissions to the
  [SWE-bench Experiments repository](https://github.com/SWE-bench/experiments)
  (bash-only and Verified leaderboards), parsed into per-turn actions and summarised per
  trajectory and per configuration. A configuration is one leaderboard submission
  (one framework–LLM pairing), identified by its submission directory name. The analysed
  corpus is 64,408 trajectories from 126 configurations across 43 frameworks.
- **Controlled factorial.** Runs by the authors: 4 frameworks (Agentless, mini-swe-agent,
  SWE-Agent, OpenHands) × 5 open-weight models × 40 SWE-bench Verified tasks × 3 replicates,
  graded with the official SWE-bench harness (FAIL_TO_PASS / PASS_TO_PASS).

Everything included here is a numeric or categorical table derived from these sources:
benchmark task identifiers, configuration names, outcome labels, behavioural metrics,
effect sizes and fitted statistics. No trajectory text, prompts, model outputs or patches
are included.

## Included files

`data/` holds inputs the analysis code reads; `results/` holds values the paper reports.
See [Paper tables and artifact files](REPRODUCE.md#paper-tables-and-artifact-files) for the result index.

### Inputs (`data/`)

| File | Content |
| --- | --- |
| `data/effects/rq2_*.csv` (7), `data/effects/rq3_*.csv` (13) | per-configuration effect (signed Cramér's V for binary patterns; rank-biserial r for continuous features), its analytic variance, framework and LLM family |
| `data/configurations/model_features.csv` | one row per configuration: metadata, resolution rate and aggregate behavioural features |
| `data/meta/rq3_analytic_summary.csv` | analytic-variance I², pooled mean and OLS R² per continuous feature; carried into the RQ3 recompute as comparison columns |
| `data/trajectories/trajectory_cfg_metrics.csv` | one row per trajectory: configuration, task id, resolved, and the control-flow-graph and error metrics used by rule transfer |
| `data/factorial/run_outcomes_normalized.csv` | 2,400 rows, one per factorial run: replicate, framework, model, task, has_patch, modifies_existing, resolved (normalized scoring) |

### Paper values (`results/`)

| File | Content |
| --- | --- |
| `results/corpus/dataset_by_type.csv` | configurations, trajectories and resolution rate per trajectory type, plus the overall row |
| `results/rq1/tracer_variance.csv` | 27 tracer × feature Kruskal–Wallis tests: η², p, trajectories, frameworks |
| `results/rq1/tracer_paired_tests.csv` | paired Wilcoxon tests for each tracer, framework pair and feature |
| `results/rq1/within_type_comparisons.csv` | 54 within-type framework-vs-LLM variance comparisons |
| `results/rq1/within_type_summary.json` | per-type and overall summary of those comparisons |
| `results/rq2/patterns.csv` | K, pooled effect and I² for the seven binary patterns |
| `results/rq2/direction_posterior_summary.csv` | posterior direction splits for the seven binary patterns |
| `results/rq2/moderators.csv` | K, OLS moderator R² (framework, LLM family) and permutation p-values for the binary patterns |
| `results/rq3/features.csv`, `results/rq3/summary.json` | RQ3 under the imbalance-aware variance: K, pooled r, I², direction splits, pseudo-R²; counts across features |
| `results/rq3/moderators.csv` | K, OLS R² and permutation p-values for the continuous features (the paper's RQ3 R² are the pseudo-R² above) |
| `results/transfer/rule_transfer.csv` | transfer of single-feature decision rules across configuration pairs |
| `results/factorial/cell_intervals.csv` | 20 factorial cell resolution rates with task-paired intervals (normalized) |
| `results/factorial/interactions.csv` | 60 task-paired framework × model interaction contrasts (normalized) |
| `results/factorial/variance_decomposition_raw.json` | two-way ANOVA on cell means (partial η²) and crossed mixed model, per outcome (raw) |
| `results/factorial/variance_decomposition_normalized.json` | the same under the normalized convention |

**Scoring conventions.** *Raw* scores each prediction exactly as the framework submitted it.
*Normalized* rescores, with created-file blocks removed, the cells of the one framework
whose submissions include files the agent created while working (SWE-Agent); every other
cell has the same score under both conventions. The per-run table, cell intervals and
contrasts are normalized. The partial η² in the paper's RQ1 section is raw; the appendix
reports both.

### Provenance

Included files match the analysis outputs. The five tables below retain the rows or
columns that the paper reports or the analysis code reads. In
`results/factorial/cell_intervals.csv`, the zero-success cell uses the one-sided 97.5%
Clopper-Pearson upper limit on 40 tasks, as reported in Table 11.

| Included file | Reduction | sha256 of the full source file |
| --- | --- | --- |
| `results/rq2/patterns.csv` | columns `pattern, n_models, weighted_mean, i2` of the per-pattern meta-analysis table | `1b9dc9b0f53b2b4adc6441c7426d174c0380d0990dcdd9b6913c8fa9e62c60e9` |
| `data/meta/rq3_analytic_summary.csv` | columns read by `analysis/meta/rq3_continuous.py` | `ab1f3b3a57a701a68b432f56501f5d1bc256773e1854b18b3d94ecf6b249f010` |
| `results/rq2/moderators.csv` | K, R² and permutation p-value columns | `72a86a6a2532d60b46a59796961cf65b01a1c53a924570468b6bb4935e1c4c09` |
| `results/rq3/moderators.csv` | K, R² and permutation p-value columns | `f94698915784f1289d84597374bbaff9fb7d49f42cd82489a80f2039335db7f6` |
| `results/rq2/direction_posterior_summary.csv` | the seven binary-pattern rows | `12db1bf177f63d1ccfd5d2309213370b4afc795f80777a266851641d6a648210` |

The columns removed from the two per-feature meta-analysis tables include per-configuration
sign counts under the analytic variance; the paper's direction splits come from the
posterior criterion instead (`results/rq2/direction_posterior_summary.csv`,
`results/rq3/features.csv`).

## Not included

| Material | Why | What is provided instead |
| --- | --- | --- |
| Raw and parsed trajectories, prompts, model outputs, patches | third-party content, size | SWE-bench Experiments is the public source; per-trajectory metrics for rule transfer are included |
| Per-trajectory analysis table used by the supplementary analyses | not included | field list in [REPRODUCE.md](REPRODUCE.md#supplementary-analyses-code-only) |
| Controlled-run predictions (patches) and harness reports | model outputs; run data | per-run outcomes (`data/factorial/run_outcomes_normalized.csv`) |
| Results of the supplementary analyses (task dependence, conditional and crossed hierarchical models, other controlled experiments) | outside the main-table scope | the code in `analysis/` and run notes in REPRODUCE.md |

No DOI-indexed archive of the full corpus is claimed by this repository.
