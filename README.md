# Same Signal, Different Associations

Paper artifact for *Same Signal, Different Associations: A Cross-Framework Behavioral
Analysis of Software Engineering Agents*. The observational study covers
**64,408 trajectories** from **126 framework–LLM configurations** across **43 frameworks**,
and a balanced controlled factorial (4 frameworks × 5 models × 40 tasks × 3 replicates).

The artifact contains the values behind the paper's main tables, the minimal inputs needed
to recompute them, and the code for extracting trajectory features and analyzing them.

## Start here

| If you want to … | Go to |
| --- | --- |
| recompute the paper's main results from the included inputs | `python reproduce.py` (below) and [REPRODUCE.md](REPRODUCE.md) |
| parse public logs and extract trajectory features | [Process public trajectories](#process-public-trajectories) |
| find the file and field behind a number in the paper | [Paper tables and artifact files](REPRODUCE.md#paper-tables-and-artifact-files) |
| see what data is included, where it comes from, and what is not included | [DATA.md](DATA.md) |
| run the supplementary analyses (raw-score factorial, task dependence, hierarchical models) | [REPRODUCE.md § Supplementary analyses](REPRODUCE.md#supplementary-analyses-code-only) — code only; their inputs are not in this repository |

## Reproduce the main results

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The command copies `data/` into a temporary directory, recomputes the RQ2/RQ3
meta-analysis, rule-transfer and controlled-factorial estimates there,
and compares every regenerated table with the table in `results/`. Each check prints
`PASS`; any difference stops with `FAILED`. Files in the repository are never modified.

## Process public trajectories

Obtain trajectories and outcome reports using the download instructions in
[SWE-bench Experiments](https://github.com/SWE-bench/experiments#-viewing-logs-trajectories).
Stage the selected submissions under a separate root with the study's
`bash-only/<submission>/` and `verified/<submission>/` layout. The upstream Verified
directory also contains mini-SWE-agent bash-only entries, which go into `bash-only/`
for this workflow. Preserve `trajs/` and the available `logs/` and `results/`
inside each submission directory. The [Docent platform](https://docent.transluce.org/)
provides transcript views of overlapping submissions. Keep raw and parsed logs outside
this repository.

The format-specific parsers map recorded activity to a shared turn with an action,
an observation and, when logged, the model's thought. The dispatcher selects a parser
based on the format. The action classifier assigns semantic categories, such as
exploration, modification and testing.

To parse a single submission from the repository root, replace the raw path and
submission name below. The parser only needs PyYAML. The optional feature processing
steps also use NumPy, SciPy and scikit-learn.

```sh
python -m pip install -r requirements-processing.txt
RAW=/path/to/staged-submissions
WORK=$(mktemp -d)

python -m analysis.save_parsed_trajectories --base-path "$RAW" \
  --subset bash-only --model YOUR_SUBMISSION_DIRECTORY --output-dir "$WORK/parsed"
```

For corpus-level feature extraction, use the commands below with both subsets staged.
They write only to `$WORK`. The action-label steps distinguish directory changes,
file writes and test runs. The outcome join updates the parsed copy at `$WORK/corpus`
after matching the expected outcome counts for the four listed submissions. It reads
the resolved ID list in `results/results.json` or flat per-task reports in
`logs/*/report.json`, according to each submission's format.

```sh
python -m analysis.save_parsed_trajectories --base-path "$RAW" --output-dir "$WORK/parsed"
python -m analysis.reclassify_navigation --src "$WORK/parsed" \
  --dst "$WORK/navigation" --diff "$WORK/navigation_summary.json"
python -m analysis.classify_compound_actions --src "$WORK/navigation" \
  --dst "$WORK/corpus" --diff "$WORK/action_summary.json"
python -m analysis.align_resolution_labels --corpus "$WORK/corpus" \
  --raw-dir "$RAW" --diff "$WORK/outcome_summary.json"

python -m analysis.generate_model_inventory --parsed-dir "$WORK/corpus" \
  --metadata-source-csv data/configurations/model_features.csv --output-dir "$WORK/features"
python -m analysis.trajectory_cfg_analysis --parsed-dir "$WORK/corpus" \
  --subset both --output-dir "$WORK/features"
python -m analysis.rq.per_model_meta_analysis --parsed-dir "$WORK/corpus" \
  --inventory "$WORK/features/metadata/model_inventory.csv" --subset both \
  --output-dir "$WORK/features" --export-trajectory-table "$WORK/trajectory_features.csv"
```

`trajectory_features.csv` contains the 13 continuous features and seven binary
patterns per included trajectory. The binary-pattern thresholds are estimated from
the bash-only subset. Run the CFG step before exporting features and use the same
`--output-dir` for both commands. The exporter reads
`$WORK/features/trajectory_cfg/trajectory_cfg_metrics.csv` to populate the CFG columns.
The exported error and cascade rates use observation text markers. The CFG code
uses its own error pattern rules to identify post-error motifs. To generate the
descriptive taxonomy, run `python -m analysis.rq.taxonomy_from_traces` with the
same `--parsed-dir`, `--inventory` and `--output-dir`. The RQ1 tracer feature
extractor is part of `analysis.rq.rq1_drivers`. After generating the taxonomy,
run it with the same `--parsed-dir` and `--output-dir` and set
`EF_TAXONOMY="$WORK/features/taxonomy_mapping.csv"`.

The inventory generator uses the bundled configuration table for metadata on matching
submissions. The extracted tables depend on the submissions and outcome reports
provided. Use `reproduce.py` to reproduce the published core results from the
supplied inputs.

## Layout

```
reproduce.py              reproduction entry point
requirements.txt          dependency for reproduce.py
requirements-extra.txt    additional dependencies for the supplementary analyses
requirements-processing.txt  dependencies for parsing and feature extraction
analysis/
  parsers/                format dispatch, turn extraction and action classification
  rq/                     shared trajectory metrics, feature tables and taxonomy
  meta/                   per-configuration meta-analysis: RQ2 posterior directions, RQ3
                          imbalance-aware variance and moderators, task dependence
  transfer/               single-feature rule transfer
  factorial/              controlled factorial: cell intervals, interaction contrasts,
                          variance decomposition
  hierarchical/           conditional two-stage and crossed hierarchical models
data/                     inputs to the analyses
  effects/                per-configuration effect sizes (RQ2 patterns, RQ3 features)
  configurations/         per-configuration metadata and aggregate features
  meta/                   analytic-variance summary carried into the RQ3 recompute
  trajectories/           per-trajectory metrics for rule transfer
  factorial/              per-run factorial outcomes
results/                  values reported in the paper
  corpus/  rq1/  rq2/  rq3/  transfer/  factorial/
```

## Citation

```bibtex
@unpublished{samesignal2026,
  title  = {Same Signal, Different Associations: A Cross-Framework
            Behavioral Analysis of Software Engineering Agents},
  author = {Wei Ma and Zhi Chen and Jingxu Gu and Tianlin Li
            and Shangqing Liu and Lingxiao Jiang},
  year   = {2026}
}
```

## License

MIT for the code and outputs authored by this project; see [LICENSE](LICENSE), which also
records the licenses of third-party code in the repository's history.
