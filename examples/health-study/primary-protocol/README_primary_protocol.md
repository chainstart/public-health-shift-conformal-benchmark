# Original stratified primary protocol

Read ../PROTOCOL_MAP.md first. Run the commands below from this directory.

The immutable `paper-release` commit is 2ef735d198037e5badd2cbe1fedf47a0f8f4dcfa of https://github.com/chainstart/public-health-shift-conformal-benchmark. `archived-release/` preserves its code, aggregate per-run metrics, tables, citation and license. No raw patient or survey records are included. This directory supplies the original-protocol source and aggregate reference evidence.

The primary protocol retains stratified allocation and calibration draws, the 100-label floor, higher quantile, pooled thresholds for classes with fewer than twenty labels, argmax completion and one draw per budget/seed. Original clipped weighting uses unlabeled target-test features; the additional outcome-blind experiment has different information access and roles.

Run in an environment with the recorded original requirements, under the OpenLabs CPU guard when working in this repository:

```sh
python audit_primary.py --release archived-release --out audit-regenerated
python render_primary_figures.py --output-dir regenerated-figures
python render_primary_graphical_abstract.py --results plot-inputs --paper-root reconstructed-paper
```

The first command independently aggregates archived observations and reconstructs retrospective stratified calibration class counts. It does not rerun historical source-model fitting or independently recover historical row-level predictions. Original fitting can be run in a separate working copy with `python archived-release/scripts/run_public_shift_benchmark.py`, after acquiring provider data. Input hashes, the archived protocol and recorded dependency versions identify the reference; a changed provider file or environment must not be represented as an identical historical execution.

All 58 checks agree with the current reported values. For the 0.5% ordinary-target class gap, support 1.4.22 updates the legacy check from 0.0921 to 0.0920. The underlying value is 0.0920481182628204. The archived original table remains unchanged. The primary medians 0.9009/0.8620/0.9011/0.9012 and correlations 0.946/0.961 are reconstructed. Condition-bootstrap intervals and nominal p values describe related benchmark conditions, not independent deployment populations.

All 480 condition-seed-budget allocations yield 960 matching workflow label counts. The 120 archived class counts at 10% also agree. Counts include indicators for the primary pooled-small-class fallback. The actual primary label range is 100–48,000; the additional one-label-floor range is 26–48,000.

The original ablation figures 0.0609 and 0.0006 average twelve within-condition medians. Means over all sixty run-level shortfalls are separately supplied as additional estimands (0.0614 and 0.0031). Neither calculation changes the observations.

`primary-subgroups-with-counts-and-size.csv` preserves the original subgroup coverage, count, prevalence and singleton fraction. Its inherited global metrics, including size, AUC and class coverage, have explicit `parent_run_` names; the additional `subgroup_mean_set_size = 2 - singleton_rate` uses the primary method's nonempty binary sets. The original subgroup reporting threshold was fifty observations.

The method interface and its 300 paired example evaluations belong to the additional outcome-blind protocol in ../reproduction/benchmark/. Independent institutional code is in ../institutional/.



## Full original subgroup aggregates

The original 26,175-row subgroup CSV is bundled. Run
`python fetch_and_rebuild_subgroups.py` to verify its hash and derive 19,435
primary rows. The script uses the pinned public commit in subgroup-source.json
only if the input is absent. See S18 for the summarized evidence.
