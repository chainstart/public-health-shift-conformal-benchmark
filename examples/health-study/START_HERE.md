# Reproduce the health study

[Support 1.4.23](https://doi.org/10.5281/zenodo.25147037) includes the reproduction tools
from [1.4.22](https://doi.org/10.5281/zenodo.25146676) and a separate supplementary
PDF labelled 1.4.23. Only the version label changed in the article.
Start in this directory (GitHub examples/health-study or Zenodo health-study).
Use Python 3.12 and a fresh output directory for every run.

## Offline evidence check

Install the dependencies once. The quick check itself requires no provider access.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r primary-protocol/archived-release/requirements.txt
python -B reproduce.py quick --out ../audit-run
```

For the recorded plotting versions use matplotlib 3.10.7 and seaborn 0.13.2.
Inspect audit/audit-receipt.json (58 checks), table-checks.csv (230 main cells
and 30 in S45), figures/ (plotted data, PDFs and receipt) and subgroups/.
The command also compares 300 archived plugin pairs and recomputes six metrics
for 176 institutional summaries from 528 condition rows. Absolute tolerance
for these summaries is 1e-12. Table cells use printed precision. A mismatch
stops the run. These checks reuse aggregate evidence and cannot establish
independent model fitting, clinical utility or generalization to new sites.

## Primary refit using provider data

Allow 32 GB RAM and space for input copies, expanded surveys and intermediate
files. Follow provider terms in DATA_SOURCES.md. To obtain the 32 public files
(818,829,975 bytes), use the first two commands below in a clean working copy.
Skip them if you already have the files arranged under reproduction according
to results/data_preparation/provider-inputs.json. Provider bytes can change.
If validation fails, preserve the differing file and locate the pinned release
before continuing. Never replace the reference hashes with a fresh receipt.

```sh
python -m pip install -r requirements.txt
python reproduction/benchmark/prepare_data.py --lab-root reproduction --out ../provider-receipt --download --rebuild-cohorts
python reproduce.py verify-inputs --inputs reproduction
python reproduce.py full-primary --inputs reproduction --out ../primary-run
```

The acquisition helper also prepares the separate outcome-blind cohorts.
The primary command uses only verified raw inputs and archived scripts in a
new directory. It rebuilds cohorts and refits the original models, then compares
dataset, shift, run and subgroup CSVs in original row order with absolute and
relative tolerances of 1e-8. Inspect differences before interpreting results.
The input manifest pins the shared provider releases. Historical machine state
and original individual predictions are unavailable.

## Where the evidence comes from

| Item | Source and procedure |
| --- | --- |
| Table 1 | Primary shift audit, source and target counts and prevalence |
| Table 2 | Primary run records, mean across five seeds per shift, target fraction 0.10 |
| Table 3 | Primary run records, 60 condition-seed observations per method and budget |
| Table 4 | results/matched/extended_replicate_metrics.csv, five draws per seed, equal dataset weights |
| Figure 1 | Conceptual workflow, no numerical reconstruction |
| Figures 2 and 3 | primary-protocol/render_primary_figures.py and plot-inputs, verified by quick |
| S1–S4 | supplement/tables, subgroup results, rank examples, feature catalog and reproduction/benchmark/check_contract.py |
| S5–S9 | results/adult_sensitivity, budgets, optimizer controls and sensitivity runs, predictor_discrimination and nonlinear |
| S10–S13 | results/restored_* and results/label_acquisition |
| S14–S16 | institutional/external-validation-20261017, including the separate source solver diagnostic |
| S17–S18 | PROTOCOL_MAP.md and primary-protocol, including archived-release/results and reconstructed subgroup fields |
| S19–S20 | reproduction/benchmark, results and supplement/tables |
| S21 | supplement/tables and primary-protocol/results, including equal-dataset efficiency for S45 |

See check_tables.py for aggregation formulas and displayed-values.csv for
the fixed comparison targets. The map covers additional material outside the
automated checks. To retrain the additional experiments use REPRODUCE.md in a
separate copy as some commands write to results. For independent institutional
refits, change into institutional and follow external-validation-20261017/README_reproduction.txt.
Those commands need separate UCI and PhysioNet inputs. Run the external verifiers
against the newly generated results including run-receipt.json. The distributed
reference summaries alone do not contain the local fit artifacts.
