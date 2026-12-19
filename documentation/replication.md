# Replication workflow

The dataset runners take prepared election inputs through metric computation to the main figures
and tables. This guide explains how to obtain those inputs, choose output locations, and run
additional analyses from saved scores. Use the [pipeline index](../code/pipelines/README.md) to
find individual scripts, and run the commands below from the repository root.

- [Setup and inputs](#setup-and-inputs)
- [Run a dataset analysis](#run-a-dataset-analysis)
- [Output locations and saved results](#output-locations-and-saved-results)
- [Metrics and reproducibility](#metrics-and-reproducibility)
- [Additional analyses](#additional-analyses)
- [Generate a synthetic sample](#generate-a-synthetic-sample)

## Setup and inputs

After following the [README setup instructions](../README.md#quick-start), you can run New York
and Portland analyses using the supplied VKP profiles. Scottish ward files carry seat and party
information alongside the ballots, so those analyses still load the original election files. For
Bradley–Terry (BT) experiments, [generate a seeded sample](#generate-a-synthetic-sample) or
retrieve the original archive to keep its ballots fixed.

| Dataset  | Input and source                                                                                                                                                                                                                      |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| NY       | `data/NY_mayor_cleaned_votekit.vkp`, prepared from the [2025 primary CVRs](https://www.vote.nyc/sites/default/files/pdf/election_results/2025/20250624Primary%20Election/rcv/2025_Primary_CVR_2025-07-17.zip)                         |
| Portland | `data/Portland_D[1-4]_cleaned_votekit.vkp`, prepared from the [recorded Portland Postmortem CVRs](https://github.com/mggg/Portland-Postmortem/tree/c5bde0d4f2b30871573b881af0a6a10a3f386925/Restructured%20Repo/CVRs/raw_votekit_csv) |
| Scotland | `data/scot-elex/`, retrieved from [scot-elex](https://github.com/mggg/scot-elex) at the revision pinned by the fetcher                                                                                                                |
| BT       | `data/preference_profiles/` and `data/preference_dfs/`, extracted from the repository's `data/preference_profiles.tar.xz` and `data/preference_dfs.tar.xz` archives                                                                   |

To retrieve the Scottish dataset and extract the BT profiles and utility tables, run:

```sh
uv run --locked python scripts/fetch_data.py scottish
git lfs pull --include=data/preference_profiles.tar.xz,data/preference_dfs.tar.xz
uv run --locked python scripts/fetch_data.py bt
```

The BT archives total about 2.04 GB compressed (2.02 GB of VKP profiles and 14 MB of paired
utility CSVs), so allow for the download and extraction. Each fetch creates new dataset
directories and refuses an existing destination. Pass `--destination` if you want to retrieve the
inputs elsewhere.

The BT collector reads the archived VKP profiles (or legacy CSV profiles when present). Generate
new VKP samples in a separate run directory so each score array refers to a single sample. The New
York and Portland VKPs preserve the candidate order, ballot order and weights of the original
CSVs. The collectors fall back to those CSVs when a VKP is absent.

### Rebuild the cleaned election inputs

For New York, download the
[July 17, 2025 CVR archive](https://www.vote.nyc/sites/default/files/pdf/election_results/2025/20250624Primary%20Election/rcv/2025_Primary_CVR_2025-07-17.zip)
and extract its Excel workbooks into `data/NY_primary_data/`, including
`Primary Election 2025 - 06-24-2025_CandidacyID_To_Name.xlsx`. The cleaner reads the five
Democratic mayoral choices from each ballot workbook and maps candidacy IDs to names using that
lookup workbook. It then truncates ballots at the first overvote, removes repeated candidates, and
condenses undervotes, retaining write-ins as candidates.

Portland's cleaner reads the original four raw VoteKit CSVs from a fixed revision of the source
repository. It skips the header row, removes repeated candidates, and condenses overvotes and
write-in markers. You can supply downloaded raw CSVs with `--input-dir` instead of retrieving them
during cleaning.

Both commands below save rebuilt profiles beneath `results/rebuilt-inputs/data/` and preserve any
existing files at their destinations:

```sh
uv run --locked python code/preprocessing/clean_ny_data.py \
  --input-dir data/NY_primary_data --output-dir results/rebuilt-inputs
uv run --locked python code/preprocessing/clean_portland_data.py \
  --output-dir results/rebuilt-inputs
```

To analyze the rebuilt inputs, pass `--data-dir results/rebuilt-inputs/data` to a dataset runner.

## Run a dataset analysis

For a new computation, choose a separate output directory so the saved results stay together:

```sh
./scripts/run_ny_pipeline.sh --output-dir results/ny-run
./scripts/run_portland_pipeline.sh --output-dir results/portland-run
./scripts/run_scottish_pipeline.sh --output-dir results/scottish-run --n-jobs 4
./scripts/run_bt_pipeline.sh --output-dir results/bt-run --n-jobs 4
```

Each runner computes scores and produces the outputs listed below by default. Use `--mode stats`
for score collection alone, or `--mode figures` to rebuild figures and tables after collection. A
full computation can take many CPU-hours, so when scores are already available you can render the
outputs directly:

```sh
./scripts/run_bt_pipeline.sh --output-dir results/bt-run --mode figures
```

| Dataset  | Statistics                       | Presentation outputs                                   |
| -------- | -------------------------------- | ------------------------------------------------------ |
| NY       | `stats/ny_stats/`                | `tables/ny.csv`                                        |
| Portland | `stats/portland_stats/`          | `tables/portland.csv`, `plots/portland/boost_matrix/`  |
| Scotland | `stats/scottish_stats/`          | `plots/scottish/`, `stats/scottish_stats/*limited.csv` |
| BT       | `stats/bt_2_bloc_profile_stats/` | `plots/bt_plots/`                                      |

All paths in the table are relative to the selected output directory. For outputs beyond those
included in the runners, the additional analyses section gives commands for selected workflows,
and the pipeline index lists the available scripts and their input requirements.

## Output locations and saved results

Use `--output-dir` to select the root of a run's `stats/`, `plots/`, `tables/`, and generated
`data/` directories. The repository root is the default, and figures mode reads statistics beneath
the selected root unless you supply an input directory explicitly. This lets you keep a
computation's outputs together or render saved scores into a separate location.

| Option           | Purpose                                              | Default                                       |
| ---------------- | ---------------------------------------------------- | --------------------------------------------- |
| `--data-dir`     | Cleaned inputs and downloaded datasets               | Repository `data/`                            |
| `--output-dir`   | Run root for outputs                                 | Repository root                               |
| `--stats-dir`    | Parent of dataset statistics directories             | `<output-dir>/stats/`                         |
| `--bt-stats-dir` | BT statistics tree containing seat-count directories | `<output-dir>/stats/bt_2_bloc_profile_stats/` |
| `--seed`         | Base seed for collection or generation               | `0`                                           |
| `--n-jobs`       | Parallel workers in supported workflows              | `1`                                           |

Scripts accept the options relevant to their analysis, which you can inspect with `--help`.
Because relative paths resolve from the calling directory, this command reads repository
statistics and writes the figures into a separate run directory:

```sh
uv run --locked python code/pipelines/bradley_terry/plots/plot_um_iia_scatter.py \
  --bt-stats-dir results/bt-run/stats/bt_2_bloc_profile_stats \
  --output-dir results/figure-review
```

Collectors preserve existing metric scores and election results by skipping those files. Profile
generation also preserves profiles and their paired preference interval files, so recomputing
either requires a new output directory or moving the relevant files manually. A skipped result is
reused without checking whether its settings match the current run. Figures, exported tables,
bootstrap summaries, and settings files are overwritten on repeat runs.

## Metrics and reproducibility

Each dataset computes `ranking_um` and `winner_set_um` with worst-case aggregation and arcsine
interpolation. For `demotion_iia` and `demotion_iia_winner_set`, each voter moves one candidate
strictly below all others. The rule fills the same number of seats, then the comparison excludes
that candidate from both rankings. The two scores average pairwise agreement and retention of
surviving winners across demotions. If a winner is demoted, compare the other k - 1 original
winners with the top k - 1 survivors in the k-seat rerun. For a loser, compare the top k
survivors. With one seat, average only over loser demotions.

With m candidates and b permitted ranks, Borda awards max(L + 1 - j, 0) points at position j,
where L = min(b, m - 1). New York permits five ranks and Portland six. Scotland and BT use
L = m - 1. The vector stays fixed across demotions even if no voter uses every available
rank. Unlisted candidates tie for last and each tied candidate receives the score of the
lowest position in the tie. Demotion places a candidate strictly below that group.

BT uses three seats by default. Change the committee size with `--n-seats`. The six deterministic
rules break ties lexicographically. The random baseline draws a uniform ranking for the original
election and an independent ranking for each demotion. Both UM scores use the original ranking,
and both IIA scores compare it with the same set of fresh draws.

The baseline measures agreement by chance. Each pair of surviving candidates has probability 1/2
of retaining its order even when demotion leaves every ballot unchanged.

New York elects one candidate and Portland elects three per district. Scotland uses each ward's
recorded seat count and includes the random baseline. The Scottish plots retain their original
metric filenames under `scottish_stats`. The four primary metrics with lexicographic tie-breaking
contain the demotion and UM scores used in the paper. Other historical variants in this directory
are excluded from the paper analyses.

Random streams are seeded from the base seed and stable task identifiers, so changing the worker
count or resume order does not change them during BT collection and profile generation. The
runners also set `PYTHONHASHSEED=0`; use the same setting for standalone randomized computations.

For comparison with saved results, reuse the supplied BT profiles to keep the input sample fixed.
Their original generation seeds were not recorded, so a new sample should yield statistically
similar results but may not reproduce those specific profiles.

When combining BT result sets, their UM and IIA arrays must refer to the same profiles in the same
order because scores are paired by position.

## Additional analyses

### Scottish confidence intervals

After collecting Scottish scores, compute the interval CSVs before rendering bootstrap plots:

```sh
uv run --locked python code/pipelines/scottish/compute_bootstrap_intervals.py \
  --output-dir results/scottish-run --n-resamples 10000 --alpha 0.05 --seed 0
uv run --locked python code/pipelines/scottish/plots/plot_um_iia_bootstrap.py \
  --output-dir results/scottish-run
uv run --locked python code/pipelines/scottish/plots/plot_bootstrap_rectangles.py \
  --output-dir results/scottish-run
```

The explicit settings above match the defaults: 10,000 resamples, alpha 0.05, and seed 0. If you
want to overlay newly computed intervals on repository scores, select both sources by passing
`--stats-dir stats` and `--bootstrap-dir results/scottish-run/stats/scottish_stats/bootstrap` to
the overlay plotter.

### BT alpha distributions

After collecting the complete grid, pool each of the four metrics with

```sh
uv run --locked python code/pipelines/bradley_terry/pool_alpha_metrics.py --output-dir results/bt-run
```

Each group in `stats/bt_alpha_grouped/3_seats/` fixes the four alpha parameters, total candidate
count and rule (Borda, STV or plurality). The pooler checks that every split, bloc proportion and
cohesion setting is present and has the same sample count. The archived boxplots use the earlier
removal metrics.

### BT proportionality

Proportionality calculations need matching `preference_dfs` utility files alongside the
`preference_profiles` directory; both are extracted by `scripts/fetch_data.py bt` once the LFS
archives are pulled. Once both inputs are available, use
[`compute_proportionality.py`](../code/pipelines/bradley_terry/compute_proportionality.py) to
collect the statistics and
[`plot_proportionality_waterfall.py`](../code/pipelines/bradley_terry/plots/plot_proportionality_waterfall.py)
to render the results. Both scripts expose their supported experiment settings through `--help`.

### Portland boost tables

Generate editable LaTeX boost matrices and PDF/PNG previews from the Portland profiles:

```sh
uv run --locked python code/pipelines/portland/plots/plot_boost_matrix.py --district all
uv run --script code/pipelines/portland/export_boost_tables.py --district all
```

The first command saves unrounded matrices, including candidate order and slate membership, to
`stats/portland_boost_matrices/`. The exporter then reads those matrices and writes
`TEX_<district>_boost_matrix` and `TEX_with_nums_<district>_boost_matrix` beneath
`plots/portland/boost_tables/`, producing `.tex`, `.pdf`, and `.png` files for D1 through D4.
Numbered versions display boosts to two decimal places in black or white text for contrast, with
undefined entries left blank in both versions.

Both versions follow the plotter's layout and styling: an 8-inch square matrix with the PRGn
colormap, bold sans-serif labels, and slate separators. Colors are computed from unrounded boosts
and saturate outside the selected limits, which default to -0.21 and 0.21. Read each entry as the
boost to the row candidate from the column candidate.

The exporter's inline dependency metadata tells uv to manage a separate environment for
GerryTools, whose NumPy requirements conflict with the locked VoteKit version. To render the
tables, you also need XeLaTeX or LuaLaTeX with `standalone`, `nicematrix`, TikZ, and `fontspec`,
the DejaVu Sans font, and Poppler for PNG export.

Use `--stats-dir` to read matrix CSVs from another location and `--output-dir` to save the TeX
sources and previews beneath a different run root. Running the exporter again replaces its
generated files, including any manual edits to the TeX sources.

### Portland diagnostics

For a clustering diagnostic, add `--diagnostics` to the Portland runner. Short-burst search uses a
seeded random stream and checks the stability of the score and partition across 1,000 restart
trials. These trials measure empirical stability without establishing global optimality.

When repeatedly editing boost figures, pass `--cache-dir results/boost-cache` to reuse computed
matrices. A cached matrix is used only when the input profile contents, ordered focus candidates,
and VoteKit version match; without caching, the plotter computes it from the selected profile each
time.

## Generate a synthetic sample

To analyze a new BT sample, first generate the profiles and their paired preference interval
files, then create a folder list for the collector. The following commands complete that sequence
and save the metric results beneath the same run root:

```sh
uv run --locked python code/pipelines/bradley_terry/generate_profiles.py \
  --output-dir results/generated/new-sample --seed 0 --n-jobs 16
uv run --locked python scripts/generate_settings.py \
  --profile-root results/generated/new-sample/data/preference_profiles \
  --output results/generated/new-sample/profiles.txt
./scripts/run_bt_pipeline.sh --settings-file results/generated/new-sample/profiles.txt \
  --output-dir results/generated/new-sample --seed 0 --n-jobs 16
```

The default grid has 840 settings, 100 independent samples per setting and 15,000 voters per
sample. Each sample's parameters, index and base seed determine separate streams for VoteKit's
Dirichlet draws and ballot generator. Each VKP in `data/preference_profiles/` has a matching
utility CSV in `data/preference_dfs/`.

Choose a fresh run directory when changing seeds. The generator skips a sample if either file
exists, and the collector skips previously published score arrays. To try a smaller experiment,
add `--n-samples 1` to the generation command and use a separate directory for the full run.

The collector reads `code/config/bt_profiles.txt` unless `--settings-file` selects another list,
as in the example above. Folder paths in either list may be absolute or relative to the repository
root.
