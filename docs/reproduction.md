# Full reproduction

Run the commands below from the repository root.

## 1. Prepare input data

- Obtain the CAMELS-US [hydrometeorological time series and attributes](https://ral.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-large-sample-studies-dataset-downloads). The training entry expects one merged CSV per eight-digit gauge ID. The merged header must contain `date`, `prcp` (mm/day), `tmean` (°C), `Q` (cfs), then the original 27 static attributes in consistent order, including `area_gages2` (km²). The packaged preprocessor takes these merged CSVs as input. Refer to [the data inventory](../data/README.md) for derived tables and units.
- Obtain CAMELS-US daily physical reference series from [Caravan](https://zenodo.org/records/7540792). Supply precipitation, mean temperature, snow water equivalent and volumetric soil water for the upper three layers with the original Caravan field names. See the input columns in the physical analysis scripts.
- Use [folds.csv](../folds.csv) and the [fixed 370-basin list](../data/config/analysis_basins_370.csv). The two 15-year periods start on October 1, 1980 and October 1, 1995. Exchange their training and test roles within each fold. The regional training excludes target-basin streamflow.

## 2. Train, extract flood peaks and attribute predictions

    python -m pip install -r requirements-training.txt
    python -m workflow.prepare_lstm_data --camels-dir data/camels_merged --output-dir sourceData
    pwsh -NoProfile -File run_workflow.ps1 -RegionalOnly

Use the default regional and local training modes together when you also need checkpoints for the state probe. For individual stages, see [the driver](../run_workflow.ps1) for CLI arguments and paths. Streamflow models use 365 retained input rows, 128 LSTM units, dropout 0.2 and the fixed epoch-30 checkpoint. Observed test-period flood peaks use percentile 95 within each basin, with a minimum of 15 calendar days between peaks. Expected gradients covers the final 180 retained rows while holding the earlier rows and static attributes fixed. The driver filters the catalog to the same 370 basins for both splits. These basins exceeded test NSE 0.5 in the first split (test water years 1996–2010). The two-period average in Fig. 2 serves a different purpose. Its median is 0.617 across all 531 basins and 0.623 across the 514 plotted basins.

### Compare DTW partitions (Fig. S2 and Table S1)

The default run fits four clusters. To fit three and four clusters and evaluate all six pairwise mergers, add `-CompareClusters` to the driver command above. The regional fits use a base seed of 20260919 plus the cluster count, giving 20260922 and 20260923. Each fit uses three initializations and at most 20 clustering and 15 barycenter iterations. The same 1,000 events, stratified by fold and test period, enter all eight silhouette scores.

With both fits already available, rerun the comparison directly.

    python analysis/stage02_dtw_clustering/compare_partitions.py analysis/stage02_dtw_clustering/outputs_regional_all10folds_k4

This reads the regional attribution cache and fit assignments, calculates pairwise DTW distances once, and writes the comparison to `outputs/dtw_refit/`. The command `python reproduce.py dtw` uses the archived summaries instead. Cluster IDs can change after a refit. Check each center before applying the archived mapping. In the four-cluster fit, clusters 1 and 3 represent recent precipitation, cluster 2 is mixed and cluster 4 has a lagged response. In the three-cluster fit, cluster 1 contains 4,323 of the 5,889 lagged events.

## 3. Construct and analyze the three flood types

The next command packages the locally generated DTW outputs and prepares the merged labels. The ZIP contains `formal/regional/k04/assignments.csv` and `formal/regional/k04/model.joblib` at those relative paths. The scripts below pass event tables and output directories explicitly. If regional and local models were run together, supply the corresponding all-fold output directory. Use the final four-cluster fit.

    python -m workflow.prepare_classification analysis/stage02_dtw_clustering/outputs_regional_all10folds_k4 --output-dir outputs
    python analysis/stage03_flood_classification/screen_mixed_swe_events.py --caravan-dir data/caravan --assignments outputs/merged_k3_event_assignments.csv --output-dir outputs/swe
    python analysis/stage03_flood_classification/classify_remaining_mixed_events.py --caravan-dir data/caravan --swe-events outputs/swe/mixed_events_swe_screening.csv --output-dir outputs/mixed
    python analysis/stage03_flood_classification/plot_process_reclassified_event_clouds.py --clustering-results outputs/dtw.zip --swe-results outputs/swe --remaining-results outputs/mixed --output-dir outputs/classified

Only the mixed-response cluster undergoes refinement. The snow screen uses the maximum SWE in the 14 days before the peak and sums warm-day losses across the 15-day window ending on the peak. The first three soil layers determine the surface and root-zone indices. Layer 4 supplies an optional deep-soil diagnostic. The last command accepts the two output directories above or ZIP archives with the corresponding CSVs at their roots.

### Physical context (Fig. 3)

Run the following commands in order to draw individual event traces. The top panels count calendar days, while the lower panels use retained LSTM input steps. Both axes place the observed peak at 1. The attribution limits of 0.05, 0.30 and 0.30 affect only the plot. All values enter the medians.

    python analysis/stage04_physical_context/plot_physical_context.py --assignments outputs/classified/process_reclassified_event_assignments.csv --clustering-results outputs/dtw.zip --caravan-dir data/caravan --output-dir outputs/physical_60
    python analysis/stage04_physical_context/build_daily_swe_context_v5.py --assignments outputs/classified/process_reclassified_event_assignments.csv --old-output-dir outputs/physical_60 --caravan-dir data/caravan --output-dir outputs/physical_daily_swe
    python analysis/stage04_physical_context/plot_physical_context_720d.py --assignments outputs/classified/process_reclassified_event_assignments.csv --input-dir outputs/physical_daily_swe --caravan-dir data/caravan --output-dir outputs/physical_context

### Event-based comparison (Table S2)

The event-based method is adapted from [Zhang et al. (2022)](https://doi.org/10.1038/s41558-022-01539-7). Use `python analysis/stage05_physical_benchmark/run_benchmark.py --caravan-dir ... --streamflow-dir ... --output ...` to reconstruct event features from daily inputs, or `python reproduce.py benchmark` to verify the corrected classification with the archived features.

## 4. Probe frozen states

Run these commands after training the regional and local models. Each stage uses the preceding stage's results.

    python -m workflow.run_state_probe_all run --caravan-dir data/caravan
    python -m workflow.run_aligned_physical_probe --caravan-dir data/caravan
    python -m workflow.run_rain_runoff_probe --caravan-dir data/caravan
    python -m workflow.run_unseen_mechanism_probe --caravan-dir data/caravan

The regional encoder excludes target-basin streamflow. The linear readouts are fitted to target-basin ERA5-Land physical labels and evaluated on the opposite period.

For Fig. 7, `python reproduce.py probes` writes `paired_gains.csv`. For each basin, split, target, sampling population and encoder role, subtract the median G across the three random seeds from trained G. Pool the valid differences for each panel and role. At flood peaks, trained regional states outperform random states in 492 of 568 SWE pairs and 372 of 679 soil-moisture pairs.

## Interpreting the trends

The main figures use `outputs/trends/min_20/`. The same 147, 295 and 165 basins enter the maps and annual series for snowmelt, recent precipitation and excess soil moisture, respectively. `figure_5.pdf` and `figure_6.pdf` show these results. The combined PDF includes thresholds of 10, 15, 20, 25 and 30 events. Use `python reproduce.py trends --statistics-only` to skip trend plotting.

Event-count thresholds select different sets of eligible basins. Interpret aggregate count slopes within each selected set. The five thresholds are nested sensitivity analyses. The 95th-percentile streamflow threshold is calculated separately for each test period. The estimates describe changes in the event catalog. Daily streamflow coverage is outside the trend analysis.
