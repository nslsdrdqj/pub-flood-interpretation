# Full reproduction

Run the commands below from the repository root.

### 1. Prepare input data

- Obtain the CAMELS-US [hydrometeorological time series and attributes](https://ral.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-large-sample-studies-dataset-downloads). The training entry expects one merged CSV per eight-digit gauge ID. The merged header must contain `date`, `prcp` (mm/day), `tmean` (°C), `Q` (cfs), then the original 27 static attributes in consistent order, including `area_gages2` (km²). The packaged preprocessor takes these merged CSVs as input. Refer to [the data inventory](../data/README.md) for derived tables and units.
- Obtain CAMELS-US daily physical reference series from [Caravan](https://zenodo.org/records/7540792). Supply precipitation, mean temperature, snow water equivalent and volumetric soil water for the upper three layers with the original Caravan field names. See the input columns in the physical analysis scripts.
- Use [folds.csv](../folds.csv) and the [fixed 370-basin list](../data/config/analysis_basins_370.csv). The two 15-year periods start on October 1, 1980 and October 1, 1995. Exchange their training and test roles within each fold. The regional training excludes target-basin streamflow.

### 2. Train, extract flood peaks and attribute predictions

    python -m pip install -r requirements-training.txt
    python -m workflow.prepare_lstm_data --camels-dir data/camels_merged --output-dir sourceData
    pwsh -NoProfile -File run_workflow.ps1 -RegionalOnly

Use the default regional and local training modes together when you also need checkpoints for the state probe. For individual stages, see [the driver](../run_workflow.ps1) for CLI arguments and paths. Streamflow models use 365 retained input rows, 128 LSTM units, dropout 0.2 and the fixed epoch-30 checkpoint. Observed test-period flood peaks use percentile 95 within each basin, with a minimum of 15 calendar days between peaks. Expected gradients covers the final 180 retained rows while holding the earlier rows and static attributes fixed. The driver applies the 370-basin filter before the final regional four-cluster DTW fit and uses seed 20260919 with three initializations, 20 clustering iterations and 15 barycenter iterations.

### 3. Construct and analyze the three flood types

The next command packages the locally generated DTW outputs and prepares the merged labels. The ZIP contains `formal/regional/k04/assignments.csv` and `formal/regional/k04/model.joblib` at those relative paths. The scripts below pass event tables and output directories explicitly. If regional and local models were run together, supply the corresponding all-fold output directory. Use the final four-cluster fit.

    python -m workflow.prepare_classification analysis/stage02_dtw_clustering/outputs_regional_all10folds_k4 --output-dir outputs
    python analysis/stage03_flood_classification/screen_mixed_swe_events.py --caravan-dir data/caravan --assignments outputs/merged_k3_event_assignments.csv --output-dir outputs/swe
    python analysis/stage03_flood_classification/classify_remaining_mixed_events.py --caravan-dir data/caravan --swe-events outputs/swe/mixed_events_swe_screening.csv --output-dir outputs/mixed
    python analysis/stage03_flood_classification/plot_process_reclassified_event_clouds.py --clustering-results outputs/dtw.zip --swe-results outputs/swe --remaining-results outputs/mixed --output-dir outputs/classified

The physical-context workflow is in [stage04_physical_context](../analysis/stage04_physical_context). Run the 60-row builder, the daily SWE replacement, and the 720-calendar-day renderer in that order:

    python analysis/stage04_physical_context/plot_physical_context.py --assignments outputs/classified/process_reclassified_event_assignments.csv --clustering-results outputs/dtw.zip --caravan-dir data/caravan --output-dir outputs/physical_60
    python analysis/stage04_physical_context/build_daily_swe_context_v5.py --assignments outputs/classified/process_reclassified_event_assignments.csv --old-output-dir outputs/physical_60 --caravan-dir data/caravan --output-dir outputs/physical_daily_swe
    python analysis/stage04_physical_context/plot_physical_context_720d.py --assignments outputs/classified/process_reclassified_event_assignments.csv --input-dir outputs/physical_daily_swe --caravan-dir data/caravan --output-dir outputs/physical_context

The independent event benchmark is adapted from [Zhang et al. (2022)](https://doi.org/10.1038/s41558-022-01539-7). Use `python analysis/stage05_physical_benchmark/run_benchmark.py --caravan-dir ... --streamflow-dir ... --output ...` to reconstruct event features from daily inputs, or `python reproduce.py benchmark` to verify the corrected classification with the archived features.

### 4. Probe frozen states

Run these commands after training the regional and local models. Each stage uses the preceding stage's results.

    python -m workflow.run_state_probe_all run --caravan-dir data/caravan
    python -m workflow.run_aligned_physical_probe --caravan-dir data/caravan
    python -m workflow.run_rain_runoff_probe --caravan-dir data/caravan
    python -m workflow.run_unseen_mechanism_probe --caravan-dir data/caravan

The regional encoder excludes target-basin streamflow. The linear readouts are fitted to target-basin ERA5-Land physical labels and evaluated on the opposite period.

## Interpreting the trends

Event-count thresholds select different sets of eligible basins. Interpret aggregate count slopes within each selected set. The five thresholds are nested sensitivity analyses. The 95th-percentile streamflow threshold is calculated separately for each test period. The estimates describe changes in the event catalog. Daily streamflow coverage is outside the trend analysis.
